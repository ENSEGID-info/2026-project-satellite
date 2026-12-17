#Lyla
 
 #fonctions

import re                                    # re : expressions régulières, pour chercher des motifs dans les noms de fichiers
from pathlib import Path                     # Path : manipuler des chemins de fichiers proprement

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from skimage.filters import threshold_multiotsu

CRS_CIBLE = "EPSG:2154"
NODATA = np.nan

# mots recherchés dans les descriptions du format "réflectance"
MOTS_BANDES = {                              # on repère chaque bande par un mot contenu dans sa description
    "red": ("rouge", "red"),                 # une bande dont la description contient "rouge" ou "red" est la bande rouge
    "green": ("vert", "green"),              # idem : "vert" ou "green" pour la bande verte
    "nir": ("pir", "nir"),                   # idem : "pir" (proche infrarouge en français) ou "nir" pour le proche infrarouge
}                                            # fin du dictionnaire

LANDSAT_BITS_INUTILISABLES = 0b111111
SCL_INUTILISABLES = [0, 1, 3, 8, 9, 10, 11]
DATE_DECALAGE_S2 = pd.Timestamp("2022-01-25")

GAMME_COULEURS = {
    "seuil_eau": 0.0,
    "seuil_artificiel": 0.10,
    "seuil_sol_nu": 0.25,
    "seuil_foret": 0.55,
    "couleurs": {1: "royalblue", 2: "lightgray", 3: "yellowgreen", 4: "darkgreen", 5: "firebrick"},
    "noms": {1: "eau", 2: "roche et sol nu", 3: "végétation rase", 4: "forêt", 5: "autres (sol artificialisé)"},
}

# ----------------------------------------------------------------------------
# Déduction du satellite et de la date à partir du nom de fichier
# ----------------------------------------------------------------------------
def normaliser_satellite(texte):             # ramène un texte écrit à la main ("Landsat 8"...) à "landsat" ou "sentinel2"
    t = str(texte).lower()                   # on met le texte en minuscules pour ne pas dépendre des majuscules
    if "landsat" in t or t.startswith("l"):  # si le texte contient "landsat" ou commence par "l"...
        return "landsat"                     # ... c'est Landsat
    if "sentinel" in t or t.startswith("s"): # si le texte contient "sentinel" ou commence par "s"...
        return "sentinel2"                   # ... c'est Sentinel-2
    raise ValueError(f"Satellite non reconnu : {texte!r}")   # sinon on arrête avec un message d'erreur

def normaliser_satellite(texte):
    t = str(texte).lower()
    if "landsat" in t or t.startswith("l"):
        return "landsat"
    if "sentinel" in t or t.startswith("s"):
        return "sentinel2"
    raise ValueError(f"Satellite non reconnu : {texte!r}")


def deduire_satellite(nom):
    t = nom.lower()
    if t.startswith(("landsat", "lc", "le", "lt", "lm")):
        return "landsat"
    if t.startswith(("sentinel", "s2")):
        return "sentinel2"
    raise ValueError(
        f"Impossible de deviner le satellite d'après le nom {nom!r} : "
        "renseigner SATELLITE ('landsat' ou 'sentinel2')"
    )


def deduire_date(nom):
    m = re.search(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)", nom)
    if m is None:
        raise ValueError(
            f"Nom de fichier inattendu : {nom!r}. "
            "Format attendu : AAAA_nom_bassin_versant_red.tif"
        )
    annee, bassin = m.groups()
    return annee, bassin


def lire_tif(chemin_tif):
    with rasterio.open(chemin_tif) as src:
        if src.count != 4:
            raise ValueError(
                f"{Path(chemin_tif).name} contient {src.count} bande(s) au lieu de 4 "
                "(rouge, vert, proche infrarouge, qualité)"
            )
        descriptions = [(d or "").lower() for d in src.descriptions]
        numeros = {}
        for cle, noms in NOMS_BANDES.items():
            for i, d in enumerate(descriptions):
                if d in noms:
                    numeros[cle] = i + 1
        if len(numeros) != 4:
            numeros = {cle: i + 1 for i, cle in enumerate(ORDRE_BANDES)}
        bandes = {cle: src.read(n) for cle, n in numeros.items()}
        return bandes, src.transform, src.crs


def construire_grille(chemin_bassins, resolution=30.0):
    bassins = gpd.read_file(chemin_bassins).to_crs(CRS_CIBLE)
    xmin, ymin, xmax, ymax = bassins.total_bounds
    xmin = np.floor(xmin / resolution) * resolution
    ymin = np.floor(ymin / resolution) * resolution
    xmax = np.ceil(xmax / resolution) * resolution
    ymax = np.ceil(ymax / resolution) * resolution
    largeur = int(round((xmax - xmin) / resolution))
    hauteur = int(round((ymax - ymin) / resolution))
    transform = from_origin(xmin, ymax, resolution, resolution)
    dans_bassin = rasterize(
        bassins.geometry,
        out_shape=(hauteur, largeur),
        transform=transform,
        fill=0,
        default_value=1,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)
    return {"forme": (hauteur, largeur), "transform": transform, "bassin": dans_bassin}


def vers_grille(tableau, transform, crs, grille, methode):
    hauteur, largeur = grille["forme"]
    destination = np.full((hauteur, largeur), NODATA, dtype="float32")
    reproject(
        source=tableau.astype("float32"),
        destination=destination,
        src_transform=transform,
        src_crs=crs,
        src_nodata=NODATA,
        dst_transform=grille["transform"],
        dst_crs=CRS_CIBLE,
        dst_nodata=NODATA,
        resampling=methode,
    )
    return destination


def reflectance(dn, satellite, date):
    dn = dn.astype("float32")
    if satellite == "landsat":
        refl = dn * 2.75e-5 - 0.2
    else:
        decalage = -1000.0 if date >= DATE_DECALAGE_S2 else 0.0
        refl = (dn + decalage) / 10000.0
    refl[dn == 0] = np.nan
    return np.clip(refl, 0.0, 1.0)


def construire_grille(chemin_bassins, resolution=30.0):      # grille commune d'après le fichier des contours des bassins
    bassins = gpd.read_file(chemin_bassins).to_crs(CRS_CIBLE)    # lit les contours et les convertit en Lambert 93
    xmin, ymin, xmax, ymax = bassins.total_bounds        # rectangle qui englobe tous les bassins (en mètres)
    return _grille(xmin, ymin, xmax, ymax, resolution, bassins.geometry)   # on fabrique la grille, avec les polygones pour savoir quels pixels sont dans un bassin


def ecrire_raster(chemin, tableau, grille):
    profil = {
        "driver": "GTiff",
        "height": tableau.shape[0],
        "width": tableau.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": CRS_CIBLE,
        "transform": grille["transform"],
        "nodata": NODATA,
        "compress": "deflate",
    }
    with rasterio.open(chemin, "w", **profil) as dst:
        dst.write(tableau.astype("float32"), 1)


def seuils_otsu(p_NDVI, p_NDWI, seuil_eau=0.0):
    terre = p_NDVI[np.isfinite(p_NDVI) & (p_NDWI <= seuil_eau)]
    if terre.size < 1000 or np.ptp(terre) < 1e-3:
        return (np.nan, np.nan)
    try:
        s = threshold_multiotsu(terre, classes=3)
        return float(s[0]), float(s[1])
    except ValueError:
        return (np.nan, np.nan)


def projete_raster(chemin_tif, satellite, date, grille):
    sat = normaliser_satellite(satellite)
    date = pd.to_datetime(date, utc=True).tz_localize(None)
    hauteur, largeur = grille["forme"]

    m_reflectance = Resampling.bilinear if sat == "landsat" else Resampling.average
    m_masque = Resampling.nearest if sat == "landsat" else Resampling.max

    bandes, transform, crs = lire_tif(chemin_tif)

    raster = np.full((4, hauteur, largeur), np.nan, dtype="float32")

    for i, cle in enumerate(("red", "green", "nir")):
        raster[i] = vers_grille(reflectance(bandes[cle], sat, date), transform, crs, grille, m_reflectance)

    qualite = bandes["qualite"]
    if sat == "landsat":
        mauvais = ((qualite.astype("uint16") & LANDSAT_BITS_INUTILISABLES) != 0)
    else:
        mauvais = np.isin(qualite, SCL_INUTILISABLES)
    mauvais = vers_grille(mauvais, transform, crs, grille, m_masque) != 0

    raster[3] = (mauvais | ~grille["bassin"]).astype("float32")
    return raster


def applique_masque(raster):                 # efface les pixels inutilisables dans les 3 bandes
    grille_masque = raster[:3].copy()        # les 3 premières couches (rouge, vert, nir) ; copy : on ne touche pas à l'original
    inutilisable = raster[3] == 1            # True là où le masque vaut 1 (pixel mauvais)
    grille_masque[:, inutilisable] = np.nan  # ":" = toutes les bandes ; on met NaN sur les pixels mauvais, dans les 3 bandes à la fois
    grille_masque[:, np.isnan(grille_masque).any(axis=0)] = np.nan     # si UNE bande est vide en un pixel, on efface ce pixel dans toutes les bandes
    return grille_masque                     # tableau (3, hauteur, largeur) avec des NaN sur les pixels inutilisables


def photo_NDVI(grille_masque):               # calcule le NDVI
    rouge, nir = grille_masque[0], grille_masque[2]      # couche 0 = rouge, couche 2 = proche infrarouge
    return indice_normalise(nir, rouge)      # (nir - rouge) / (nir + rouge) : élevé = végétation dense


def photo_NDWI(grille_masque):               # calcule le NDWI (McFeeters)
    vert, nir = grille_masque[1], grille_masque[2]       # couche 1 = vert, couche 2 = proche infrarouge
    return indice_normalise(vert, nir)       # (vert - nir) / (vert + nir) : positif = plutôt de l'eau


def classe_pixel(p_NDVI, p_NDWI, gamme_couleurs=GAMME_COULEURS):
    s_eau = gamme_couleurs["seuil_eau"]
    s_art = gamme_couleurs["seuil_artificiel"]
    s_nu = gamme_couleurs["seuil_sol_nu"]
    s_foret = gamme_couleurs["seuil_foret"]

    p_classes = np.full(p_NDVI.shape, NODATA, dtype="float32")
    ok = np.isfinite(p_NDVI) & np.isfinite(p_NDWI)

    p_classes[ok & (p_NDVI < s_art)] = 5
    p_classes[ok & (p_NDVI >= s_art) & (p_NDVI < s_nu)] = 2
    p_classes[ok & (p_NDVI >= s_nu) & (p_NDVI < s_foret)] = 3
    p_classes[ok & (p_NDVI >= s_foret)] = 4
    p_classes[ok & (p_NDWI > s_eau)] = 1
    return p_classes


def colorier_classes(p_classes, gamme_couleurs=GAMME_COULEURS):
    image = np.ones(p_classes.shape + (3,), dtype="float32")
    for code, couleur in gamme_couleurs["couleurs"].items():
        image[p_classes == code] = to_rgb(couleur)
    return image


def gener_histo(p_NDVI, p_NDWI, chemin="histogrammes.png", gamme_couleurs=None):
    classes = np.arange(-1.0, 1.0001, 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))


def gener_histo(p_NDVI, p_NDWI, chemin="histogrammes.png", gamme_couleurs=None):   # trace les histogrammes NDVI et NDWI
    classes = np.arange(-1.0, 1.0001, 0.1)   # bornes des barres : -1, -0.9, ..., 1 (largeur 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))      # une figure avec 2 graphiques côte à côte (axes[0] à gauche, axes[1] à droite)

    if gamme_couleurs is not None:
        axes[0].axvline(gamme_couleurs["seuil_artificiel"], color="k", ls="-.", label="seuil artificialisé / sol nu")
        axes[0].axvline(gamme_couleurs["seuil_sol_nu"], color="k", label="seuil sol nu / végétation rase")
        axes[0].axvline(gamme_couleurs["seuil_foret"], color="k", ls="--", label="seuil végétation rase / forêt")
        axes[1].axvline(gamme_couleurs["seuil_eau"], color="k", label="seuil eau")
        for i, s in enumerate(seuils_otsu(p_NDVI, p_NDWI, gamme_couleurs["seuil_eau"])):
            if np.isfinite(s):
                axes[0].axvline(s, color="red", ls=":", label="Otsu (automatique)" if i == 0 else None)
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)

    axes[1].hist(p_NDWI[np.isfinite(p_NDWI)], bins=classes, color="steelblue", edgecolor="white")  # histogramme du NDWI (sans les NaN)
    axes[1].set_xlabel("NDWI")               # légende de l'axe horizontal

    if gamme_couleurs is not None:           # si on a donné les seuils, on les dessine
        axes[0].axvline(gamme_couleurs["seuil_sol_nu"], color="k", label="seuil sol nu / végétation rase")       # trait vertical noir : seuil sol nu
        axes[0].axvline(gamme_couleurs["seuil_foret"], color="k", ls="--", label="seuil végétation rase / forêt")  # trait noir en tirets : seuil forêt
        axes[1].axvline(gamme_couleurs["seuil_eau"], color="k", label="seuil eau")                                # trait noir : seuil eau (sur le NDWI)
        for i, s in enumerate(seuils_otsu(p_NDVI, p_NDWI, gamme_couleurs["seuil_eau"])):    # pour chacun des 2 seuils automatiques de Otsu
            if np.isfinite(s):               # on ne trace que si le calcul a réussi
                axes[0].axvline(s, color="red", ls=":", label="Otsu (automatique)" if i == 0 else None)   # trait rouge pointillé ; légende seulement sur le premier (i == 0)
        axes[0].legend(fontsize=8)           # affiche les légendes du graphique de gauche
        axes[1].legend(fontsize=8)           # affiche les légendes du graphique de droite

def traiter_image(chemin_tif, grille, gamme_couleurs, dossier_sortie, satellite=None, date=None):
    chemin_tif = Path(chemin_tif)
    photo = chemin_tif.stem
    if satellite is None:
        satellite = deduire_satellite(photo)
    if date is None:
        date = deduire_date(photo)

    raster = projete_raster(chemin_tif, satellite, date, grille)
    grille_masque = applique_masque(raster)
    p_NDVI = photo_NDVI(grille_masque)
    p_NDWI = photo_NDWI(grille_masque)
    p_classes = classe_pixel(p_NDVI, p_NDWI, gamme_couleurs)

    sortie = Path(dossier_sortie)
    for sous_dossier in ("ndvi", "ndwi", "classes", "histogrammes"):
        (sortie / sous_dossier).mkdir(parents=True, exist_ok=True)

    ecrire_raster(sortie / "ndvi" / f"ndvi_{nom}.tif", p_NDVI, grille)
    ecrire_raster(sortie / "ndwi" / f"ndwi_{nom}.tif", p_NDWI, grille)
    ecrire_raster(sortie / "classes" / f"classes_{nom}.tif", p_classes, grille)
    gener_histo(p_NDVI, p_NDWI, str(sortie / "histogrammes" / f"hist_{nom}.png"), gamme_couleurs)

    n_bassin = int(grille["bassin"].sum())
    n_valide = int(np.isfinite(p_classes).sum())
    bilan = {"identifiant": photo, "date": str(date), "satellite": satellite,
             "pct_pixels_utilisables": round(100 * n_valide / n_bassin, 2)}
    for code, nom_classe in gamme_couleurs["noms"].items():
        bilan[f"pct_{nom_classe}"] = round(100 * float((p_classes == code).sum()) / max(n_valide, 1), 2)
    return bilan


def lancer(chemin_tif, chemin_bassins, dossier_sortie="sorties", resolution=30.0, satellite=None, date=None):
    chemin_tif = Path(chemin_tif)
    if chemin_tif.is_dir():
        fichiers = sorted(chemin_tif.glob("*.tif"))
    else:
        fichiers = [chemin_tif]
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier *_red.tif trouvé dans {chemin_tif}")

    grille = construire_grille(chemin_bassins, resolution)
    bilans = []
    for fichier in fichiers:
        try:
            bilans.append(traiter_image(fichier, grille, GAMME_COULEURS, dossier_sortie, satellite, date))
            print("OK    ", fichier.name)
        except Exception as e:
            print("ERREUR", fichier.name, ":", e)
    if bilans:
        tableau = pd.DataFrame(bilans)
        Path(dossier_sortie).mkdir(parents=True, exist_ok=True)
        tableau.to_csv(Path(dossier_sortie) / "bilan_pretraitement.csv", index=False)
        return tableau
    return pd.DataFrame()


CHEMIN_TIF = "image.tif"
CHEMIN_BASSINS = "bassins.gpkg"
DOSSIER_SORTIE = "sorties"
SATELLITE = None
DATE = None

bilan = lancer(CHEMIN_TIF, CHEMIN_BASSINS, DOSSIER_SORTIE, satellite=SATELLITE, date=DATE)
bilan