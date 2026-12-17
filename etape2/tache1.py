#Leonie (code du sous-groupe 2 d'Océane, adapté aux fichiers réels du sous-groupe 1)
# Sous-groupe 2 - Prétraitement et indices de végétation
#
# Trois formats d'entrée sont acceptés :
#  C) fichiers réels du SG1 : <AAAA>_<bassin>.tif (ex. 1984_Ossau_Oloron.tif), 4 bandes float32
#       red, green, nir08, masque ; valeurs BRUTES Landsat (pas de réflectance) ; masque : 1 = utilisable,
#       NaN = inutilisable ; seule l'année est connue (pas la date) ; satellite : Landsat (30 m, bande nir08)
#  A) format "réflectance" (données fausses / sorties SG1 de test) :
#       FAUX_LT05_19850720_ossau_reflectance.tif  (plusieurs bandes déjà en réflectance 0-1,
#                                                  noms de bandes du type "SR_B3 (rouge)")
#       1985_ossau_masque.tif                      (1 = pixel utilisable, NaN = inutilisable)
#  B) format "brut" (4 bandes en nombres entiers : red, green, nir, qualité),
#       avec la bande de qualité Landsat (qa_pixel) ou Sentinel-2 (scl).

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform_bounds
from skimage.filters import threshold_multiotsu

CRS_CIBLE = "EPSG:2154"
NODATA = np.nan          # nodata des rasters NDVI / NDWI
NODATA_CLASSES = 0       # nodata de la carte de classes (uint8)

NOMS_BANDES = {
    "red": ["red"],
    "green": ["green"],
    "nir": ["nir", "nir08"],
    "qualite": ["qa_pixel", "scl"],
}
ORDRE_BANDES = ["red", "green", "nir", "qualite"]

# mots recherchés dans les descriptions du format "réflectance"
MOTS_BANDES = {
    "red": ("rouge", "red"),
    "green": ("vert", "green"),
    "nir": ("pir", "nir"),
}

DN_INVALIDE = 65535                     # valeur brute de remplissage / saturation : pas de vraie mesure
LANDSAT_BITS_INUTILISABLES = 0b111111   # vide, nuage dilaté, cirrus, nuage, ombre, neige
SCL_INUTILISABLES = [0, 1, 3, 8, 9, 10, 11]
DATE_DECALAGE_S2 = pd.Timestamp("2022-01-25")

# 4 classes demandées par le sujet (codes identiques aux sorties de référence)
GAMME_COULEURS = {
    "seuil_eau": 0.0,        # NDWI > seuil  -> eau
    "seuil_sol_nu": 0.25,    # NDVI < seuil  -> roche et sol nu
    "seuil_foret": 0.55,     # NDVI >= seuil -> forêt
    "seuil_artificiel": 0.10,
    "couleurs": {1: "royalblue", 2: "lightgray", 3: "yellowgreen", 4: "darkgreen", 5:"firebrick"},
    "noms": {1: "eau", 2: "roche et sol nu", 3: "végétation rase", 4: "forêt", 5: "autres (artificialisé)"},
}


# ----------------------------------------------------------------------------
# Déduction du satellite et de la date à partir du nom de fichier
# ----------------------------------------------------------------------------
def normaliser_satellite(texte):
    t = str(texte).lower()
    if "landsat" in t or t.startswith("l"):
        return "landsat"
    if "sentinel" in t or t.startswith("s"):
        return "sentinel2"
    raise ValueError(f"Satellite non reconnu : {texte!r}")


def deduire_satellite(nom):
    # cherche LT05, LE07, LC08, LC09, LM01... ou S2A / S2B n'importe où dans le nom
    # (les noms de test commencent par "FAUX_")
    if re.search(r"(?<![A-Za-z])(landsat|L[TECM]\d{2})", nom, re.IGNORECASE):
        return "landsat"
    if re.search(r"(?<![A-Za-z])(sentinel|S2[ABC])", nom, re.IGNORECASE):
        return "sentinel2"
    raise ValueError(
        f"Impossible de deviner le satellite d'après le nom {nom!r} : "
        "renseigner SATELLITE ('landsat' ou 'sentinel2')"
    )


def deduire_date(nom):
    m = re.search(r"(?<!\d)((?:19|20)\d{2})(\d{2})(\d{2})(?!\d)", nom)
    if m is None:
        raise ValueError(
            f"Impossible de trouver une date AAAAMMJJ dans le nom {nom!r} : "
            "renseigner DATE (par exemple '2020-07-15')"
        )
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


# ----------------------------------------------------------------------------
# Lecture
# ----------------------------------------------------------------------------
def numeros_bandes_reflectance(descriptions):
    """Numéros (à partir de 1) des bandes rouge, verte, PIR d'après leurs descriptions."""
    desc = [(d or "").lower() for d in descriptions]
    numeros = {}
    for cle, mots in MOTS_BANDES.items():
        for i, d in enumerate(desc):
            if any(m in d for m in mots):
                numeros[cle] = i + 1
                break
    manquantes = [c for c in MOTS_BANDES if c not in numeros]
    if manquantes:
        raise ValueError(f"Bandes introuvables {manquantes} dans les descriptions {list(descriptions)}")
    return numeros


def lire_reflectance(chemin_tif):
    """Format A : fichier multibande déjà en réflectance."""
    with rasterio.open(chemin_tif) as src:
        numeros = numeros_bandes_reflectance(src.descriptions)
        bandes = {cle: src.read(n).astype("float32") for cle, n in numeros.items()}
        return bandes, src.transform, src.crs


def lire_masque(chemin_masque, forme):
    """Masque du SG1 : 1 = utilisable, NaN (ou autre) = inutilisable. Renvoie True si MAUVAIS."""
    with rasterio.open(chemin_masque) as src:
        m = src.read(1)
    if m.shape != forme:
        raise ValueError(f"Masque {Path(chemin_masque).name} de taille {m.shape} au lieu de {forme}")
    return ~(m == 1)    # NaN == 1 est faux -> mauvais


def lire_tif(chemin_tif):
    """Format B : 4 bandes brutes (red, green, nir, qualité)."""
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


def lire_tif_sg1(chemin_tif):
    """Format C : fichier réel du SG1, 4 bandes (red, green, nir08, masque), valeurs brutes."""
    with rasterio.open(chemin_tif) as src:
        if src.count != 4:
            raise ValueError(f"{Path(chemin_tif).name} contient {src.count} bande(s) au lieu de 4 "
                             "(red, green, nir08, masque)")
        descriptions = [(d or "").lower() for d in src.descriptions]
        noms = {"red": ("red",), "green": ("green",), "nir": ("nir", "nir08"), "masque": ("masque",)}
        numeros = {}
        for cle, mots in noms.items():
            for i, d in enumerate(descriptions):
                if d in mots:
                    numeros[cle] = i + 1
        if len(numeros) != 4:                       # descriptions absentes : on suppose l'ordre red, green, nir, masque
            numeros = {cle: i + 1 for i, cle in enumerate(("red", "green", "nir", "masque"))}
        bandes = {cle: src.read(n).astype("float32") for cle, n in numeros.items()}
        return bandes, src.transform, src.crs


def lire_images_retenues(chemin_csv):
    """Tableau du SG1 (images_retenues.csv, séparateur ";") -> dictionnaire {année: ligne du tableau}."""
    t = pd.read_csv(chemin_csv, sep=";")
    return {int(r["annee"]): r for _, r in t.iterrows()}


# ----------------------------------------------------------------------------
# Grille commune en Lambert 93
# ----------------------------------------------------------------------------
def _grille(xmin, ymin, xmax, ymax, resolution, geometries=None):
    xmin = np.floor(xmin / resolution) * resolution
    ymin = np.floor(ymin / resolution) * resolution
    xmax = np.ceil(xmax / resolution) * resolution
    ymax = np.ceil(ymax / resolution) * resolution
    largeur = int(round((xmax - xmin) / resolution))
    hauteur = int(round((ymax - ymin) / resolution))
    transform = from_origin(xmin, ymax, resolution, resolution)
    if geometries is None:
        dans_bassin = np.ones((hauteur, largeur), dtype=bool)
    else:
        dans_bassin = rasterize(
            geometries,
            out_shape=(hauteur, largeur),
            transform=transform,
            fill=0,
            default_value=1,
            dtype="uint8",
            all_touched=True,
        ).astype(bool)
    return {"forme": (hauteur, largeur), "transform": transform, "bassin": dans_bassin}


def construire_grille(chemin_bassins, resolution=30.0):
    bassins = gpd.read_file(chemin_bassins).to_crs(CRS_CIBLE)
    xmin, ymin, xmax, ymax = bassins.total_bounds
    return _grille(xmin, ymin, xmax, ymax, resolution, bassins.geometry)


def construire_grille_depuis_images(chemins_tif, resolution=30.0):
    """Utile pour tester sans fichier de bassins : grille L93 englobant toutes les images données."""
    emprises = []
    for chemin in chemins_tif:
        with rasterio.open(chemin) as src:
            emprises.append(transform_bounds(src.crs, CRS_CIBLE, *src.bounds))
    xmin = min(e[0] for e in emprises)
    ymin = min(e[1] for e in emprises)
    xmax = max(e[2] for e in emprises)
    ymax = max(e[3] for e in emprises)
    return _grille(xmin, ymin, xmax, ymax, resolution)


def estimer_bassin(chemins, grille):
    """Sans fichier de bassins (format C) : le bassin = pixels où la bande rouge existe dans au moins
    la moitié des images de la vallée. Évite de compter les trous d'une image (nuages, rayures de
    Landsat 7) comme "hors du bassin". Un vrai fichier de contours (CHEMIN_BASSINS) reste plus précis."""
    compte = np.zeros(grille["forme"], dtype="float32")
    for chemin in chemins:
        bandes, transform, crs = lire_tif_sg1(chemin)
        compte += np.isfinite(vers_grille(bandes["red"], transform, crs, grille, Resampling.nearest))
    grille["bassin"] = compte >= len(chemins) / 2


def nom_vallee(chemin):
    m = re.search(r"\d{8}_(.+)_reflectance$", Path(chemin).stem)
    if m:
        return m.group(1)
    m = re.match(r"^\d{4}_(.+)$", Path(chemin).stem)      # format C : <AAAA>_<bassin>
    return m.group(1) if m else "toutes"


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


# ----------------------------------------------------------------------------
# Calculs
# ----------------------------------------------------------------------------
def reflectance(dn, satellite, date):
    """Format B uniquement : nombres entiers -> réflectance de surface."""
    dn = dn.astype("float32")
    if satellite == "landsat":
        refl = dn * 2.75e-5 - 0.2
    else:
        decalage = -1000.0 if date >= DATE_DECALAGE_S2 else 0.0
        refl = (dn + decalage) / 10000.0
    refl[(dn == 0) | (dn >= DN_INVALIDE)] = np.nan     # 0 et 65535 : pas de vraie mesure
    return np.clip(refl, 0.0, 1.0)


def indice_normalise(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (a - b) / (a + b)
    res[~np.isfinite(res)] = np.nan
    return res.astype("float32")


def projeter(refl, mauvais_src, transform, crs, sat, grille):
    """Reprojette rouge/vert/PIR et le masque sur la grille. Renvoie (4, H, W) :
    bandes 0-2 = red, green, nir ; bande 3 = 1 si inutilisable (ou hors bassin)."""
    hauteur, largeur = grille["forme"]
    m_reflectance = Resampling.bilinear if sat == "landsat" else Resampling.average
    m_masque = Resampling.nearest if sat == "landsat" else Resampling.max

    raster = np.full((4, hauteur, largeur), np.nan, dtype="float32")
    for i, cle in enumerate(("red", "green", "nir")):
        raster[i] = vers_grille(refl[cle], transform, crs, grille, m_reflectance)

    # hors de l'image source, vers_grille renvoie NaN, et NaN != 0 -> "mauvais" : voulu
    mauvais = vers_grille(mauvais_src, transform, crs, grille, m_masque) != 0
    raster[3] = (mauvais | ~grille["bassin"]).astype("float32")
    return raster


def applique_masque(raster):
    grille_masque = raster[:3].copy()
    inutilisable = raster[3] == 1
    grille_masque[:, inutilisable] = np.nan
    grille_masque[:, np.isnan(grille_masque).any(axis=0)] = np.nan
    return grille_masque


def photo_NDVI(grille_masque):
    rouge, nir = grille_masque[0], grille_masque[2]
    return indice_normalise(nir, rouge)


def photo_NDWI(grille_masque):
    vert, nir = grille_masque[1], grille_masque[2]
    return indice_normalise(vert, nir)


def classe_pixel(p_NDVI, p_NDWI, gamme_couleurs=GAMME_COULEURS):
    """Codes : 1 eau, 2 roche et sol nu, 3 végétation rase, 4 forêt, 0 sans donnée (uint8)."""
    s_eau = gamme_couleurs["seuil_eau"]
    s_nu = gamme_couleurs["seuil_sol_nu"]
    s_foret = gamme_couleurs["seuil_foret"]
    s_art = gamme_couleurs["seuil_artificiel"]

    p_classes = np.full(p_NDVI.shape, NODATA_CLASSES, dtype="uint8")
    ok = np.isfinite(p_NDVI) & np.isfinite(p_NDWI)

    p_classes[ok & (p_NDVI < s_nu)] = 2
    p_classes[ok & (p_NDVI >= s_nu) & (p_NDVI < s_foret)] = 3
    p_classes[ok & (p_NDVI >= s_foret)] = 4
    p_classes[ok & (p_NDVI < s_art)] = 5      # artificiel : avant l'eau, pour ne pas écraser l'eau
    p_classes[ok & (p_NDWI > s_eau)] = 1      # l'eau l'emporte
    return p_classes


def seuils_otsu(p_NDVI, p_NDWI, seuil_eau=0.0):
    terre = p_NDVI[np.isfinite(p_NDVI) & np.isfinite(p_NDWI) & (p_NDWI <= seuil_eau)]
    if terre.size < 1000 or np.ptp(terre) < 1e-3:
        return (np.nan, np.nan)
    try:
        s = threshold_multiotsu(terre, classes=3)
        return float(s[0]), float(s[1])
    except ValueError:
        return (np.nan, np.nan)


def colorier_classes(p_classes, gamme_couleurs=GAMME_COULEURS):
    image = np.ones(p_classes.shape + (3,), dtype="float32")
    for code, couleur in gamme_couleurs["couleurs"].items():
        image[p_classes == code] = to_rgb(couleur)
    return image


# ----------------------------------------------------------------------------
# Sorties
# ----------------------------------------------------------------------------
def ecrire_raster(chemin, tableau, grille, dtype="float32", nodata=NODATA):
    profil = {
        "driver": "GTiff",
        "height": tableau.shape[0],
        "width": tableau.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": CRS_CIBLE,
        "transform": grille["transform"],
        "nodata": nodata,
        "compress": "deflate",
    }
    with rasterio.open(chemin, "w", **profil) as dst:
        dst.write(tableau.astype(dtype), 1)


def gener_histo(p_NDVI, p_NDWI, chemin="histogrammes.png", gamme_couleurs=None):
    classes = np.arange(-1.0, 1.0001, 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].hist(p_NDVI[np.isfinite(p_NDVI)], bins=classes, color="seagreen", edgecolor="white")
    axes[0].set_xlabel("NDVI")
    axes[0].set_ylabel("Nombre de pixels")

    axes[1].hist(p_NDWI[np.isfinite(p_NDWI)], bins=classes, color="steelblue", edgecolor="white")
    axes[1].set_xlabel("NDWI")

    if gamme_couleurs is not None:
        axes[0].axvline(gamme_couleurs["seuil_sol_nu"], color="k", label="seuil sol nu / végétation rase")
        axes[0].axvline(gamme_couleurs["seuil_foret"], color="k", ls="--", label="seuil végétation rase / forêt")
        axes[1].axvline(gamme_couleurs["seuil_eau"], color="k", label="seuil eau")
        axes[0].axvline(gamme_couleurs["seuil_artificiel"], color="k", ls="-.", label="seuil artificialisé / sol nu")
        for i, s in enumerate(seuils_otsu(p_NDVI, p_NDWI, gamme_couleurs["seuil_eau"])):
            if np.isfinite(s):
                axes[0].axvline(s, color="red", ls=":", label="Otsu (automatique)" if i == 0 else None)
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


# ----------------------------------------------------------------------------
# Traitement d'une image
# ----------------------------------------------------------------------------
def traiter_image(chemin_tif, grille, gamme_couleurs, dossier_sortie, satellite=None, date=None, infos=None):
    chemin_tif = Path(chemin_tif)
    photo = chemin_tif.stem
    identifiant = photo
    m = re.search(r"\d{8}_(.+)_reflectance$", photo)
    m_sg1 = None if m else re.match(r"^(\d{4})_(.+)$", photo)    # format C : <AAAA>_<bassin>
    if m_sg1:                                       # seule l'année est connue
        annee = int(m_sg1.group(1))
        info = infos.get(annee) if infos else None            # ligne du tableau images_retenues.csv, si fourni
        if info is not None:                                  # date exacte, satellite et identifiant donnés par le SG1
            date_txt = str(info["date"])
            d = pd.Timestamp(date_txt)
            sat = normaliser_satellite(satellite or info["satellite"])
            identifiant = str(info["id"])
        else:                                                 # seule l'année est connue
            sat = normaliser_satellite(satellite) if satellite else "landsat"   # fichiers du SG1 : Landsat 30 m (bande nir08)
            d = pd.Timestamp(year=annee, month=7, day=1)
            date_txt = str(annee)
    else:
        sat = normaliser_satellite(satellite) if satellite else deduire_satellite(photo)
        date = date if date else deduire_date(photo)
        d = pd.to_datetime(date, utc=True).tz_localize(None)
        date_txt = d.strftime("%Y-%m-%d")

    if m:                                           # format A (réflectance + masque séparé)
        vallee = m.group(1)
        refl, transform, crs = lire_reflectance(chemin_tif)
        chemin_masque = chemin_tif.with_name(f"{d.year}_{vallee}_masque.tif")
        if not chemin_masque.exists():
            raise FileNotFoundError(f"Masque introuvable : {chemin_masque.name}")
        mauvais_src = lire_masque(chemin_masque, refl["red"].shape)
        nom = f"{d.year}_{vallee}"
    elif m_sg1:                                     # format C (fichiers réels du SG1)
        bandes, transform, crs = lire_tif_sg1(chemin_tif)
        refl = {cle: reflectance(bandes[cle], sat, d) for cle in ("red", "green", "nir")}
        mauvais_src = ~(bandes["masque"] == 1)      # 1 = utilisable ; NaN (ou autre) = inutilisable
        nom = photo
    else:                                           # format B (4 bandes brutes)
        bandes, transform, crs = lire_tif(chemin_tif)
        refl = {cle: reflectance(bandes[cle], sat, d) for cle in ("red", "green", "nir")}
        qualite = bandes["qualite"]
        if sat == "landsat":
            mauvais_src = (qualite.astype("uint16") & LANDSAT_BITS_INUTILISABLES) != 0
        else:
            mauvais_src = np.isin(qualite, SCL_INUTILISABLES)
        nom = re.sub(r"[^\w.\-]", "_", photo)

    raster = projeter(refl, mauvais_src.astype("float32"), transform, crs, sat, grille)
    grille_masque = applique_masque(raster)
    p_NDVI = photo_NDVI(grille_masque)
    p_NDWI = photo_NDWI(grille_masque)
    p_classes = classe_pixel(p_NDVI, p_NDWI, gamme_couleurs)

    sortie = Path(dossier_sortie)
    (sortie / "histogrammes").mkdir(parents=True, exist_ok=True)
    ecrire_raster(sortie / f"{nom}_ndvi.tif", p_NDVI, grille)
    ecrire_raster(sortie / f"{nom}_ndwi.tif", p_NDWI, grille)
    ecrire_raster(sortie / f"{nom}_classes.tif", p_classes, grille, dtype="uint8", nodata=NODATA_CLASSES)
    gener_histo(p_NDVI, p_NDWI, str(sortie / "histogrammes" / f"hist_{nom}.png"), gamme_couleurs)

    if grille["bassin"].all():                      # pas de fichier de bassins : le bassin = pixels où l'image a des valeurs
        n_bassin = int(np.isfinite(raster[0]).sum())
    else:
        n_bassin = int(grille["bassin"].sum())
    n_valide = int((p_classes != NODATA_CLASSES).sum())
    bilan = {"identifiant": identifiant, "date": date_txt, "satellite": sat,
             "pct_pixels_utilisables": round(100 * n_valide / n_bassin, 2)}
    for code, nom_classe in gamme_couleurs["noms"].items():
        bilan[f"pct_{nom_classe}"] = round(100 * float((p_classes == code).sum()) / max(n_valide, 1), 2)
    return bilan


def lancer(chemin_tif, chemin_bassins=None, dossier_sortie="sorties", resolution=30.0,
           satellite=None, date=None, chemin_csv=None):
    infos = lire_images_retenues(chemin_csv) if chemin_csv else None
    chemin_tif = Path(chemin_tif)
    if not chemin_tif.exists():
        raise FileNotFoundError(
            f"Chemin introuvable : {chemin_tif}\n"
            f"Dossier de travail actuel : {Path.cwd()}\n"
            "-> le zip doit être EXTRAIT, et le chemin doit être complet "
            r"(ex. C:\Users\...\Satellite\donnees_fausses\sorties_SG1)"
        )
    if chemin_tif.is_dir():
        fichiers = sorted(chemin_tif.glob("*_reflectance.tif"))     # format A
        if not fichiers:                                            # sinon format B
            fichiers = sorted(chemin_tif.glob("*.tif"))
    else:
        fichiers = [chemin_tif]
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier .tif trouvé dans {chemin_tif}")

    if chemin_bassins:
        grille_unique = construire_grille(chemin_bassins, resolution)
        grilles = {nom_vallee(f): grille_unique for f in fichiers}
    else:
        # une grille par vallée, commune à toutes les dates de cette vallée
        grilles = {}
        for v in sorted({nom_vallee(f) for f in fichiers}):
            fichiers_v = [f for f in fichiers if nom_vallee(f) == v]
            grilles[v] = construire_grille_depuis_images(fichiers_v, resolution)
            if all(re.match(r"^\d{4}_", f.stem) for f in fichiers_v):        # format C
                estimer_bassin(fichiers_v, grilles[v])

    bilans = []
    for fichier in fichiers:
        try:
            bilans.append(traiter_image(fichier, grilles[nom_vallee(fichier)], GAMME_COULEURS,
                                        dossier_sortie, satellite, date, infos))
            print("OK    ", fichier.name)
        except Exception as e:
            print("ERREUR", fichier.name, ":", e)
    if bilans:
        tableau = pd.DataFrame(bilans)
        Path(dossier_sortie).mkdir(parents=True, exist_ok=True)
        tableau.to_csv(Path(dossier_sortie) / "bilan_pretraitement.csv", index=False)
        return tableau


if __name__ == "__main__":
    # --- à adapter ---
    # Chemin COMPLET du dossier extrait (clic droit sur le dossier > "Copier le chemin")
    CHEMIN_TIF = r"H:\maths\info\sorties_test"
    CHEMIN_BASSINS = None                                   # ex. "bassins.gpkg" ; None = grille déduite de l'image
    DOSSIER_SORTIE = r"H:\TD_info\donnees\donnees_calculees\sorties_SG2"
    CHEMIN_CSV = r"H:\maths\info\sorties_test\images_retenues.csv"   # le chemin complet du tableau  # tableau du SG1, ex. r"H:\TD_info\donnees\images_retenues.csv" ; None = on ne connaît que l'année
    SATELLITE = None   # None = déduit du nom (LT05, LC08, S2A...)
    DATE = None        # None = déduite du nom (AAAAMMJJ)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    bilan = lancer(CHEMIN_TIF, CHEMIN_BASSINS, DOSSIER_SORTIE, satellite=SATELLITE, date=DATE, chemin_csv=CHEMIN_CSV)
    print(bilan)
    # Cartes en couleur des classes (une image PNG par fichier *_classes.tif)
    # Léonie - sous-groupe 2
    from pathlib import Path
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")          # enlever cette ligne si on veut voir les images dans Spyder
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import rasterio

    DOSSIER_SORTIE = r"H:\TD_info\donnees\donnees_calculees\sorties_SG2"   # le même dossier que dans tache3.py

    COULEURS = ["white", "blue", "sienna", "yellowgreen", "darkgreen", "firebrick"]   # 0,1,2,3,4,5
    NOMS = ["sans donnée", "eau", "roche / sol nu", "végétation rase", "forêt", "artificiel"]
    cmap = ListedColormap(COULEURS)

    dossier = Path(DOSSIER_SORTIE)
    sortie = dossier / "cartes_couleur"
    sortie.mkdir(exist_ok=True)

    for f in sorted(dossier.glob("*_classes.tif")):
        with rasterio.open(f) as src:
            classes = src.read(1)
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(classes, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        ax.set_title(f.stem.replace("_classes", ""))
        ax.axis("off")
        ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(COULEURS, NOMS)],
                  loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
        fig.savefig(sortie / (f.stem.replace("_classes", "") + "_carte.png"), dpi=100, bbox_inches="tight")
        plt.close(fig)
        print("OK", f.name)
    print("Images dans :", sortie)

    # ---- Une planche par vallée : toutes les années sur une seule image ----
    for vallee in ["Ossau_Oloron", "Saison_Mauleon"]:
        fichiers = sorted(dossier.glob(f"*_{vallee}_classes.tif"))
        if not fichiers:
            continue
        n = len(fichiers)
        ncol = 7
        nlig = int(np.ceil(n / ncol))
        fig, axes = plt.subplots(nlig, ncol, figsize=(2.2 * ncol, 2.6 * nlig))
        axes = np.atleast_1d(axes).ravel()
        for ax in axes:
            ax.axis("off")
        for ax, f in zip(axes, fichiers):
            with rasterio.open(f) as src:
                classes = src.read(1)
            ax.imshow(classes, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
            ax.set_title(f.name[:4], fontsize=9)
        fig.legend(handles=[Patch(color=c, label=n_) for c, n_ in zip(COULEURS, NOMS)],
                   loc="lower center", ncol=5, fontsize=10)
        fig.suptitle(vallee.replace("_", " "), fontsize=14)
        fig.savefig(sortie / f"planche_{vallee}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("OK planche", vallee)
