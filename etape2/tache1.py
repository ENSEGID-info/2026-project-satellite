#Lyla
 
 #fonctions

import re
from pathlib import Path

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
DOSSIER_ENTREES = "entrees"
NODATA_INDICE = -9999.0
NODATA_CLASSE = 255

BANDES = {
    "landsat":   {"red": "red", "green": "green", "nir": "nir08", "qualite": "qa_pixel"},
    "sentinel2": {"red": "red", "green": "green", "nir": "nir",   "qualite": "scl"},
}
LANDSAT_BITS_INUTILISABLES = 0b111111
SCL_INUTILISABLES = [0, 1, 3, 8, 9, 10, 11]
DATE_DECALAGE_S2 = pd.Timestamp("2022-01-25")

GAMME_COULEURS = {
    "seuil_eau": 0.0,
    "seuil_sol_nu": 0.25,
    "seuil_foret": 0.55,
    "couleurs": {1: "royalblue", 2: "lightgray", 3: "yellowgreen", 4: "darkgreen"},
    "noms": {1: "eau", 2: "roche et sol nu", 3: "végétation rase", 4: "forêt"},
}


def normaliser_satellite(texte):
    t = str(texte).lower()
    if "landsat" in t or t.startswith("l"):
        return "landsat"
    if "sentinel" in t or t.startswith("s"):
        return "sentinel2"
    raise ValueError(f"Satellite non reconnu : {texte!r}")


def trouver_bande(dossier, ident, nom):
    for chemin in (dossier / ident / f"{nom}.tif", dossier / f"{ident}_{nom}.tif"):
        if chemin.exists():
            return chemin
    for chemin in sorted(dossier.rglob("*.tif")):
        mots = re.split(r"[_\-. ]", chemin.stem.lower())
        if ident.lower() in str(chemin).lower() and nom.lower() in mots:
            return chemin
    raise FileNotFoundError(f"Bande {nom!r} introuvable pour {ident!r} dans {dossier}")


def lire_bande(chemin):
    with rasterio.open(chemin) as src:
        return src.read(1), src.transform, src.crs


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


def vers_grille(tableau, transform, crs, grille, methode, dtype, nodata):
    hauteur, largeur = grille["forme"]
    destination = np.full((hauteur, largeur), nodata, dtype=dtype)
    reproject(
        source=tableau.astype(dtype),
        destination=destination,
        src_transform=transform,
        src_crs=crs,
        src_nodata=nodata,
        dst_transform=grille["transform"],
        dst_crs=CRS_CIBLE,
        dst_nodata=nodata,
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


def indice_normalise(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (a - b) / (a + b)
    res[~np.isfinite(res)] = np.nan
    return res.astype("float32")


def ecrire_raster(chemin, tableau, grille, dtype, nodata):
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


def seuils_otsu(p_NDVI, p_NDWI, seuil_eau=0.0):
    terre = p_NDVI[np.isfinite(p_NDVI) & (p_NDWI <= seuil_eau)]
    if terre.size < 1000 or np.ptp(terre) < 1e-3:
        return (np.nan, np.nan)
    try:
        s = threshold_multiotsu(terre, classes=3)
        return float(s[0]), float(s[1])
    except ValueError:
        return (np.nan, np.nan)


def projete_raster(photo, satellite, date, grille, dossier=DOSSIER_ENTREES):
    sat = normaliser_satellite(satellite)
    date = pd.to_datetime(date, utc=True).tz_localize(None)
    noms = BANDES[sat]
    hauteur, largeur = grille["forme"]
    dossier = Path(dossier)

    m_reflectance = Resampling.bilinear if sat == "landsat" else Resampling.average
    m_masque = Resampling.nearest if sat == "landsat" else Resampling.max

    raster = np.full((4, hauteur, largeur), np.nan, dtype="float32")

    for i, cle in enumerate(("red", "green", "nir")):
        dn, transform, crs = lire_bande(trouver_bande(dossier, photo, noms[cle]))
        raster[i] = vers_grille(reflectance(dn, sat, date), transform, crs, grille,
                                m_reflectance, "float32", np.nan)

    qualite, transform, crs = lire_bande(trouver_bande(dossier, photo, noms["qualite"]))
    if sat == "landsat":
        mauvais = ((qualite.astype("uint16") & LANDSAT_BITS_INUTILISABLES) != 0)
    else:
        mauvais = np.isin(qualite, SCL_INUTILISABLES)
    mauvais = vers_grille(mauvais.astype("uint8"), transform, crs, grille, m_masque, "uint8", 255) != 0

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
    s_eau = gamme_couleurs["seuil_eau"]
    s_nu = gamme_couleurs["seuil_sol_nu"]
    s_foret = gamme_couleurs["seuil_foret"]

    p_classes = np.full(p_NDVI.shape, NODATA_CLASSE, dtype="uint8")
    ok = np.isfinite(p_NDVI) & np.isfinite(p_NDWI)

    p_classes[ok & (p_NDVI < s_nu)] = 2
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

    axes[0].hist(p_NDVI[np.isfinite(p_NDVI)], bins=classes, color="seagreen", edgecolor="white")
    axes[0].set_xlabel("NDVI")
    axes[0].set_ylabel("Nombre de pixels")

    axes[1].hist(p_NDWI[np.isfinite(p_NDWI)], bins=classes, color="steelblue", edgecolor="white")
    axes[1].set_xlabel("NDWI")

    if gamme_couleurs is not None:
        axes[0].axvline(gamme_couleurs["seuil_sol_nu"], color="k", label="seuil sol nu / végétation rase")
        axes[0].axvline(gamme_couleurs["seuil_foret"], color="k", ls="--", label="seuil végétation rase / forêt")
        axes[1].axvline(gamme_couleurs["seuil_eau"], color="k", label="seuil eau")
        for i, s in enumerate(seuils_otsu(p_NDVI, p_NDWI, gamme_couleurs["seuil_eau"])):
            if np.isfinite(s):
                axes[0].axvline(s, color="red", ls=":", label="Otsu (automatique)" if i == 0 else None)
        axes[0].legend(fontsize=8)
        axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


def traiter_image(photo, satellite, date, grille, gamme_couleurs, dossier_entrees, dossier_sortie):
    raster = projete_raster(photo, satellite, date, grille, dossier_entrees)
    grille_masque = applique_masque(raster)
    p_NDVI = photo_NDVI(grille_masque)
    p_NDWI = photo_NDWI(grille_masque)
    p_classes = classe_pixel(p_NDVI, p_NDWI, gamme_couleurs)

    nom = re.sub(r"[^\w.\-]", "_", str(photo))
    sortie = Path(dossier_sortie)
    for sous_dossier in ("ndvi", "ndwi", "classes", "histogrammes"):
        (sortie / sous_dossier).mkdir(parents=True, exist_ok=True)

    ecrire_raster(sortie / "ndvi" / f"ndvi_{nom}.tif", np.where(np.isfinite(p_NDVI), p_NDVI, NODATA_INDICE),
                  grille, "float32", NODATA_INDICE)
    ecrire_raster(sortie / "ndwi" / f"ndwi_{nom}.tif", np.where(np.isfinite(p_NDWI), p_NDWI, NODATA_INDICE),
                  grille, "float32", NODATA_INDICE)
    ecrire_raster(sortie / "classes" / f"classes_{nom}.tif", p_classes, grille, "uint8", NODATA_CLASSE)
    gener_histo(p_NDVI, p_NDWI, str(sortie / "histogrammes" / f"hist_{nom}.png"), gamme_couleurs)

    n_bassin = int(grille["bassin"].sum())
    n_valide = int((p_classes != NODATA_CLASSE).sum())
    bilan = {"identifiant": photo, "date": str(date), "satellite": satellite,
             "pct_pixels_utilisables": round(100 * n_valide / n_bassin, 2)}
    for code, nom_classe in gamme_couleurs["noms"].items():
        bilan[f"pct_{nom_classe}"] = round(100 * float((p_classes == code).sum()) / max(n_valide, 1), 2)
    return bilan


def lancer(chemin_csv, dossier_entrees, chemin_bassins, dossier_sortie="sorties", resolution=30.0):
    grille = construire_grille(chemin_bassins, resolution)
    images = pd.read_csv(chemin_csv)
    bilans = []
    for _, ligne in images.iterrows():
        try:
            bilans.append(traiter_image(ligne["identifiant"], ligne["satellite"], ligne["date"],
                                        grille, GAMME_COULEURS, dossier_entrees, dossier_sortie))
            print("OK    ", ligne["identifiant"])
        except Exception as e:
            print("ERREUR", ligne["identifiant"], ":", e)
    if bilans:
        tableau = pd.DataFrame(bilans)
        Path(dossier_sortie).mkdir(parents=True, exist_ok=True)
        tableau.to_csv(Path(dossier_sortie) / "bilan_pretraitement.csv", index=False)
        return tableau


CHEMIN_CSV = "tableau_images.csv"
DOSSIER_ENTREES_IMAGES = "entrees"
CHEMIN_BASSINS = "bassins.gpkg"
DOSSIER_SORTIE = "sorties"

bilan = lancer(CHEMIN_CSV, DOSSIER_ENTREES_IMAGES, CHEMIN_BASSINS, DOSSIER_SORTIE)
bilan
 