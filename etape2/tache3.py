#Leonie
<<<<<<< HEAD
"""Projet Satellite - sous-groupe 2 : prétraitement et indices de végétation.

Entrée (venant du sous-groupe 1) : pour chaque date, des GeoTIFF découpés sur
les bassins : red, green, nir (nir08 pour Landsat) et un masque des pixels
inutilisables (convention : 1 / True = inutilisable, 0 / False = utilisable).

Sortie (vers le sous-groupe 3) : pour chaque date, un raster NDVI, un raster
NDWI (NaN = sans donnée) et une carte de classes, sur une grille commune en
Lambert 93 (EPSG:2154).
"""

import numpy as np
import matplotlib.pyplot as plt

CRS_L93 = "EPSG:2154"

# Codes des classes (0 = sans donnée)
CLASSE_NODATA = 0
CLASSE_EAU = 1
CLASSE_SOL_NU = 2      # roche et sol nu, dont les bancs de graviers
CLASSE_VEG_RASE = 3
CLASSE_FORET = 4

# Seuils de départ (valeurs typiques) : à justifier / ajuster avec les histogrammes
SEUILS_DEFAUT = {
    "ndwi_eau": 0.0,      # NDWI > seuil -> eau
    "ndvi_sol_nu": 0.2,   # NDVI < seuil -> roche / sol nu
    "ndvi_foret": 0.5,    # NDVI >= seuil -> forêt (entre les deux : végétation rase)
}

# Une couleur par classe (pour les cartes)
COULEURS_CLASSES = {
    CLASSE_EAU: "#1f78b4",
    CLASSE_SOL_NU: "#d9c9a3",
    CLASSE_VEG_RASE: "#b2df8a",
    CLASSE_FORET: "#1b5e20",
}


# ---------------------------------------------------------------- point 1

def projete_raster(chemin_photo: str, resolution_m: float = 30.0,
                   profil_ref: dict = None) -> tuple:
    """Reprojette une bande en Lambert 93 sur une grille commune (pixels).

    Parameters
    ----------
    chemin_photo : str
        Chemin du GeoTIFF d'une bande (ou du masque) à traiter.
    resolution_m : float
        Taille d'un pixel de la grille de sortie (m). Ignoré si profil_ref est donné.
    profil_ref : dict
        Profil (transform, width, height) d'une grille déjà calculée, pour que
        toutes les dates et toutes les bandes soient sur exactement la même grille.
        Si None, la grille est calculée à partir de l'image.

    Returns
    -------
    raster : np.ndarray
        Grille 2D (float32), Lambert 93, NaN là où il n'y a pas de donnée.
    profil : dict
        transform, width, height, crs de la grille (à réutiliser comme profil_ref).
    """
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling

    with rasterio.open(chemin_photo) as src:
        if profil_ref is None:
            transform, largeur, hauteur = calculate_default_transform(
                src.crs, CRS_L93, src.width, src.height, *src.bounds,
                resolution=resolution_m)
        else:
            transform = profil_ref["transform"]
            largeur, hauteur = profil_ref["width"], profil_ref["height"]

        raster = np.full((hauteur, largeur), np.nan, dtype="float32")
        reproject(source=rasterio.band(src, 1), destination=raster,
                  src_nodata=src.nodata, dst_transform=transform,
                  dst_crs=CRS_L93, dst_nodata=np.nan,
                  resampling=Resampling.nearest)

    profil = {"transform": transform, "width": largeur,
              "height": hauteur, "crs": CRS_L93}
    return raster, profil


def calibre_reflectance(raster: np.ndarray, satellite: str) -> np.ndarray:
    """Convertit les valeurs brutes (DN) d'une bande en réflectance (0 à 1).

    Parameters
    ----------
    raster : np.ndarray
        Bande brute (DN), NaN = sans donnée.
    satellite : str
        "landsat" (niveau 2 : DN * 0.0000275 - 0.2) ou "sentinel2" (DN / 10000).

    Returns
    -------
    reflectance : np.ndarray
        Réflectance de surface, bornée entre 0 et 1, même forme que raster.
    """
    if satellite == "landsat":
        refl = raster * 0.0000275 - 0.2
    elif satellite == "sentinel2":
        refl = raster / 10000.0
    else:
        raise ValueError("satellite doit valoir 'landsat' ou 'sentinel2'")
    return np.clip(refl, 0.0, 1.0)


def applique_masque(raster: np.ndarray, masque_inutilisable: np.ndarray) -> np.ndarray:
    """Met à NaN les pixels inutilisables (nuages, ombres, neige, vides).

    Parameters
    ----------
    raster : np.ndarray
        Grille 2D (réflectance d'une bande).
    masque_inutilisable : np.ndarray
        Grille 2D de même forme : 1 / True = pixel inutilisable, 0 / False = utilisable.
        Les NaN du masque (hors zone) sont considérés inutilisables.

    Returns
    -------
    grille_masque : np.ndarray
        Copie de raster (float32) avec NaN sur les pixels inutilisables.
    """
    if raster.shape != masque_inutilisable.shape:
        raise ValueError("raster et masque doivent avoir la même forme")
    masque = np.nan_to_num(masque_inutilisable.astype("float32"), nan=1.0).astype(bool)
    grille_masque = raster.astype("float32").copy()
    grille_masque[masque] = np.nan
    return grille_masque


def photo_NDVI(rouge_masque: np.ndarray, proche_ir_masque: np.ndarray) -> np.ndarray:
    """Calcule le NDVI = (PIR - rouge) / (PIR + rouge) sur les pixels utilisables.

    Parameters
    ----------
    rouge_masque : np.ndarray
        Réflectance de la bande rouge, avec NaN sur les pixels inutilisables.
    proche_ir_masque : np.ndarray
        Réflectance de la bande proche infrarouge, avec NaN sur les pixels inutilisables.

    Returns
    -------
    p_NDVI : np.ndarray
        NDVI (sans unité, entre -1 et 1), NaN = sans donnée.
    """
    somme = proche_ir_masque + rouge_masque
    with np.errstate(divide="ignore", invalid="ignore"):
        p_NDVI = (proche_ir_masque - rouge_masque) / somme
    p_NDVI[somme == 0] = np.nan
    return p_NDVI


def photo_NDWI(vert_masque: np.ndarray, proche_ir_masque: np.ndarray) -> np.ndarray:
    """Calcule le NDWI (McFeeters) = (vert - PIR) / (vert + PIR).

    Parameters
    ----------
    vert_masque : np.ndarray
        Réflectance de la bande verte, avec NaN sur les pixels inutilisables.
    proche_ir_masque : np.ndarray
        Réflectance de la bande proche infrarouge, avec NaN sur les pixels inutilisables.

    Returns
    -------
    p_NDWI : np.ndarray
        NDWI (sans unité, entre -1 et 1), NaN = sans donnée.
    """
    somme = vert_masque + proche_ir_masque
    with np.errstate(divide="ignore", invalid="ignore"):
        p_NDWI = (vert_masque - proche_ir_masque) / somme
    p_NDWI[somme == 0] = np.nan
    return p_NDWI


# ---------------------------------------------------------------- point 2

def classe_pixel(p_NDVI: np.ndarray, p_NDWI: np.ndarray,
                 seuils: dict = None) -> np.ndarray:
    """Classe chaque pixel : eau, roche / sol nu, végétation rase, forêt.

    Parameters
    ----------
    p_NDVI : np.ndarray
        NDVI (NaN = sans donnée).
    p_NDWI : np.ndarray
        NDWI (NaN = sans donnée), même forme que p_NDVI.
    seuils : dict
        Seuils de classification, clés "ndwi_eau", "ndvi_sol_nu", "ndvi_foret".
        Si None, SEUILS_DEFAUT est utilisé.

    Returns
    -------
    p_couleurs : np.ndarray
        Grille d'entiers (uint8) : 0 sans donnée, 1 eau, 2 roche / sol nu,
        3 végétation rase, 4 forêt. COULEURS_CLASSES donne la couleur de chaque classe.
    """
    if seuils is None:
        seuils = SEUILS_DEFAUT
    p_couleurs = np.full(p_NDVI.shape, CLASSE_NODATA, dtype="uint8")

    valide = ~np.isnan(p_NDVI) & ~np.isnan(p_NDWI)
    eau = valide & (p_NDWI > seuils["ndwi_eau"])
    sol_nu = valide & ~eau & (p_NDVI < seuils["ndvi_sol_nu"])
    foret = valide & ~eau & (p_NDVI >= seuils["ndvi_foret"])
    veg_rase = valide & ~eau & ~sol_nu & ~foret

    p_couleurs[eau] = CLASSE_EAU
    p_couleurs[sol_nu] = CLASSE_SOL_NU
    p_couleurs[veg_rase] = CLASSE_VEG_RASE
    p_couleurs[foret] = CLASSE_FORET
    return p_couleurs


# ---------------------------------------------------------------- point 3

def gener_histo(p_NDVI: np.ndarray, p_NDWI: np.ndarray, seuils: dict = None,
                chemin_sortie: str = None) -> plt.Figure:
    """Trace les histogrammes du NDVI et du NDWI avec les seuils de classification.

    Sert à justifier (et ajuster) les seuils choisis dans classe_pixel.

    Parameters
    ----------
    p_NDVI : np.ndarray
        NDVI (NaN ignorés).
    p_NDWI : np.ndarray
        NDWI (NaN ignorés).
    seuils : dict
        Seuils tracés en lignes verticales. Si None, SEUILS_DEFAUT.
    chemin_sortie : str
        Si donné, la figure est enregistrée à ce chemin (PNG).

    Returns
    -------
    fig : plt.Figure
        Figure à deux panneaux (histogramme NDVI, histogramme NDWI).
    """
    if seuils is None:
        seuils = SEUILS_DEFAUT
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.hist(p_NDVI[~np.isnan(p_NDVI)], bins=100, color="#4c9a2a")
    ax1.axvline(seuils["ndvi_sol_nu"], color="k", ls="--", label="seuil sol nu")
    ax1.axvline(seuils["ndvi_foret"], color="r", ls="--", label="seuil forêt")
    ax1.set(title="NDVI", xlabel="NDVI", ylabel="nombre de pixels")
    ax1.legend()

    ax2.hist(p_NDWI[~np.isnan(p_NDWI)], bins=100, color="#1f78b4")
    ax2.axvline(seuils["ndwi_eau"], color="k", ls="--", label="seuil eau")
    ax2.set(title="NDWI", xlabel="NDWI", ylabel="nombre de pixels")
    ax2.legend()

    fig.tight_layout()
    if chemin_sortie is not None:
        fig.savefig(chemin_sortie, dpi=150)
    return fig


if __name__ == "__main__":
    # Mini test sur des données inventées (4 pixels : eau, sol nu, prairie, forêt)
    rouge = np.array([[0.05, 0.30], [0.12, 0.03]], dtype="float32")
    vert = np.array([[0.10, 0.30], [0.10, 0.05]], dtype="float32")
    pir = np.array([[0.02, 0.35], [0.30, 0.35]], dtype="float32")
    masque = np.zeros((2, 2))

    ndvi = photo_NDVI(applique_masque(rouge, masque), applique_masque(pir, masque))
    ndwi = photo_NDWI(applique_masque(vert, masque), applique_masque(pir, masque))
    print(classe_pixel(ndvi, ndwi))  # attendu : [[1 2] [3 4]]
=======
def calculer_moyenne(donnees):
    """Exemple : renvoie la moyenne d'une liste."""
    return sum(donnees) / len(donnees)
>>>>>>> origin/sous-equipe-2
