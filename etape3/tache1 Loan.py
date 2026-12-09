# -*- coding: utf-8 -*-
"""
Script Spyder : separer_zones_vallee.py (Version entrées réelles - Lambert 93)
Sous-groupe 3 (Manon, Loan) - Workflow satellite

Entrées attendues :
- grille_rgb_path : GeoTIFF RGB (3 bandes uint8) issu de la classification des pixels
- mnt_path        : GeoTIFF du Modèle Numérique de Terrain (altitude en mètres)
- bd_topage_path  : couche vectorielle BD TOPAGE (.shp ou .gpkg) des cours d'eau
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
import geopandas as gpd


def charger_grille_rgb(chemin_rgb: str | Path) -> tuple[np.ndarray, dict]:
    """
    Charge une image RGB (3 bandes) et retourne (array_hwc, profil_rasterio).
    """
    with rasterio.open(chemin_rgb) as src:
        # Lecture des 3 premières bandes -> (3, H, W) puis transposition en (H, W, 3)
        rgb = src.read([1, 2, 3]).astype(np.uint8)
        grille_rgb = np.transpose(rgb, (1, 2, 0))
        profil = src.meta.copy()
        res_x, res_y = src.res
        if not np.isclose(abs(res_x), abs(res_y), rtol=1e-2):
            print(f"Attention : pixels non carrés ({res_x} m x {res_y} m), moyenne utilisée.")
        profil["resolution_m"] = float((abs(res_x) + abs(res_y)) / 2.0)
    return grille_rgb, profil


def charger_mnt_aligne(chemin_mnt: str | Path, profil_ref: dict) -> np.ndarray:
    """
    Charge le MNT et le rééchantillonne/réprojette si nécessaire sur la grille exacte
    de référence (même emprise, résolution et projection Lambert 93).
    """
    h_ref, w_ref = profil_ref["height"], profil_ref["width"]
    mnt_aligne = np.full((h_ref, w_ref), np.nan, dtype=np.float32)

    with rasterio.open(chemin_mnt) as src:
        nodata = src.nodata
        mnt_src = src.read(1).astype(np.float32)
        if nodata is not None:
            mnt_src[mnt_src == nodata] = np.nan

        reproject(
            source=mnt_src,
            destination=mnt_aligne,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=profil_ref["transform"],
            dst_crs=profil_ref["crs"],
            resampling=Resampling.bilinear,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
    return mnt_aligne


def rasteriser_bd_topage(chemin_bd_topage: str | Path, profil_ref: dict) -> np.ndarray:
    """
    Charge la couche vectorielle BD TOPAGE, la reprojette dans le CRS de référence
    (Lambert 93) si besoin et la rastérise sur la grille exacte du raster de référence.
    Retourne un masque booléen (True = pixel du cours d'eau).
    """
    gdf = gpd.read_file(chemin_bd_topage)
    if gdf.empty:
        raise ValueError("La couche BD TOPAGE chargée est vide.")

    crs_ref = profil_ref["crs"]
    if gdf.crs is not None and gdf.crs != crs_ref:
        gdf = gdf.to_crs(crs_ref)

    # Nettoyage des géométries nulles ou vides
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]

    # Optionnel : filtrer un cours d'eau précis si besoin, ex. :
    # gdf = gdf[gdf["NOM_COURS_"] == "Nom de la rivière"]

    shapes = ((geom, 1) for geom in gdf.geometry)
    masque_int = rasterize(
        shapes=shapes,
        out_shape=(profil_ref["height"], profil_ref["width"]),
        transform=profil_ref["transform"],
        fill=0,
        all_touched=True,  # Important pour assurer la continuité des lignes fines
        dtype=np.uint8,
    )
    return masque_int == 1


def calculer_pente_reference_lit(
    mnt: np.ndarray, masque_cours_eau: np.ndarray, resolution_m: float
) -> float:
    """
    Calcule la pente longitudinale moyenne du lit du cours d'eau principal (en m/m).
    """
    altitudes_lit = mnt[masque_cours_eau]
    altitudes_valides = altitudes_lit[~np.isnan(altitudes_lit)]

    if altitudes_valides.size < 2:
        raise ValueError(
            "Pas assez de pixels MNT valides le long du cours d'eau pour calculer la pente."
        )

    denivele_total = float(np.max(altitudes_valides) - np.min(altitudes_valides))
    nb_pixels_lit = int(np.sum(masque_cours_eau & ~np.isnan(mnt)))
    longueur_lit_m = max(nb_pixels_lit * resolution_m, resolution_m)

    return denivele_total / longueur_lit_m


def separer_zones_vallee(
    grille_rgb: np.ndarray,
    mnt: np.ndarray,
    masque_cours_eau: np.ndarray,
    resolution_m: float,
    facteur_seuil_pente: float = 5.0,
    facteur_assombrissement_versant: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sépare le fond de vallée et les versants selon la pente transversale (perpendiculaire
    au cours d'eau) comparée à un seuil dérivé de la pente du lit principal.
    """
    pente_lit_ref = calculer_pente_reference_lit(mnt, masque_cours_eau, resolution_m)
    seuil_pente = pente_lit_ref * facteur_seuil_pente

    print(f"Pente longitudinale du lit de référence : {pente_lit_ref * 100:.2f} %")
    print(f"Seuil de pente transversale retenu     : {seuil_pente * 100:.2f} %")

    # Distance perpendiculaire au cours d'eau le plus proche (en mètres)
    distances_pixels, indices_plus_proche = distance_transform_edt(
        ~masque_cours_eau, return_indices=True
    )
    distance_perpendiculaire_m = distances_pixels * resolution_m

    # Altitude du point du cours d'eau le plus proche (profil en long)
    altitude_lit_proche = mnt[indices_plus_proche[0], indices_plus_proche[1]]

    # Dénivelé et pente perpendiculaire à l'axe de la vallée
    denivele_transversal = np.maximum(0.0, mnt - altitude_lit_proche)

    with np.errstate(divide="ignore", invalid="ignore"):
        pente_transversale = np.where(
            distance_perpendiculaire_m > 0,
            denivele_transversal / distance_perpendiculaire_m,
            0.0,
        )

    # Pixels avec MNT manquant : par sécurité marqués hors fond de vallée (False)
    mnt_valide = ~np.isnan(mnt) & ~np.isnan(altitude_lit_proche)
    masque_fond_vallee = mnt_valide & (pente_transversale <= seuil_pente)

    # Image RGB de sortie : fond de vallée conservé, versants nuancés
    image_sortie_rgb = np.zeros_like(grille_rgb, dtype=np.uint8)
    image_sortie_rgb[masque_fond_vallee] = grille_rgb[masque_fond_vallee]
    image_sortie_rgb[~masque_fond_vallee] = np.clip(
        grille_rgb[~masque_fond_vallee] * facteur_assombrissement_versant, 0, 255
    ).astype(np.uint8)

    return masque_fond_vallee, image_sortie_rgb


def sauvegarder_resultats(
    chemin_sortie_rgb: str | Path,
    chemin_sortie_masque: str | Path,
    image_rgb: np.ndarray,
    masque_fond_vallee: np.ndarray,
    profil_ref: dict,
) -> None:
    """
    Exporte l'image RGB résultante et le masque fond de vallée/versants en GeoTIFF
    avec la géoréférence Lambert 93 d'origine.
    """
    profil_rgb = profil_ref.copy()
    profil_rgb.update(
        driver="GTiff",
        dtype=rasterio.uint8,
        count=3,
        compress="lzw",
    )
    profil_rgb.pop("resolution_m", None)

    with rasterio.open(chemin_sortie_rgb, "w", **profil_rgb) as dst:
        dst.write(np.transpose(image_rgb, (2, 0, 1)))

    profil_masque = profil_ref.copy()
    profil_masque.update(
        driver="GTiff",
        dtype=rasterio.uint8,
        count=1,
        nodata=255,
        compress="lzw",
    )
    profil_masque.pop("resolution_m", None)

    # 1 = fond de vallée, 0 = versant
    masque_uint8 = masque_fond_vallee.astype(np.uint8)
    with rasterio.open(chemin_sortie_masque, "w", **profil_masque) as dst:
        dst.write(masque_uint8, 1)


def afficher_vallee(
    grille_entree: np.ndarray,
    mnt: np.ndarray,
    masque_fond: np.ndarray,
    grille_sortie: np.ndarray,
) -> None:
    """
    Affiche les 4 panneaux de contrôle dans Spyder.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    axes[0].imshow(grille_entree)
    axes[0].set_title("1. Grille RGB d'entrée\n(classes.tif)")

    im_mnt = axes[1].imshow(mnt, cmap="terrain")
    axes[1].set_title("2. MNT aligné\n(altitude en m)")
    plt.colorbar(im_mnt, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(masque_fond, cmap="coolwarm_r")
    axes[2].set_title("3. Zones séparées\n(Bleu = Fond | Rouge = Versant)")

    axes[3].imshow(grille_sortie)
    axes[3].set_title("4. Image exploitable RGB\n(environnement par zone)")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()


# ==============================================================================
# EXECUTION DANS SPYDER : REMPLACER LES CHEMINS CI-DESSOUS PAR VOS FICHIERS
# ==============================================================================
if __name__ == "__main__":
    # --- 1. Chemins d'entrée (à adapter selon votre dossier projet) ---
    DOSSIER_DATA = Path(r"chemin/vers/vos/donnees")
    CHEMIN_CLASSES_RGB = DOSSIER_DATA / "classes.tif"
    CHEMIN_MNT = DOSSIER_DATA / "mnt.tif"
    CHEMIN_BD_TOPAGE = DOSSIER_DATA / "bd_topage_cours_eau.shp"  # ou .gpkg

    # --- 2. Chemins de sortie ---
    CHEMIN_SORTIE_RGB = DOSSIER_DATA / "vallee_versants_rgb.tif"
    CHEMIN_SORTIE_MASQUE = DOSSIER_DATA / "masque_fond_vallee.tif"

    # --- 3. Paramètres morphologiques ---
    FACTEUR_SEUIL_PENTE = 5.0  # Seuil = 5x la pente longitudinale du lit principal

    # --- 4. Chargement et alignement sur la grille de référence ---
    grille_rgb, profil_ref = charger_grille_rgb(CHEMIN_CLASSES_RGB)
    mnt = charger_mnt_aligne(CHEMIN_MNT, profil_ref)
    masque_cours_eau = rasteriser_bd_topage(CHEMIN_BD_TOPAGE, profil_ref)

    # --- 5. Séparation fond de vallée / versants ---
    masque_fond_vallee, image_sortie_rgb = separer_zones_vallee(
        grille_rgb=grille_rgb,
        mnt=mnt,
        masque_cours_eau=masque_cours_eau,
        resolution_m=profil_ref["resolution_m"],
        facteur_seuil_pente=FACTEUR_SEUIL_PENTE,
    )

    # --- 6. Export géoréférencé et visualisation ---
    sauvegarder_resultats(
        chemin_sortie_rgb=CHEMIN_SORTIE_RGB,
        chemin_sortie_masque=CHEMIN_SORTIE_MASQUE,
        image_rgb=image_sortie_rgb,
        masque_fond_vallee=masque_fond_vallee,
        profil_ref=profil_ref,
    )
    afficher_vallee(grille_rgb, mnt, masque_fond_vallee, image_sortie_rgb)
