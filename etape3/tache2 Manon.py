# Programme 1 (Batch - 2 bassins / 2 MNT + aperçu couleur + NaN hors bassin)
# -*- coding: utf-8 -*-
"""
Script Spyder : separer_zones_vallee_batch_2bassins.py
Sous-groupe 3 (Manon, Loan) - Workflow satellite

Entrées attendues :
- Un dossier contenant plusieurs GeoTIFF de classification (.tif) pour 2 bassins
- Deux GeoTIFF de MNT (.tif), un pour chaque bassin
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt, binary_closing
import rasterio
from rasterio.warp import reproject, Resampling

RGB_EAU_DEFAUT: tuple[int, int, int] = (0, 110, 255)
# Palette si votre .tif est à 1 bande contenant des codes de classes (ex. 1, 2, 3, 4)
PALETTE_CLASSES_1BANDE: dict[int, tuple[int, int, int]] = {
    1: (0, 110, 255),     # Eau
    2: (160, 160, 160),   # Roche / sol nu
    3: (140, 210, 90),    # Végétation rase
    4: (30, 110, 40),     # Forêt
}


def charger_grille_rgb(chemin_rgb: str | Path) -> tuple[np.ndarray, dict]:
    """
    Charge une image .tif (3 bandes RGB ou 1 bande classée) et retourne
    (array_hwc en uint8, profil_rasterio).
    """
    with rasterio.open(chemin_rgb) as src:
        profil = src.meta.copy()
        res_x, res_y = src.res
        if not np.isclose(abs(res_x), abs(res_y), rtol=1e-2):
            print(f"Attention : pixels non carrés ({res_x} m x {res_y} m), moyenne utilisée.")
        profil["resolution_m"] = float((abs(res_x) + abs(res_y)) / 2.0)

        if src.count >= 3:
            rgb = src.read([1, 2, 3]).astype(np.uint8)
            grille_rgb = np.transpose(rgb, (1, 2, 0))
            return grille_rgb, profil

        # Cas d'un raster à 1 seule bande
        bande1 = src.read(1)
        h, w = bande1.shape
        grille_rgb = np.zeros((h, w, 3), dtype=np.uint8)

        # 1) Si le GeoTIFF contient une colormap intégrée (ex. QGIS / classification)
        try:
            cmap = src.colormap(1)
        except ValueError:
            cmap = None

        if cmap:
            for val, rgba in cmap.items():
                grille_rgb[bande1 == val] = rgba[:3]
            print("Raster 1 bande avec colormap converti en RGB.")
            return grille_rgb, profil

        # 2) Sinon, mapping par codes de classes (1, 2, 3, 4) si reconnus
        valeurs_uniques = set(
            np.unique(bande1[~np.isnan(bande1)])
            if np.issubdtype(bande1.dtype, np.floating)
            else np.unique(bande1)
        )
        if valeurs_uniques.issubset(set(PALETTE_CLASSES_1BANDE.keys()) | {0, 255}):
            for code, rgb_tuple in PALETTE_CLASSES_1BANDE.items():
                grille_rgb[bande1 == code] = rgb_tuple
            print("Raster 1 bande (codes classes) converti en RGB via PALETTE_CLASSES_1BANDE.")
            return grille_rgb, profil

        # 3) Repli général : normalisation de la bande unique en niveaux de gris RGB
        valide = (
            ~np.isnan(bande1)
            if np.issubdtype(bande1.dtype, np.floating)
            else (
                bande1 != src.nodata
                if src.nodata is not None
                else np.ones_like(bande1, dtype=bool)
            )
        )
        gris = np.zeros((h, w), dtype=np.uint8)
        if np.any(valide):
            vmin = float(np.min(bande1[valide]))
            vmax = float(np.max(bande1[valide]))
            if vmax > vmin:
                gris[valide] = np.clip(
                    ((bande1[valide] - vmin) / (vmax - vmin)) * 255, 0, 255
                ).astype(np.uint8)
        grille_rgb[:, :, 0] = gris
        grille_rgb[:, :, 1] = gris
        grille_rgb[:, :, 2] = gris
        print("Raster 1 bande converti en niveaux de gris RGB.")
        return grille_rgb, profil


def charger_mnt_aligne(chemin_mnt: str | Path, profil_ref: dict) -> np.ndarray:
    """
    Charge le MNT (.tif) et l'aligne sur la grille de référence (même taille,
    résolution et projection). Les zones hors MNT / hors bassin valent np.nan.
    """
    h_ref, w_ref = profil_ref["height"], profil_ref["width"]
    mnt_aligne = np.full((h_ref, w_ref), np.nan, dtype=np.float32)

    with rasterio.open(chemin_mnt) as src:
        nodata = src.nodata
        mnt_src = src.read(1).astype(np.float32)
        if nodata is not None:
            if np.isnan(nodata):
                mnt_src[~np.isfinite(mnt_src)] = np.nan
            else:
                mnt_src[np.isclose(mnt_src, float(nodata))] = np.nan

        reproject(
            source=mnt_src,
            destination=mnt_aligne,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=np.nan,
            dst_transform=profil_ref["transform"],
            dst_crs=profil_ref["crs"],
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    mnt_aligne[~np.isfinite(mnt_aligne)] = np.nan
    return mnt_aligne


def extraire_masque_cours_eau_depuis_rgb(
    grille_rgb: np.ndarray,
    mnt: np.ndarray,
    masque_bassin: np.ndarray,
    rgb_eau: tuple[int, int, int] = RGB_EAU_DEFAUT,
) -> np.ndarray:
    r, g, b = rgb_eau
    masque_eau = (
        masque_bassin
        & (grille_rgb[:, :, 0] == r)
        & (grille_rgb[:, :, 1] == g)
        & (grille_rgb[:, :, 2] == b)
    )

    if np.sum(masque_eau) >= 2:
        masque_eau = binary_closing(masque_eau, structure=np.ones((3, 3))) & masque_bassin
        return masque_eau.astype(bool)

    print("Aucun pixel 'Eau' trouvé avec ce code RGB dans le bassin : repli sur les points bas du MNT.")
    mnt_valide = masque_bassin & np.isfinite(mnt)
    if np.sum(mnt_valide) >= 2:
        seuil_bas = np.nanpercentile(mnt[mnt_valide], 5.0)
        return mnt_valide & (mnt <= seuil_bas)

    # Secours ultime si le MNT est vide/non superposé : bande centrale verticale dans le bassin
    print("Attention : MNT sans pixels valides superposés ; axe central utilisé par défaut.")
    masque_secours = np.zeros(grille_rgb.shape[:2], dtype=bool)
    milieu = grille_rgb.shape[1] // 2
    masque_secours[:, max(0, milieu - 1) : min(grille_rgb.shape[1], milieu + 2)] = True
    return masque_secours & masque_bassin


def calculer_pente_reference_lit(
    mnt: np.ndarray, masque_cours_eau: np.ndarray, resolution_m: float
) -> float:
    altitudes_lit = mnt[masque_cours_eau]
    altitudes_valides = altitudes_lit[np.isfinite(altitudes_lit)]

    if altitudes_valides.size >= 2:
        denivele_total = float(np.max(altitudes_valides) - np.min(altitudes_valides))
        nb_pixels_lit = int(np.sum(masque_cours_eau & np.isfinite(mnt)))
        longueur_lit_m = max(nb_pixels_lit * resolution_m, resolution_m)
        pente = denivele_total / longueur_lit_m
        return pente if pente > 0 else 0.01

    valides_global = mnt[np.isfinite(mnt)]
    if valides_global.size >= 2:
        denivele_global = float(np.max(valides_global) - np.min(valides_global))
        longueur_approx = max(mnt.shape[0] * resolution_m, resolution_m)
        pente = denivele_global / longueur_approx
        return pente if pente > 0 else 0.01

    print("Attention : aucune altitude valide dans le MNT, pente de référence fixée à 1%.")
    return 0.01


def separer_zones_vallee(
    grille_rgb: np.ndarray,
    mnt: np.ndarray,
    masque_cours_eau: np.ndarray,
    resolution_m: float,
    facteur_seuil_pente: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sépare le fond de vallée et les versants uniquement à l'intérieur du bassin
    (là où `mnt` est fini). Les pixels hors bassin sont exclus.

    Retourne :
    - grille_fond_vallee_rgb : array (H, W, 3) uint8
    - grille_versant_rgb     : array (H, W, 3) uint8
    - masque_fond_vallee     : array (H, W) bool (True = fond de vallée dans le bassin)
    - masque_bassin          : array (H, W) bool (True = dans le bassin, False = hors bassin)
    """
    masque_bassin = np.isfinite(mnt)

    pente_lit_ref = calculer_pente_reference_lit(mnt, masque_cours_eau, resolution_m)
    seuil_pente = min(pente_lit_ref * facteur_seuil_pente, 0.30)  # plafonné à 30 %

    print(f"Pente longitudinale du lit de référence : {pente_lit_ref * 100:.2f} %")
    print(f"Seuil de pente transversale retenu     : {seuil_pente * 100:.2f} %")
    print(f"Pixels dans le bassin : {int(np.sum(masque_bassin))} | hors bassin (NaN) : {int(np.sum(~masque_bassin))}")

    distances_pixels, indices_plus_proche = distance_transform_edt(
        ~masque_cours_eau, return_indices=True
    )
    distance_perpendiculaire_m = distances_pixels * resolution_m
    altitude_lit_proche = mnt[indices_plus_proche[0], indices_plus_proche[1]]

    denivele_transversal = np.maximum(0.0, mnt - altitude_lit_proche)

    with np.errstate(divide="ignore", invalid="ignore"):
        pente_transversale = np.where(
            distance_perpendiculaire_m > 0,
            denivele_transversal / distance_perpendiculaire_m,
            0.0,
        )

    mnt_valide = masque_bassin & np.isfinite(altitude_lit_proche)
    masque_fond_vallee = mnt_valide & (pente_transversale <= seuil_pente)
    masque_versant = mnt_valide & (~masque_fond_vallee)

    grille_fond_vallee_rgb = np.zeros_like(grille_rgb, dtype=np.uint8)
    grille_versant_rgb = np.zeros_like(grille_rgb, dtype=np.uint8)

    grille_fond_vallee_rgb[masque_fond_vallee] = grille_rgb[masque_fond_vallee]
    grille_versant_rgb[masque_versant] = grille_rgb[masque_versant]

    return grille_fond_vallee_rgb, grille_versant_rgb, masque_fond_vallee, masque_bassin


def sauvegarder_resultats(
    chemin_sortie_fond_rgb: str | Path,
    chemin_sortie_versant_rgb: str | Path,
    chemin_sortie_masque: str | Path,
    grille_fond_vallee_rgb: np.ndarray,
    grille_versant_rgb: np.ndarray,
    masque_fond_vallee: np.ndarray,
    masque_bassin: np.ndarray,
    profil_ref: dict,
    rgb_en_float32_nan: bool = True,
) -> None:
    """
    Exporte les deux grilles RGB séparées (fond de vallée et versants) ainsi que
    le masque binaire en GeoTIFF (.tif), avec NaN (ou nodata) hors du bassin.
    """
    profil_base = profil_ref.copy()
    profil_base.pop("resolution_m", None)

    if rgb_en_float32_nan:
        profil_rgb = profil_base.copy()
        profil_rgb.update(
            driver="GTiff",
            dtype=rasterio.float32,
            count=3,
            nodata=np.nan,
            compress="lzw",
        )
        fond_out = grille_fond_vallee_rgb.astype(np.float32)
        versant_out = grille_versant_rgb.astype(np.float32)
        fond_out[~masque_bassin] = np.nan
        versant_out[~masque_bassin] = np.nan

        with rasterio.open(chemin_sortie_fond_rgb, "w", **profil_rgb) as dst:
            dst.write(np.transpose(fond_out, (2, 0, 1)))

        with rasterio.open(chemin_sortie_versant_rgb, "w", **profil_rgb) as dst:
            dst.write(np.transpose(versant_out, (2, 0, 1)))
    else:
        profil_rgb = profil_base.copy()
        profil_rgb.update(
            driver="GTiff",
            dtype=rasterio.uint8,
            count=3,
            compress="lzw",
        )
        with rasterio.open(chemin_sortie_fond_rgb, "w", **profil_rgb) as dst:
            dst.write(np.transpose(grille_fond_vallee_rgb, (2, 0, 1)))

        with rasterio.open(chemin_sortie_versant_rgb, "w", **profil_rgb) as dst:
            dst.write(np.transpose(grille_versant_rgb, (2, 0, 1)))

    # Masque : 1 = fond de vallée, 0 = versant, 255 (nodata) = hors bassin
    masque_out = np.full(masque_fond_vallee.shape, 255, dtype=np.uint8)
    masque_out[masque_bassin] = masque_fond_vallee[masque_bassin].astype(np.uint8)

    profil_masque = profil_base.copy()
    profil_masque.update(
        driver="GTiff",
        dtype=rasterio.uint8,
        count=1,
        nodata=255,
        compress="lzw",
    )

    with rasterio.open(chemin_sortie_masque, "w", **profil_masque) as dst:
        dst.write(masque_out, 1)


def afficher_vallee(
    grille_entree: np.ndarray,
    mnt: np.ndarray,
    masque_cours_eau: np.ndarray,
    masque_fond: np.ndarray,
    masque_bassin: np.ndarray,
    grille_fond_vallee_rgb: np.ndarray,
    grille_versant_rgb: np.ndarray,
    titre_image: str = "",
    chemin_png: Path | None = None,
    afficher_plot: bool = True,
) -> None:
    """
    Affiche en couleur la grille d'entrée, le MNT (NaN hors bassin), le masque des zones
    et les deux grilles RGB séparées, et peut sauvegarder la figure en PNG.
    """
    entree_visu = grille_entree.astype(float) / 255.0
    fond_visu = grille_fond_vallee_rgb.astype(float) / 255.0
    versant_visu = grille_versant_rgb.astype(float) / 255.0

    # Hors bassin -> gris clair neutre dans les aperçus RGB
    hors_bassin = ~masque_bassin
    for arr in (entree_visu, fond_visu, versant_visu):
        arr[hors_bassin] = [0.85, 0.85, 0.85]

    zones_couleur = np.full((*masque_fond.shape, 3), 0.85, dtype=float)
    zones_couleur[masque_fond] = [230 / 255.0, 85 / 255.0, 60 / 255.0]     # Fond de vallée
    zones_couleur[masque_bassin & (~masque_fond)] = [65 / 255.0, 125 / 255.0, 215 / 255.0]  # Versants

    mnt_visu = np.ma.masked_invalid(mnt)

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    if titre_image:
        fig.suptitle(titre_image, fontsize=12)

    axes[0].imshow(entree_visu)
    axes[0].set_title("1. Grille RGB d'entrée\n(Gris = Hors bassin / NaN)")

    im_mnt = axes[1].imshow(mnt_visu, cmap="terrain")
    axes[1].set_title("2. MNT aligné\n(NaN hors bassin)")
    plt.colorbar(im_mnt, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(zones_couleur)
    axes[2].contour(masque_cours_eau & masque_bassin, levels=[0.5], colors="cyan", linewidths=1.0)
    axes[2].set_title("3. Zones séparées\n(Corail = Fond | Bleu = Versant)")

    axes[3].imshow(fond_visu)
    axes[3].set_title("4. Fond de vallée RGB")

    axes[4].imshow(versant_visu)
    axes[4].set_title("5. Versants RGB")

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    if chemin_png is not None:
        fig.savefig(chemin_png, dpi=180, bbox_inches="tight")

    if afficher_plot:
        plt.show()
    else:
        plt.close(fig)


def traiter_fichier_tif(
    chemin_classes_rgb: Path,
    chemin_mnt: Path,
    dossier_sortie: Path,
    rgb_eau: tuple[int, int, int] = RGB_EAU_DEFAUT,
    facteur_seuil_pente: float = 1.0,
    afficher_plot: bool = True,
    sauvegarder_png: bool = True,
    rgb_en_float32_nan: bool = True,
) -> None:
    """
    Exécute le traitement complet sur un fichier .tif de classification avec son MNT.
    """
    print(f"\n--- Traitement de : {chemin_classes_rgb.name} (MNT : {chemin_mnt.name}) ---")
    grille_rgb, profil_ref = charger_grille_rgb(chemin_classes_rgb)
    mnt = charger_mnt_aligne(chemin_mnt, profil_ref)
    masque_bassin = np.isfinite(mnt)

    masque_cours_eau = extraire_masque_cours_eau_depuis_rgb(
        grille_rgb=grille_rgb,
        mnt=mnt,
        masque_bassin=masque_bassin,
        rgb_eau=rgb_eau,
    )

    grille_fond_vallee_rgb, grille_versant_rgb, masque_fond_vallee, masque_bassin = separer_zones_vallee(
        grille_rgb=grille_rgb,
        mnt=mnt,
        masque_cours_eau=masque_cours_eau,
        resolution_m=profil_ref["resolution_m"],
        facteur_seuil_pente=facteur_seuil_pente,
    )

    stem = chemin_classes_rgb.stem
    chemin_sortie_fond = dossier_sortie / f"{stem}_fond_vallee_rgb.tif"
    chemin_sortie_versant = dossier_sortie / f"{stem}_versants_rgb.tif"
    chemin_sortie_masque = dossier_sortie / f"{stem}_masque_fond_vallee.tif"
    chemin_sortie_png = dossier_sortie / f"{stem}_apercu_couleur.png" if sauvegarder_png else None

    sauvegarder_resultats(
        chemin_sortie_fond_rgb=chemin_sortie_fond,
        chemin_sortie_versant_rgb=chemin_sortie_versant,
        chemin_sortie_masque=chemin_sortie_masque,
        grille_fond_vallee_rgb=grille_fond_vallee_rgb,
        grille_versant_rgb=grille_versant_rgb,
        masque_fond_vallee=masque_fond_vallee,
        masque_bassin=masque_bassin,
        profil_ref=profil_ref,
        rgb_en_float32_nan=rgb_en_float32_nan,
    )
    print(
        f"Sauvegardé : {chemin_sortie_fond.name}, "
        f"{chemin_sortie_versant.name}, {chemin_sortie_masque.name}"
    )

    if afficher_plot or sauvegarder_png:
        afficher_vallee(
            grille_entree=grille_rgb,
            mnt=mnt,
            masque_cours_eau=masque_cours_eau,
            masque_fond=masque_fond_vallee,
            masque_bassin=masque_bassin,
            grille_fond_vallee_rgb=grille_fond_vallee_rgb,
            grille_versant_rgb=grille_versant_rgb,
            titre_image=chemin_classes_rgb.name,
            chemin_png=chemin_sortie_png,
            afficher_plot=afficher_plot,
        )
        if sauvegarder_png and chemin_sortie_png is not None:
            print(f"Aperçu PNG sauvegardé : {chemin_sortie_png.name}")


# ==============================================================================
# EXECUTION DANS SPYDER : TOUS LES FICHIERS .TIF DU DOSSIER (2 BASSINS / 2 MNT)
# ==============================================================================
if __name__ == "__main__":
    DOSSIER_ENTREE = Path(
        r"H:\TD_info\donnees\donnees_calculees\sorties_SG2\cartes des classes\TIF"
    )
    DOSSIER_SORTIE = DOSSIER_ENTREE / "resultats_zones"
    DOSSIER_MNT = Path(r"H:\TD_info\donnees\altitudes_bassins_L93\MNT valeurs")

    # 1) Renseigner ici les vrais noms de vos 2 fichiers MNT (.tif)
    CHEMIN_MNT_BASSIN_1 = DOSSIER_MNT / "DEM_Ossau_Oloron_L93.tif"
    CHEMIN_MNT_BASSIN_2 = DOSSIER_MNT / "DEM_Saison_Mauleon_L93.tif"

    # 2) Mots-clés (en minuscules) présents dans les noms de fichiers de chaque bassin
    MOT_CLE_BASSIN_1 = "ossau"
    MOT_CLE_BASSIN_2 = "saison"

    # Adapter ce tuple (R, G, B) au bleu de l'eau dans vos .tif
    RGB_EAU = (0, 110, 255)
    FACTEUR_SEUIL_PENTE = 1.0  # ou 0.5 / 1.5 selon le rendu souhaité
    AFFICHER_PLOT = True        # True = affiche dans l'onglet Graphiques de Spyder
    SAUVEGARDER_PNG = True      # True = enregistre un *_apercu_couleur.png par carte
    RGB_EN_FLOAT32_NAN = True   # True = NaN hors bassin dans les .tif RGB (float32), False = uint8 (0)

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)

    mnt_par_mot_cle = {
        MOT_CLE_BASSIN_1.lower(): CHEMIN_MNT_BASSIN_1,
        MOT_CLE_BASSIN_2.lower(): CHEMIN_MNT_BASSIN_2,
    }

    suffixes_exclus = (
        "_fond_vallee_rgb",
        "_versants_rgb",
        "_masque_fond_vallee",
        "vallee_versants_rgb",
        "masque_fond_vallee",
        "fond_vallee_rgb",
        "versants_rgb",
    )

    fichiers_tif = [
        f
        for f in sorted(DOSSIER_ENTREE.glob("*.tif"))
        if f.resolve() not in {CHEMIN_MNT_BASSIN_1.resolve(), CHEMIN_MNT_BASSIN_2.resolve()}
        and not any(f.stem.endswith(suf) or f.stem == suf for suf in suffixes_exclus)
    ]

    if not fichiers_tif:
        print(f"Aucun fichier .tif à traiter trouvé dans : {DOSSIER_ENTREE}")
    else:
        print(f"{len(fichiers_tif)} fichier(s) .tif détecté(s) à traiter.")
        for fichier_tif in fichiers_tif:
            nom_minuscule = fichier_tif.stem.lower()
            mnt_choisi = None

            for mot_cle, chemin_mnt in mnt_par_mot_cle.items():
                if mot_cle and mot_cle in nom_minuscule:
                    mnt_choisi = chemin_mnt
                    break

            if mnt_choisi is None:
                print(
                    f"Ignoré ({fichier_tif.name}) : aucun mot-clé de bassin "
                    f"({MOT_CLE_BASSIN_1!r}, {MOT_CLE_BASSIN_2!r}) trouvé dans le nom."
                )
                continue

            traiter_fichier_tif(
                chemin_classes_rgb=fichier_tif,
                chemin_mnt=mnt_choisi,
                dossier_sortie=DOSSIER_SORTIE,
                rgb_eau=RGB_EAU,
                facteur_seuil_pente=FACTEUR_SEUIL_PENTE,
                afficher_plot=AFFICHER_PLOT,
                sauvegarder_png=SAUVEGARDER_PNG,
                rgb_en_float32_nan=RGB_EN_FLOAT32_NAN,
            )
        print("\nTraitement par lot terminé.")
#programme 2
# -*- coding: utf-8 -*-
"""
Script Spyder : calculer_statistiques_multigrid.py
Sous-groupe 3 (Manon, Loan) - Workflow satellite (Étape 12)

Produit exactement 4 graphiques séparés :
1. Bassin 1 (Ossau) : comparaison 1984 vs 2024
2. Bassin 2 (Haute-Soule) : comparaison 1984 vs 2024
3. Bassin 1 (Ossau) : comparaison Fond de vallée vs Versant à chaque date (1984 et 2024)
4. Bassin 2 (Haute-Soule) : comparaison Fond de vallée vs Versant à chaque date (1984 et 2024)
"""

from pathlib import Path
import numpy as np
import pandas as pd



CLASSES_RGB_DEFAUT: dict[str, tuple[int, int, int]] = {
    "Eau": (0, 110, 255),
    "Roche / sol nu": (160, 160, 160),
    "Végétation rase": (140, 210, 90),
    "Forêt": (30, 110, 40),
}

COULEURS_GRAPHIQUE_DEFAUT: dict[str, str] = {
    "Eau": "#006EFF",
    "Roche / sol nu": "#A0A0A0",
    "Végétation rase": "#8CD25A",
    "Forêt": "#1E6E28",
}

BASSIN_1 = "Ossau"
BASSIN_2 = "Haute-Soule"
BASSINS = [BASSIN_1, BASSIN_2]
DATES = ["1984", "2024"]


def charger_grille_rgb_depuis_tif(chemin_tif: str | Path) -> np.ndarray:
    """
    Charge un GeoTIFF (3 bandes RGB ou 1 bande) en tableau (H, W, 3) uint8.
    """
    with rasterio.open(chemin_tif) as src:
        if src.count >= 3:
            rgb = src.read([1, 2, 3]).astype(np.uint8)
            return np.transpose(rgb, (1, 2, 0))

        bande1 = src.read(1)
        h, w = bande1.shape
        out = np.zeros((h, w, 3), dtype=np.uint8)
        try:
            cmap = src.colormap(1)
        except ValueError:
            cmap = None
        if cmap:
            for val, rgba in cmap.items():
                out[bande1 == val] = rgba[:3]
            return out

        palette_vals = list(CLASSES_RGB_DEFAUT.values())
        for idx, rgb_tuple in enumerate(palette_vals, start=1):
            out[bande1 == idx] = rgb_tuple
        return out


def calculer_statistiques_multigrid(
    grilles_rgb: dict[str, np.ndarray],
    palette_rgb: dict[str, tuple[int, int, int]] = CLASSES_RGB_DEFAUT,
    masques_valides: dict[str, np.ndarray] | None = None,
    couleurs_classes: dict[str, str] = COULEURS_GRAPHIQUE_DEFAUT,
    titre_graphique: str = "Répartition des classes d'occupation du sol (%)",
    chemin_sauvegarde_fig: str | Path | None = None,
    afficher: bool = True,
) -> tuple[pd.DataFrame, plt.Figure]:
    """
    Calcule les pourcentages de chaque classe RGB sur un dictionnaire de grilles
    (en excluant les pixels sans données) et renvoie (df_pourcentages, fig).
    """
    if not grilles_rgb:
        raise ValueError("Le dictionnaire 'grilles_rgb' est vide.")

    noms_classes = list(palette_rgb.keys())
    lignes_stats: list[dict[str, float]] = []

    for nom_grille, grille in grilles_rgb.items():
        if grille.ndim != 3 or grille.shape[2] != 3:
            raise ValueError(
                f"La grille '{nom_grille}' doit avoir la forme (H, W, 3), reçu {grille.shape}."
            )

        if masques_valides is not None and nom_grille in masques_valides:
            valide = masques_valides[nom_grille].astype(bool)
        else:
            noir_est_classe = (0, 0, 0) in palette_rgb.values()
            valide = (
                np.ones(grille.shape[:2], dtype=bool)
                if noir_est_classe
                else np.any(grille != 0, axis=2)
            )

        nb_pixels_valides = int(np.sum(valide))
        if nb_pixels_valides == 0:
            raise ValueError(f"Aucun pixel valide trouvé dans la grille '{nom_grille}'.")

        ligne: dict[str, float] = {}
        for nom_classe in noms_classes:
            r, g, b = palette_rgb[nom_classe]
            correspondance = (
                (grille[:, :, 0] == r)
                & (grille[:, :, 1] == g)
                & (grille[:, :, 2] == b)
                & valide
            )
            ligne[nom_classe] = (int(np.sum(correspondance)) / nb_pixels_valides) * 100.0

        lignes_stats.append(ligne)

    df_pourcentages = pd.DataFrame(lignes_stats, index=list(grilles_rgb.keys()))

    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(df_pourcentages)), 5.2))
    x_positions = np.arange(len(df_pourcentages.index))
    bas_cumul = np.zeros(len(df_pourcentages.index), dtype=float)

    for nom_classe in noms_classes:
        valeurs = df_pourcentages[nom_classe].to_numpy(dtype=float)
        couleur = couleurs_classes.get(nom_classe, None)
        barres = ax.bar(
            x_positions,
            valeurs,
            bottom=bas_cumul,
            width=0.52,
            label=nom_classe,
            color=couleur,
            edgecolor="white",
            linewidth=0.7,
        )

        for idx, (rect, val) in enumerate(zip(barres, valeurs)):
            if val >= 5.0:
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    bas_cumul[idx] + val / 2.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if nom_classe in ("Eau", "Forêt") else "#1A1A1A",
                    fontsize=8.5,
                    fontweight="bold",
                )

        bas_cumul += valeurs

    ax.set_xticks(x_positions)
    ax.set_xticklabels(df_pourcentages.index, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("Part des pixels valides (%)", fontsize=10.5)
    ax.set_ylim(0, max(100.0, float(np.max(bas_cumul)) * 1.03))
    ax.set_title(titre_graphique, fontsize=11.5, fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        title="Classes RGB",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
    )

    plt.tight_layout()

    if chemin_sauvegarde_fig is not None:
        fig.savefig(chemin_sauvegarde_fig, dpi=300, bbox_inches="tight")

    if afficher:
        plt.show()

    return df_pourcentages, fig


def generer_les_4_graphiques(
    grilles_globales: dict[tuple[str, str], np.ndarray],
    grilles_fond_vallee: dict[tuple[str, str], np.ndarray],
    grilles_versants: dict[tuple[str, str], np.ndarray],
    palette_rgb: dict[str, tuple[int, int, int]] = CLASSES_RGB_DEFAUT,
    dossier_sortie: str | Path | None = None,
    afficher: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, plt.Figure]]:
    """
    Génère exactement les 4 graphiques demandés :
    1) 'bassin1_1984_2024'          : Ossau 1984 vs 2024
    2) 'bassin2_1984_2024'          : Haute-Soule 1984 vs 2024
    3) 'bassin1_fond_versant_dates' : Ossau Fond vs Versant (1984 et 2024)
    4) 'bassin2_fond_versant_dates' : Haute-Soule Fond vs Versant (1984 et 2024)
    """
    out_dir = Path(dossier_sortie) if dossier_sortie is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    tableaux: dict[str, pd.DataFrame] = {}
    figures: dict[str, plt.Figure] = {}

    # --- Graphe 1 : Bassin 1 (Ossau) comparant 1984 et 2024 ---
    df_1, fig_1 = calculer_statistiques_multigrid(
        grilles_rgb={
            f"{BASSIN_1} 1984": grilles_globales[(BASSIN_1, "1984")],
            f"{BASSIN_1} 2024": grilles_globales[(BASSIN_1, "2024")],
        },
        palette_rgb=palette_rgb,
        titre_graphique=f"{BASSIN_1} — Comparaison 1984 vs 2024 (%)",
        chemin_sauvegarde_fig=(out_dir / "1_ossau_1984_vs_2024.png") if out_dir else None,
        afficher=afficher,
    )
    tableaux["bassin1_1984_2024"] = df_1
    figures["bassin1_1984_2024"] = fig_1

    # --- Graphe 2 : Bassin 2 (Haute-Soule) comparant 1984 et 2024 ---
    df_2, fig_2 = calculer_statistiques_multigrid(
        grilles_rgb={
            f"{BASSIN_2} 1984": grilles_globales[(BASSIN_2, "1984")],
            f"{BASSIN_2} 2024": grilles_globales[(BASSIN_2, "2024")],
        },
        palette_rgb=palette_rgb,
        titre_graphique=f"{BASSIN_2} — Comparaison 1984 vs 2024 (%)",
        chemin_sauvegarde_fig=(out_dir / "2_haute_soule_1984_vs_2024.png") if out_dir else None,
        afficher=afficher,
    )
    tableaux["bassin2_1984_2024"] = df_2
    figures["bassin2_1984_2024"] = fig_2

    # --- Graphes 3 & 4 : Fond de vallée vs Versant à chaque date pour chaque bassin ---
    configs_zones = [
        (
            BASSIN_1,
            "bassin1_fond_versant_dates",
            "3_ossau_fond_vs_versant_1984_2024.png",
        ),
        (
            BASSIN_2,
            "bassin2_fond_versant_dates",
            "4_haute_soule_fond_vs_versant_1984_2024.png",
        ),
    ]

    for bassin, cle_dict, nom_png in configs_zones:
        sous_grilles_zones: dict[str, np.ndarray] = {}
        for d in DATES:
            sous_grilles_zones[f"{d} - Fond de vallée"] = grilles_fond_vallee[(bassin, d)]
            sous_grilles_zones[f"{d} - Versant"] = grilles_versants[(bassin, d)]

        df_z, fig_z = calculer_statistiques_multigrid(
            grilles_rgb=sous_grilles_zones,
            palette_rgb=palette_rgb,
            titre_graphique=f"{bassin} — Fond de vallée vs Versant (1984 et 2024) (%)",
            chemin_sauvegarde_fig=(out_dir / nom_png) if out_dir else None,
            afficher=afficher,
        )
        tableaux[cle_dict] = df_z
        figures[cle_dict] = fig_z

    if out_dir is not None:
        for cle, df_c in tableaux.items():
            df_c.to_csv(out_dir / f"{cle}.csv", sep=";", decimal=",")

    return tableaux, figures


# ==============================================================================
# EXECUTION DANS SPYDER
# ==============================================================================
if __name__ == "__main__":
    UTILISER_DONNEES_TEST = True
    DOSSIER_DATA = Path(r"chemin/vers/vos/donnees")

    if not UTILISER_DONNEES_TEST:
        globales = {
            (b, d): charger_grille_rgb_depuis_tif(
                DOSSIER_DATA / f"classes_{b.lower().replace('-', '_')}_{d}.tif"
            )
            for b in BASSINS
            for d in DATES
        }
        fonds = {
            (b, d): charger_grille_rgb_depuis_tif(
                DOSSIER_DATA / f"fond_vallee_{b.lower().replace('-', '_')}_{d}.tif"
            )
            for b in BASSINS
            for d in DATES
        }
        versants = {
            (b, d): charger_grille_rgb_depuis_tif(
                DOSSIER_DATA / f"versants_{b.lower().replace('-', '_')}_{d}.tif"
            )
            for b in BASSINS
            for d in DATES
        }
        dossier_export = DOSSIER_DATA / "graphiques_4"
    else:
        rng = np.random.default_rng(123)
        H, W = 100, 100
        palette_liste = list(CLASSES_RGB_DEFAUT.values())

        def generer_grille(probas: list[float]) -> np.ndarray:
            idx = rng.choice(len(palette_liste), size=(H, W), p=probas)
            arr = np.zeros((H, W, 3), dtype=np.uint8)
            for k, rgb in enumerate(palette_liste):
                arr[idx == k] = rgb
            return arr

        masque_fond_sim = np.zeros((H, W), dtype=bool)
        masque_fond_sim[:, 35:65] = True

        globales, fonds, versants = {}, {}, {}
        for b in BASSINS:
            for d in DATES:
                p_global = [0.10, 0.25, 0.30, 0.35] if d == "1984" else [0.08, 0.18, 0.34, 0.40]
                g_glob = generer_grille(p_global)
                g_fond = g_glob.copy()
                g_fond[~masque_fond_sim] = [0, 0, 0]
                g_vers = g_glob.copy()
                g_vers[masque_fond_sim] = [0, 0, 0]

                globales[(b, d)] = g_glob
                fonds[(b, d)] = g_fond
                versants[(b, d)] = g_vers

        dossier_export = None

    dfs_4, figs_4 = generer_les_4_graphiques(
        grilles_globales=globales,
        grilles_fond_vallee=fonds,
        grilles_versants=versants,
        palette_rgb=CLASSES_RGB_DEFAUT,
        dossier_sortie=dossier_export,
        afficher=True,
    )

    for nom, df_res in dfs_4.items():
        print(f"\n--- {nom} ---")
        print(df_res.round(2))


# programme 3 de cartes de changement 
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from rasterio.features import geometry_mask

# =====================================================================
# 1. CHEMINS DES FICHIERS D'ENTRÉE (À MODIFIER SELON VOTRE DOSSIER)
# =====================================================================
shp_path = r"H:\TD_info\donnees\bassin_versant\bassins_versants.shp"
tif_ancien_path = r"H:\TD_info\donnees\donnees_fausses\sorties_SG2\1985_haute_soule_classes.tif"
tif_nouveau_path = r"H:\TD_info\donnees\donnees_fausses\sorties_SG2\2023_haute_soule_classes.tif"

# =====================================================================
# 2. CORRESPONDANCE DES CLASSES EN ENTRÉE (DONNÉES 1 BANDE / 1D PAR PIXEL)
# Remplacez les valeurs ci-dessous par les codes présents dans vos .tif
# =====================================================================
CODES_CLASSES = {
    "eau": 1,
    "roche_sol_nu": 2,
    "vegetation_rase": 3,
    "foret": 4,
    "autres": 5,
}

CLASSES_CHANGEMENT = ["foret", "vegetation_rase", "roche_sol_nu"]

# =====================================================================
# 3. COULEURS RGB DE LA CARTE DE CHANGEMENT GÉNÉRÉE
# =====================================================================
COULEUR_STABLE = np.array([0, 0, 255], dtype=np.uint8)      # Bleu
COULEUR_PERTE = np.array([255, 0, 0], dtype=np.uint8)       # Rouge
COULEUR_GAIN = np.array([0, 255, 0], dtype=np.uint8)        # Vert
COULEUR_BLANC = np.array([255, 255, 255], dtype=np.uint8)  # Blanc (NaN dans BV et autres pixels valides)
COULEUR_HORS_BV = np.array([128, 128, 128], dtype=np.uint8) # Gris (hors BV)


def lire_bande_et_masque_nan(path_tif):
    """Lit un raster TIF à 1 bande (2D spatial) et détecte les pixels NaN / NoData."""
    with rasterio.open(path_tif) as src:
        if src.count != 1:
            raise ValueError(
                f"Le fichier {path_tif} contient {src.count} bandes (1 bande attendue)."
            )
        # Lecture de la première bande -> tableau 2D (hauteur, largeur)
        data = src.read(1)
        nodata = src.nodata
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width

        if np.issubdtype(data.dtype, np.floating):
            nan_mask = np.isnan(data)
        else:
            nan_mask = np.zeros((height, width), dtype=bool)

        if nodata is not None:
            if isinstance(nodata, float) and np.isnan(nodata):
                nan_mask |= np.isnan(data)
            else:
                nan_mask |= (data == nodata)

    return data, nan_mask, transform, crs, (height, width)


def identifier_classe_grille_1d(data_2d, nan_mask, codes_dict):
    """Associe chaque pixel (i, j) d'une grille 1-bande à son nom de classe ou 'nan'/'inconnu'."""
    labels = np.full(data_2d.shape, "inconnu", dtype=object)
    for nom_classe, code_val in codes_dict.items():
        match = (~nan_mask) & (data_2d == code_val)
        labels[match] = nom_classe
    labels[nan_mask] = "nan"
    return labels


# =====================================================================
# 4. CHARGEMENT DES DONNÉES ET IDENTIFICATION DES CLASSES
# =====================================================================
data_ancien, nan_ancien, transform, crs, shape_hw = lire_bande_et_masque_nan(
    tif_ancien_path
)
data_nouveau, nan_nouveau, _, crs_nouv, shape_nouv = lire_bande_et_masque_nan(
    tif_nouveau_path
)

if shape_hw != shape_nouv:
    raise ValueError(
        "Les grilles ancienne et nouvelle n'ont pas les mêmes dimensions !"
    )

gdf_bv = gpd.read_file(shp_path)
if crs is not None and gdf_bv.crs != crs:
    gdf_bv = gdf_bv.to_crs(crs)

dans_bv = ~geometry_mask(
    geometries=gdf_bv.geometry,
    out_shape=shape_hw,
    transform=transform,
    invert=False,
)

# Identification explicite de la classe de chaque pixel (i, j)
classe_ancien = identifier_classe_grille_1d(
    data_ancien, nan_ancien, CODES_CLASSES
)
classe_nouveau = identifier_classe_grille_1d(
    data_nouveau, nan_nouveau, CODES_CLASSES
)

# Classes valides explicites (incluant 'eau' et 'autres')
classes_valides = set(CODES_CLASSES.keys())
est_valide_ancien = np.isin(classe_ancien, list(classes_valides))
est_valide_nouveau = np.isin(classe_nouveau, list(classes_valides))
valide_both = est_valide_ancien & est_valide_nouveau

# =====================================================================
# 5. GÉNÉRATION ET AFFICHAGE DES CARTES DE CHANGEMENT (ONGLET PLOTS)
# =====================================================================
cartes_changement = {}
transitions_detaillees = {}

for classe_cible in CLASSES_CHANGEMENT:
    # Initialisation en blanc pour les pixels du BV non concernés par bleu/rouge/vert ou NaN
    grille_change = np.broadcast_to(
        COULEUR_BLANC, (shape_hw[0], shape_hw[1], 3)
    ).copy()

    # 1) Hors du bassin versant -> Gris
    grille_change[~dans_bv] = COULEUR_HORS_BV

    # 2) Dans le BV mais NaN (ou non-classe) sur l'ancienne et/ou la nouvelle -> Blanc
    nan_dans_bv = dans_bv & (~valide_both)
    grille_change[nan_dans_bv] = COULEUR_BLANC

    # 3) Dans le BV et valide (incluant 'eau' et 'autres') sur les deux grilles
    dans_bv_valide = dans_bv & valide_both
    anc_cible = dans_bv_valide & (classe_ancien == classe_cible)
    nouv_cible = dans_bv_valide & (classe_nouveau == classe_cible)

    # Stable : classe_cible sur l'ancienne ET la nouvelle
    mask_stable = anc_cible & nouv_cible

    # Perte : classe_cible sur l'ancienne, et une autre classe valide sur la nouvelle
    mask_perte = anc_cible & (~nouv_cible)

    # Gain : une autre classe valide sur l'ancienne, et classe_cible sur la nouvelle
    mask_gain = (~anc_cible) & nouv_cible

    grille_change[mask_stable] = COULEUR_STABLE
    grille_change[mask_perte] = COULEUR_PERTE
    grille_change[mask_gain] = COULEUR_GAIN

    cartes_changement[classe_cible] = grille_change

    # Suivi détaillé des transitions impliquant 'eau' et 'autres' dans le BV
    transitions_detaillees[classe_cible] = {
        "perte_vers_eau": int(
            np.sum(mask_perte & (classe_nouveau == "eau"))
        ),
        "perte_vers_autres": int(
            np.sum(mask_perte & (classe_nouveau == "autres"))
        ),
        "gain_depuis_eau": int(
            np.sum(mask_gain & (classe_ancien == "eau"))
        ),
        "gain_depuis_autres": int(
            np.sum(mask_gain & (classe_ancien == "autres"))
        ),
    }

    # Affichage dans l'onglet Plots de Spyder avec légende
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(grille_change)
    ax.set_title(f"Carte de changement - {classe_cible}")
    ax.set_xlabel("Colonne (j)")
    ax.set_ylabel("Ligne (i)")

    legende = [
        mpatches.Patch(color=COULEUR_STABLE / 255.0, label="Stable (Bleu)"),
        mpatches.Patch(color=COULEUR_PERTE / 255.0, label="Perte (Rouge)"),
        mpatches.Patch(color=COULEUR_GAIN / 255.0, label="Gain (Vert)"),
        mpatches.Patch(
            color=COULEUR_BLANC / 255.0, label="NaN / Autres dans BV (Blanc)"
        ),
        mpatches.Patch(color=COULEUR_HORS_BV / 255.0, label="Hors BV (Gris)"),
    ]
    ax.legend(handles=legende, loc="upper right", fontsize=8, framealpha=0.9)
    plt.tight_layout()
    plt.show()

    print(f"--- {classe_cible} ---")
    print(transitions_detaillees[classe_cible])
##
#Programme 4 Matrice de confusion
##

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from sklearn.metrics import classification_report, confusion_matrix

# 1. Chemins des fichiers d'entrée
TIF_PATH = (r"H:\TD_info\donnees\test\2023_ossau_classes_rgb.tif")
SHP_PATH = (r"H:\TD_info\donnees\CLC\CLC_L93_triés\00\CLC00_par_bassin\CLC00_Ossau_Oloron.shp")
CLC_CODE_FIELD = "CODE_00"  # À adapter au nom du champ dans votre .shp (ex: "CODE_CLC", "code_18")

# 2. Ordre des classes (indices 0 à 4)
CLASSES = [
    "Eau",
    "Roche / sol nu",
    "Végétation rase",
    "Forêt",
    "Autres",
]

# RGB -> index de classe (0..4)
RGB_TO_CLASS = {
    (0, 0, 255): 0,      # Eau
    (255, 255, 0): 1,    # Roche / sol nu
    (144, 238, 144): 2,  # Végétation rase
    (0, 100, 0): 3,      # Forêt
    (255, 0, 0): 4,      # Autres
}

# Codes CLC (niveaux 3 et 4 DOM) -> index de classe (0..4)
CLC_TO_CLASS = {
    # Eau -> 0
    "511": 0, "5111": 0, "5112": 0,
    "512": 0, "521": 0, "522": 0, "523": 0,

    # Roche / sol nu -> 1
    "331": 1, "332": 1, "335": 1,

    # Végétation rase -> 2
    "141": 2, "142": 2,
    "211": 2, "2111": 2, "2112": 2,
    "212": 2, "213": 2, "221": 2,
    "222": 2, "2221": 2, "2222": 2, "2223": 2, "2224": 2,
    "223": 2, "231": 2, "241": 2, "242": 2, "243": 2, "244": 2,
    "321": 2, "322": 2, "323": 2, "324": 2, "333": 2,
    "411": 2, "412": 2, "421": 2, "422": 2, "423": 2,

    # Forêt -> 3
    "311": 3, "3111": 3, "3112": 3,
    "312": 3, "313": 3,

    # Autres -> 4
    "111": 4, "112": 4, "121": 4, "122": 4, "123": 4, "124": 4,
    "131": 4, "132": 4, "133": 4, "334": 4,
}


def normalize_clc_code(val) -> str:
    """Normalise un code CLC (ex: 311, 311.0, '0311' ou '311') en chaîne sans décimale."""
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def main():
    with rasterio.open(TIF_PATH) as src:
        if src.count < 3:
            raise ValueError("Le fichier .tif doit contenir au moins 3 bandes RGB.")

        # Lecture des 3 premières bandes RGB -> forme (H, W, 3)
        rgb = np.dstack([src.read(1), src.read(2), src.read(3)])
        tif_crs = src.crs
        transform = src.transform
        out_shape = (src.height, src.width)

    # Conversion de la grille RGB en tableau d'indices (0..4), -1 si couleur non prévue
    tif_idx = np.full(out_shape, -1, dtype=np.int16)
    for rgb_tuple, class_id in RGB_TO_CLASS.items():
        mask = np.all(rgb == np.array(rgb_tuple, dtype=rgb.dtype), axis=-1)
        tif_idx[mask] = class_id

    # Chargement et reprojection du shapefile sur le CRS du .tif
    gdf = gpd.read_file(SHP_PATH)
    if gdf.crs != tif_crs:
        gdf = gdf.to_crs(tif_crs)

    gdf["_code_norm"] = gdf[CLC_CODE_FIELD].apply(normalize_clc_code)
    gdf["_class_id"] = gdf["_code_norm"].map(CLC_TO_CLASS)

    # Conservation des géométries valides avec un code CLC reconnu
    gdf_valid = gdf.dropna(subset=["_class_id", "geometry"]).copy()
    gdf_valid["_class_id"] = gdf_valid["_class_id"].astype(np.int16)

    # Rasterisation du .shp sur la grille exacte du .tif (-1 = hors polygone / non couvert)
    shapes = (
        (geom, int(cid))
        for geom, cid in zip(gdf_valid.geometry, gdf_valid["_class_id"])
        if geom is not None and not geom.is_empty
    )
    clc_idx = rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=-1,
        dtype=np.int16,
        all_touched=False,  # Mettre True si vous voulez inclure les pixels effleurés par un bord
    )

    # Comparaison pixel par pixel uniquement sur les pixels valides dans les deux couches
    valid_mask = (tif_idx >= 0) & (clc_idx >= 0)
    y_pred = tif_idx[valid_mask]
    y_true = clc_idx[valid_mask]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    # Note : sklearn.metrics.confusion_matrix(y_true, y_pred) place y_true en lignes
    # et y_pred en colonnes. On transpose (cm.T) pour avoir TIF en lignes et CLC en colonnes.
    cm_tif_rows = pd.DataFrame(
        cm.T,
        index=[f"TIF: {c}" for c in CLASSES],
        columns=[f"CLC: {c}" for c in CLASSES],
    )

    print(f"Pixels comparés : {valid_mask.sum()} / {tif_idx.size}")
    print("\nMatrice de confusion (Lignes = Carte .tif, Colonnes = CLC .shp) :")
    print(cm_tif_rows)

    print("\nMétriques détaillées (référence = CLC .shp, prédiction = Carte .tif) :")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
    
# Programme 5 du graphique de l'evolution de NDVI avec les évenement 

import glob
import os
import re
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

# =====================================================================
# 1. PARAMÈTRES À ADAPTER
# =====================================================================
dossier_tif = r"chemin/vers/dossier_ndvi"
shp_paths = [
    r"chemin/vers/evenements_1.shp",
    r"chemin/vers/evenements_2.shp",
]

ANNEE_DEBUT = 1984
ANNEE_FIN = 2024
COLONNE_ANNEE_SHP = "annee"
TAILLE_FENETRE = 5
MAX_COURBES_AFFICHEES = 20


def extraire_annee(nom_fichier):
  """Extrait une année entre 1984 et 2024 depuis le nom d'un fichier .tif."""
  matches = re.findall(r"(19\d{2}|20\d{2})", nom_fichier)
  for m in matches:
    yr = int(m)
    if ANNEE_DEBUT <= yr <= ANNEE_FIN:
      return yr
  return None


def lire_ndvi_et_moyenne_voisinage(path_tif, taille_fenetre=5):
  """Lit un raster NDVI et calcule la moyenne locale en ignorant les NaN/NoData."""
  with rasterio.open(path_tif) as src:
    arr = src.read(1).astype(np.float64)
    nodata = src.nodata
    transform = src.transform
    crs = src.crs

    mask_invalid = ~np.isfinite(arr)
    if nodata is not None and np.isfinite(nodata):
      mask_invalid |= np.isclose(arr, nodata)

    arr_clean = np.where(mask_invalid, np.nan, arr)

    valides = (~np.isnan(arr_clean)).astype(np.float64)
    somme_valides = uniform_filter(
        np.where(np.isnan(arr_clean), 0.0, arr_clean),
        size=taille_fenetre,
        mode="nearest",
    )
    compte_valides = uniform_filter(
        valides, size=taille_fenetre, mode="nearest"
    )

    with np.errstate(divide="ignore", invalid="ignore"):
      moy_locale = np.where(
          compte_valides > 0, somme_valides / compte_valides, np.nan
      )

  return moy_locale, transform, crs


# =====================================================================
# 2. CHARGEMENT DES GRILLES NDVI (1984 -> 2024)
# =====================================================================
fichiers_tif = sorted(glob.glob(os.path.join(dossier_tif, "*.tif")))
ndvi_par_annee = {}
transform_ref = None
crs_ref = None
shape_ref = None

for f in fichiers_tif:
  yr = extraire_annee(os.path.basename(f))
  if yr is not None:
    moy_loc, tr, crs = lire_ndvi_et_moyenne_voisinage(
        f, taille_fenetre=TAILLE_FENETRE
    )
    if shape_ref is None:
      shape_ref = moy_loc.shape
      transform_ref = tr
      crs_ref = crs
    elif moy_loc.shape != shape_ref:
      raise ValueError(f"Dimension incompatible pour {f} : {moy_loc.shape}")
    ndvi_par_annee[yr] = moy_loc

annees_dispo = [
    y for y in range(ANNEE_DEBUT, ANNEE_FIN + 1) if y in ndvi_par_annee
]
if not annees_dispo:
  raise RuntimeError(
      "Aucun fichier .tif correspondant à 1984-2024 n'a été trouvé."
  )

annees_arr = np.array(annees_dispo)
cube_ndvi = np.stack([ndvi_par_annee[y] for y in annees_dispo], axis=0)
annee_to_idx = {y: idx for idx, y in enumerate(annees_dispo)}

# =====================================================================
# 3. CHARGEMENT DES 2 SHAPEFILES (LAMBERT 93) ET ASSOCIATION AUX PIXELS
# =====================================================================
gdfs = []
for p in shp_paths:
  gdf = gpd.read_file(p)
  if gdf.crs is None:
    gdf = gdf.set_crs(epsg=2154)
  elif crs_ref is not None and gdf.crs != crs_ref:
    gdf = gdf.to_crs(crs_ref)
  gdfs.append(gdf)

gdf_events = gpd.GeoDataFrame(
    pd.concat(gdfs, ignore_index=True) if len(gdfs) > 1 else gdfs[0],
    crs=gdfs[0].crs,
)

evenements_par_pixel = {}

for _, row_shp in gdf_events.iterrows():
  geom = row_shp.geometry
  if geom is None or geom.is_empty:
    continue

  yr_event = int(row_shp[COLONNE_ANNEE_SHP])
  if yr_event not in annee_to_idx:
    continue

  pt = geom if geom.geom_type == "Point" else geom.centroid
  col, row = ~transform_ref * (pt.x, pt.y)
  r_idx, c_idx = int(np.floor(row)), int(np.floor(col))

  if 0 <= r_idx < shape_ref[0] and 0 <= c_idx < shape_ref[1]:
    evenements_par_pixel.setdefault((r_idx, c_idx), []).append(yr_event)

for pix in evenements_par_pixel:
  evenements_par_pixel[pix] = sorted(set(evenements_par_pixel[pix]))

print(
    "Nombre de pixels uniques ayant subi >= 1 événement :"
    f" {len(evenements_par_pixel)}"
)

# =====================================================================
# 4. TRACÉ DES COURBES DANS SPYDER (ONGLET PLOTS)
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 6))

pixels_tries = sorted(evenements_par_pixel.keys())[:MAX_COURBES_AFFICHEES]

for r_idx, c_idx in pixels_tries:
  serie_ndvi = cube_ndvi[:, r_idx, c_idx]
  valide = np.isfinite(serie_ndvi)

  if not np.any(valide):
    continue

  label_pix = f"Pixel ({r_idx}, {c_idx})"

  # Relie directement chaque valeur valide à la prochaine valeur valide
  (ligne,) = ax.plot(
      annees_arr[valide],
      serie_ndvi[valide],
      linewidth=1.6,
      label=label_pix,
  )
  couleur_courbe = ligne.get_color()

  # Points marquant chaque année d'événement sur la courbe
  annees_ev = [
      y for y in evenements_par_pixel[(r_idx, c_idx)] if y in annee_to_idx
  ]
  if annees_ev:
    # Si l'année de l'événement est NaN, on interpole linéairement entre les valeurs valides voisines
    # pour placer le point sur la ligne prolongée
    val_ev = np.interp(annees_ev, annees_arr[valide], serie_ndvi[valide])
    ax.scatter(
        annees_ev,
        val_ev,
        color=couleur_courbe,
        s=55,
        zorder=5,
        edgecolors="black",
        linewidths=0.7,
    )

ax.set_title(
    "Évolution de la moyenne locale du NDVI (1984–2024) et dates d'événements"
)
ax.set_xlabel("Année")
ax.set_ylabel("Moyenne NDVI (voisinage)")
ax.set_xlim(ANNEE_DEBUT, ANNEE_FIN)
ax.grid(True, linestyle="--", alpha=0.4)

if len(pixels_tries) <= 15:
  ax.legend(loc="best", fontsize=8)

plt.tight_layout()
plt.show()
