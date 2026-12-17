import re
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import array_bounds
from rasterio.warp import Resampling, reproject, transform as warp_transform
from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt, gaussian_filter


def _reparer_affine():
    """Contournement du bug de propriété mise en cache sur Affine dans certaines versions."""
    try:
        from affine import Affine
    except ImportError:
        return
    try:
        tuple(Affine.identity())
    except TypeError:
        attribut = Affine.__dict__.get("_astuple")
        fonction = getattr(attribut, "func", None)
        if fonction is not None:
            Affine._astuple = property(fonction)


_reparer_affine()


# 1. PARAMÈTRES

EXECUTER = {1: True, 2: True, 3: True, 4: True, 5: True}
EPSG_DEFAUT_L93 = 2154

# ---------- Programme 1 : fond de vallée / versants ----------
P1_DOSSIER_ENTREE = Path(r"D:\sorties_SG2\cartes des classes\TIF")
P1_DOSSIER_SORTIE = P1_DOSSIER_ENTREE / "resultats_zones"
P1_DOSSIER_MNT = Path(r"D:\altitudes")
P1_MNT_PAR_MOT_CLE = {
    "ossau": P1_DOSSIER_MNT / "DEM_Ossau_Oloron_L93.tif",
    "saison": P1_DOSSIER_MNT / "DEM_Saison_Mauleon_L93.tif",
}
P1_RGB_EAU = (0, 110, 255)
# Séparation fond de vallée / versants : pente locale + altitude relative (au-dessus du cours d'eau)
# Un pixel est « fond de vallée » si pente <= seuil_pente ET hauteur au-dessus du cours d'eau <= seuil_alt.
# Seuils à régler par bassin (le print de séparer_zones_vallee donne la part de fond obtenue).
P1_SEUILS_PAR_MOT_CLE = {
    "ossau":  {"pente_deg": 8.0, "alt_rel_m": 30.0},   # vallée large
    "saison": {"pente_deg": 8.0, "alt_rel_m": 30.0},   # Mauléon : vallée plus encaissée, à ajuster
}
P1_SEUILS_DEFAUT = {"pente_deg": 8.0, "alt_rel_m": 30.0}
P1_LISSAGE_MNT_SIGMA = 1.0        # lissage gaussien du MNT (pixels) avant calcul de la pente, 0 = désactivé
P1_ALT_MAX_EAU_M = 150.0          # pixels « Eau » situés à plus de X m au-dessus du point le plus bas du bassin = ignorés (neige, ombres, lacs d'altitude)
P1_NETTOYAGE_FOND = True          # ouverture morphologique 3x3 pour retirer le « poivre et sel »
P1_RGB_EN_FLOAT32_NAN = True
P1_SAUVEGARDER_PNG = True
P1_SAUVEGARDER_PNG_DANS_DOSSIER_ENTREE = True
P1_AFFICHER_PNG = False

PALETTE_CLASSES_1BANDE = {
    1: (0, 110, 255),    # Eau
    2: (160, 160, 160),  # Roche / sol nu
    3: (140, 210, 90),   # Végétation rase
    4: (30, 110, 40),    # Forêt
    5: (255, 0, 0),      # Autres
}

# ---------- Programme 2 : statistiques et graphiques ----------
P2_DOSSIER_ZONES = P1_DOSSIER_SORTIE
P2_DOSSIER_EXPORT = P2_DOSSIER_ZONES / "graphiques_4"
P2_AFFICHER = True
P2_BASSINS = {"Ossau": "ossau", "Mauleon": "saison"}
P2_DATES = ("1984", "2024")
CLASSES_RGB = {
    "Eau": (0, 110, 255),
    "Roche / sol nu": (160, 160, 160),
    "Végétation rase": (140, 210, 90),
    "Forêt": (30, 110, 40),
    "Autres": (255, 0, 0),
}
COULEURS_GRAPHIQUE = {
    "Eau": "#006EFF",
    "Roche / sol nu": "#A0A0A0",
    "Végétation rase": "#8CD25A",
    "Forêt": "#1E6E28",
    "Autres": "#FF0000",
}

# ---------- Programme 3 : cartes de changement (Ossau et Mauleon) ----------
P3_SHP_PATH = r"D:\bassin_versant\bassins_versants.shp"
P3_BASSINS_CHANGEMENT = {
    "Ossau": {
        "ancien": r"D:\sorties_SG2\cartes des classes\TIF\1984_Ossau_Oloron_classes.tif",
        "nouveau": r"D:\sorties_SG2\cartes des classes\TIF\2024_Ossau_Oloron_classes.tif",
        "mot_cle_shp": "ossau",
    },
    "Mauleon": {
        "ancien": r"D:\sorties_SG2\cartes des classes\TIF\1984_Saison_Mauleon_classes.tif",
        "nouveau": r"D:\sorties_SG2\cartes des classes\TIF\2024_Saison_Mauleon_classes.tif",
        "mot_cle_shp": "saison",
    },
}
CODES_CLASSES = {
    "eau": 1,
    "roche_sol_nu": 2,
    "vegetation_rase": 3,
    "foret": 4,
    "autres": 5,
}
CLASSES_CHANGEMENT = ["foret", "vegetation_rase", "roche_sol_nu"]
COULEUR_STABLE = np.array([0, 0, 255], dtype=np.uint8)
COULEUR_PERTE = np.array([255, 0, 0], dtype=np.uint8)
COULEUR_GAIN = np.array([0, 255, 0], dtype=np.uint8)
COULEUR_BLANC = np.array([255, 255, 255], dtype=np.uint8)
COULEUR_HORS_BV = np.array([128, 128, 128], dtype=np.uint8)

# ---------- Programme 4 : matrices de confusion (1990, 2000, 2006, 2012, 2018) ----------
P4_ANNEES = (1990, 2000, 2006, 2012, 2018)
P4_DOSSIER_TIF = Path(r"D:\sorties_SG2\cartes des classes\TIF")
P4_DOSSIER_CLC = Path(r"D:\CLC_L93_triés")
P4_DOSSIER_SORTIE = P4_DOSSIER_TIF / "matrices_confusion_clc"
P4_BASSIN_MOT_CLE = "ossau"
P4_CLC_CODE_FIELD = None
P4_AFFICHER_FIGURES = True
P4_SAUVEGARDER_FIGURES = True
P4_CLASSES = ["Eau", "Roche / sol nu", "Végétation rase", "Forêt", "Autres"]
P4_RGB_TO_CLASS = {
    (0, 110, 255): 0,
    (0, 0, 255): 0,
    (160, 160, 160): 1,
    (255, 255, 0): 1,
    (140, 210, 90): 2,
    (144, 238, 144): 2,
    (30, 110, 40): 3,
    (0, 100, 0): 3,
    (255, 0, 0): 4,
}
P4_CODE_TO_CLASS = {
    CODES_CLASSES["eau"]: 0,
    CODES_CLASSES["roche_sol_nu"]: 1,
    CODES_CLASSES["vegetation_rase"]: 2,
    CODES_CLASSES["foret"]: 3,
    CODES_CLASSES["autres"]: 4,
}
P4_CLC_PAR_CLASSE = {
    0: [511, 5111, 5112, 512, 521, 522, 523],
    1: [331, 332, 335],
    2: [141, 142, 211, 2111, 2112, 212, 213, 221, 222, 2221, 2222, 2223, 2224, 223,
        231, 241, 242, 243, 244, 321, 322, 323, 324, 333, 411, 412, 421, 422, 423],
    3: [311, 3111, 3112, 312, 313],
    4: [111, 112, 121, 122, 123, 124, 131, 132, 133, 334],
}
P4_CLC_TO_CLASS = {code: cid for cid, codes in P4_CLC_PAR_CLASSE.items() for code in codes}

# ---------- Programme 5 : NDVI et événements (fichiers .csv des dossiers 64 et ONF) ----------
P5_DOSSIER_TIF = Path(r"D:\sorties_SG2\NDVI")
P5_DOSSIER_SORTIE = P5_DOSSIER_TIF / "resultats_evenements"
# Dossiers (ou fichiers .csv) contenant les CSV de mouvements
P5_DOSSIERS_CSV = [
    Path(r"D:\64"),
    Path(r"D:\ONF"),
]
# Séparateur détecté automatiquement dans l'en-tête ; P5_SEPARATEUR_CSV sert de repli
P5_SEPARATEUR_CSV = ";"
P5_SEPARATEURS_POSSIBLES = (";", ",", "\t", "|")
P5_EPSG_DEFAUT_NDVI = 2154
ANNEE_DEBUT = 1984
ANNEE_FIN = 2024
P5_TAILLE_FENETRE = 5
# Mot-clé (minuscules) dans nom_shp / nom du fichier -> nom du bassin affiché sur les graphiques
# Événements ignorés (et jamais traités) si 'nom_left', 'nom_shp' ou 'vallee' contient un de ces mots-clés (minuscules)
P5_BASSINS_EXCLUS = ["steengrace", "sainteengrace"]
P5_NOMS_BASSINS = {
    "ossau": "Ossau (Oloron)",
    "saison": "Saison (Mauléon)",
}
P5_AFFICHER_FIGURES = True




# 2. PROGRAMME 1 : FOND DE VALLÉE / VERSANTS (2 GRILLES RGB + PNG)

def charger_grille_rgb(chemin):
    """Charge un .tif (3 bandes RGB ou 1 bande classée) -> (grille (H, W, 3) uint8, profil, résolution en m)."""
    with rasterio.open(chemin) as src:
        profil = src.meta.copy()
        res_x, res_y = (abs(r) for r in src.res)
        resolution_m = float((res_x + res_y) / 2.0)

        if src.count >= 3:
            rgb = src.read([1, 2, 3])
            if np.issubdtype(rgb.dtype, np.floating):
                rgb = np.nan_to_num(rgb)
            return np.ascontiguousarray(np.moveaxis(rgb, 0, -1)).astype(np.uint8), profil, resolution_m

        bande = src.read(1)
        grille = np.zeros((*bande.shape, 3), dtype=np.uint8)

        try:
            cmap = src.colormap(1)
        except ValueError:
            cmap = None
        if cmap:
            for val, rgba in cmap.items():
                grille[bande == val] = rgba[:3]
            return grille, profil, resolution_m

        if np.issubdtype(bande.dtype, np.floating):
            codes = np.unique(bande[~np.isnan(bande)])
        else:
            codes = np.unique(bande)
        if set(codes.tolist()) <= set(PALETTE_CLASSES_1BANDE) | {0, 255}:
            for code, rgb_tuple in PALETTE_CLASSES_1BANDE.items():
                grille[bande == code] = rgb_tuple
            return grille, profil, resolution_m

        valide = np.isfinite(bande)
        if src.nodata is not None:
            valide &= bande != src.nodata
        if valide.any():
            vmin, vmax = float(bande[valide].min()), float(bande[valide].max())
            if vmax > vmin:
                gris = np.zeros(bande.shape, dtype=np.uint8)
                gris[valide] = ((bande[valide] - vmin) / (vmax - vmin) * 255).astype(np.uint8)
                grille[:] = gris[..., None]
        return grille, profil, resolution_m


def charger_mnt_aligne(chemin_mnt, profil_ref, cache_mnt=None):
    """Charge le MNT (avec cache optionnel par chemin) et le reprojette sur la grille de référence."""
    mnt = np.full((profil_ref["height"], profil_ref["width"]), np.nan, dtype=np.float32)
    crs_dst = profil_ref.get("crs") or CRS.from_epsg(EPSG_DEFAUT_L93)
    cle = str(Path(chemin_mnt).resolve())

    if cache_mnt is not None and cle in cache_mnt:
        src_arr, src_transform, src_crs, src_nodata = cache_mnt[cle]
        reproject(
            source=src_arr,
            destination=mnt,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=profil_ref["transform"],
            dst_crs=crs_dst,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    else:
        with rasterio.open(chemin_mnt) as src:
            src_transform = src.transform
            src_crs = src.crs or CRS.from_epsg(EPSG_DEFAUT_L93)
            src_nodata = src.nodata
            if cache_mnt is not None:
                src_arr = src.read(1)
                cache_mnt[cle] = (src_arr, src_transform, src_crs, src_nodata)
                source = src_arr
            else:
                source = rasterio.band(src, 1)
            reproject(
                source=source,
                destination=mnt,
                src_transform=src_transform,
                src_crs=src_crs,
                src_nodata=src_nodata,
                dst_transform=profil_ref["transform"],
                dst_crs=crs_dst,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
    mnt[~np.isfinite(mnt)] = np.nan
    return mnt


def extraire_masque_cours_eau(grille_rgb, mnt, masque_bassin, rgb_eau):
    """Pixels « Eau » du bassin, sinon 5 % des points les plus bas du MNT."""
    masque_eau = masque_bassin & np.all(grille_rgb == np.array(rgb_eau, dtype=np.uint8), axis=2)
    if P1_ALT_MAX_EAU_M is not None and masque_bassin.any():
        alt_min_bassin = np.nanmin(mnt[masque_bassin])
        masque_eau &= np.nan_to_num(mnt, nan=np.inf) <= alt_min_bassin + P1_ALT_MAX_EAU_M
    if np.count_nonzero(masque_eau) >= 2:
        return binary_closing(masque_eau, structure=np.ones((3, 3), dtype=bool)) & masque_bassin

    seuil_bas = np.nanpercentile(mnt[masque_bassin], 5.0)
    return masque_bassin & (mnt <= seuil_bas)


def separer_zones_vallee(grille_rgb, mnt, masque_bassin, masque_cours_eau, resolution_m,
                         seuil_pente_deg=8.0, seuil_alt_rel_m=30.0):
    """Retourne (grille fond de vallée RGB, grille versants RGB).

    Fond de vallée : pente locale <= seuil_pente_deg ET altitude relative <= seuil_alt_rel_m.
    Versant : tout le reste du bassin.
    """
    # Pente locale (degrés) sur un MNT éventuellement lissé
    mnt_pente = np.where(np.isfinite(mnt), mnt, np.nanmean(mnt[masque_bassin]))
    if P1_LISSAGE_MNT_SIGMA and P1_LISSAGE_MNT_SIGMA > 0:
        mnt_pente = gaussian_filter(mnt_pente, P1_LISSAGE_MNT_SIGMA)
    dy, dx = np.gradient(mnt_pente, resolution_m)
    pente_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

    # Altitude relative : hauteur au-dessus du pixel de cours d'eau le plus proche
    _, indices = distance_transform_edt(~masque_cours_eau, return_indices=True)
    alt_relative = mnt - mnt[indices[0], indices[1]]

    masque_fond = masque_bassin & (pente_deg <= seuil_pente_deg) & (alt_relative <= seuil_alt_rel_m)
    if P1_NETTOYAGE_FOND:
        masque_fond = binary_opening(masque_fond, structure=np.ones((3, 3), dtype=bool)) & masque_bassin
    masque_versant = masque_bassin & ~masque_fond

    nb_bassin = max(int(masque_bassin.sum()), 1)
    print(f"  seuils : pente <= {seuil_pente_deg}° et alt. relative <= {seuil_alt_rel_m} m"
          f" | fond : {100 * masque_fond.sum() / nb_bassin:.1f} % du bassin"
          f" | pente médiane : {np.nanmedian(pente_deg[masque_bassin]):.1f}°"
          f" | pixels d'eau : {int(masque_cours_eau.sum())}")

    return grille_rgb * masque_fond[..., None], grille_rgb * masque_versant[..., None]


def _ecrire_rgb(chemin, grille_rgb, masque_bassin, profil, en_float32_nan):
    if en_float32_nan:
        data = grille_rgb.astype(np.float32)
        data[~masque_bassin] = np.nan
        profil = {**profil, "dtype": "float32", "nodata": np.nan}
    else:
        data = grille_rgb
        profil = {**profil, "dtype": "uint8", "nodata": None}
    profil.update(driver="GTiff", count=3, compress="lzw")
    with rasterio.open(chemin, "w", **profil) as dst:
        dst.write(np.moveaxis(data, -1, 0))


def sauvegarder_png_fond_versant(grille_fond_rgb, grille_versant_rgb, masque_bassin,
                                  chemins_png, titre=""):
    """Enregistre un PNG comparant Fond de vallée (classes RGB) et Versants (classes RGB)."""
    fond_vis = grille_fond_rgb.astype(np.float32) / 255.0
    versant_vis = grille_versant_rgb.astype(np.float32) / 255.0
    fond_vis[~masque_bassin] = 0.90
    versant_vis[~masque_bassin] = 0.90

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    if titre:
        fig.suptitle(titre, fontsize=12, fontweight="bold")

    axes[0].imshow(fond_vis)
    axes[0].set_title("Fond de vallée (classes RGB)")
    axes[0].axis("off")

    axes[1].imshow(versant_vis)
    axes[1].set_title("Versants (classes RGB)")
    axes[1].axis("off")

    plt.tight_layout()
    for chemin_png in chemins_png:
        Path(chemin_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin_png, dpi=180, bbox_inches="tight")

    if P1_AFFICHER_PNG:
        plt.show()
    else:
        plt.close(fig)


def traiter_fichier_tif(chemin_classes, chemin_mnt, cache_mnt=None, seuils=None):
    """Produit 2 grilles RGB (.tif) + image PNG séparant fond de vallée et versants."""
    grille_rgb, profil_ref, resolution_m = charger_grille_rgb(chemin_classes)
    mnt = charger_mnt_aligne(chemin_mnt, profil_ref, cache_mnt=cache_mnt)
    masque_bassin = np.isfinite(mnt)
    if not masque_bassin.any():
        raise ValueError(f"Le MNT {chemin_mnt.name} ne recouvre pas {chemin_classes.name}.")

    masque_cours_eau = extraire_masque_cours_eau(grille_rgb, mnt, masque_bassin, P1_RGB_EAU)
    seuils = seuils or P1_SEUILS_DEFAUT
    print(f"[{chemin_classes.name}]")
    grille_fond, grille_versant = separer_zones_vallee(
        grille_rgb, mnt, masque_bassin, masque_cours_eau, resolution_m,
        seuil_pente_deg=seuils["pente_deg"], seuil_alt_rel_m=seuils["alt_rel_m"]
    )

    stem = chemin_classes.stem
    chemin_fond = P1_DOSSIER_SORTIE / f"{stem}_fond_vallee_rgb.tif"
    chemin_versant = P1_DOSSIER_SORTIE / f"{stem}_versants_rgb.tif"
    _ecrire_rgb(chemin_fond, grille_fond, masque_bassin, profil_ref, P1_RGB_EN_FLOAT32_NAN)
    _ecrire_rgb(chemin_versant, grille_versant, masque_bassin, profil_ref, P1_RGB_EN_FLOAT32_NAN)

    chemins_png = []
    if P1_SAUVEGARDER_PNG:
        chemins_png.append(P1_DOSSIER_SORTIE / f"{stem}_fond_vallee_vs_versants.png")
    if P1_SAUVEGARDER_PNG_DANS_DOSSIER_ENTREE:
        chemins_png.append(chemin_classes.parent / f"{stem}_fond_vallee_vs_versants.png")

    if chemins_png:
        sauvegarder_png_fond_versant(
            grille_fond, grille_versant, masque_bassin, chemins_png, titre=chemin_classes.name
        )

    return {
        "fond_tif": chemin_fond,
        "versants_tif": chemin_versant,
        "png": chemins_png,
    }


def programme1_separer_zones():
    """Traite tous les .tif et retourne {nom_carte: {'fond_tif': ..., 'versants_tif': ..., 'png': [...]}}."""
    P1_DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    sorties_par_carte = {}
    cache_mnt = {}
    for fichier in sorted(P1_DOSSIER_ENTREE.glob("*.tif")):
        nom = fichier.stem.lower()
        if nom.endswith("_fond_vallee_rgb") or nom.endswith("_versants_rgb"):
            continue
        mot_choisi = next((mot for mot in P1_MNT_PAR_MOT_CLE if mot in nom), None)
        if mot_choisi is None:
            continue
        sorties_par_carte[fichier.stem] = traiter_fichier_tif(
            fichier, P1_MNT_PAR_MOT_CLE[mot_choisi], cache_mnt=cache_mnt,
            seuils=P1_SEUILS_PAR_MOT_CLE.get(mot_choisi, P1_SEUILS_DEFAUT),
        )
    return sorties_par_carte



# 3. PROGRAMME 2 : STATISTIQUES ET 4 GRAPHIQUES 
# Remarque : on aurait pu modifier ce programme pour comparer toutes les cartes des classes une à une 
# année par année en séparant les bassins versants et en créant de nombreux histogrammes

def _cle(r, g, b):
    return (int(r) << 16) | (int(g) << 8) | int(b)


def charger_grille_rgb_zones(chemin):
    """Charge un GeoTIFF RGB (sortie du programme 1) en (H, W, 3) uint8. NaN -> noir."""
    with rasterio.open(chemin) as src:
        if src.count < 3:
            raise ValueError(f"{chemin} doit avoir 3 bandes RGB.")
        rgb = src.read([1, 2, 3])
    if np.issubdtype(rgb.dtype, np.floating):
        rgb = np.nan_to_num(rgb)
    return np.ascontiguousarray(np.moveaxis(rgb, 0, -1)).astype(np.uint8)


def trouver_fichier(dossier, annee, mot_cle, suffixe):
    """Trouve le .tif dont le nom contient l'année et le mot-clé et finit par `suffixe`."""
    for f in sorted(dossier.glob("*.tif")):
        nom = f.stem.lower()
        if str(annee) in nom and mot_cle in nom and nom.endswith(suffixe):
            return f
    raise FileNotFoundError(f"Aucun fichier '*{annee}*{mot_cle}*{suffixe}.tif' dans {dossier}")


def calculer_pourcentages(grilles, palette=CLASSES_RGB):
    """% de chaque classe par grille, sur les pixels non noirs (noir = hors zone)."""
    lignes = {}
    for nom, grille in grilles.items():
        valide = grille.any(axis=2)
        nb_valides = int(np.count_nonzero(valide))
        if nb_valides == 0:
            raise ValueError(f"Aucun pixel valide dans la grille '{nom}'.")

        cles = (
            (grille[:, :, 0].astype(np.uint32) << 16)
            | (grille[:, :, 1].astype(np.uint32) << 8)
            | grille[:, :, 2]
        )
        valeurs, effectifs = np.unique(cles[valide], return_counts=True)
        comptes = dict(zip(valeurs.tolist(), effectifs.tolist()))
        lignes[nom] = {
            classe: 100.0 * comptes.get(_cle(*rgb), 0) / nb_valides for classe, rgb in palette.items()
        }
    return pd.DataFrame.from_dict(lignes, orient="index")[list(palette)]


def tracer_barres(df, titre, chemin_png=None, afficher=True, couleurs=COULEURS_GRAPHIQUE):
    """Histogramme empilé des pourcentages (une barre par ligne de `df`)."""
    fig, ax = plt.subplots(figsize=(max(7.5, 1.5 * len(df)), 5.2))
    x = np.arange(len(df))
    cumul = np.zeros(len(df))

    for classe in df.columns:
        valeurs = df[classe].to_numpy(dtype=float)
        barres = ax.bar(x, valeurs, bottom=cumul, width=0.52, label=classe,
                        color=couleurs.get(classe), edgecolor="white", linewidth=0.7)
        for rect, val, base in zip(barres, valeurs, cumul):
            if val >= 5.0:
                ax.text(rect.get_x() + rect.get_width() / 2, base + val / 2, f"{val:.1f}%",
                        ha="center", va="center", fontsize=8.5, fontweight="bold",
                        color="white" if classe in ("Eau", "Forêt") else "#1A1A1A")
        cumul += valeurs

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("Part des pixels valides (%)", fontsize=10.5)
    ax.set_ylim(0, max(100.0, cumul.max() * 1.03))
    ax.set_title(titre, fontsize=11.5, fontweight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Classes", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    plt.tight_layout()

    if chemin_png is not None:
        fig.savefig(chemin_png, dpi=300, bbox_inches="tight")
    if afficher:
        plt.show()
    else:
        plt.close(fig)


def generer_les_4_graphiques(fonds, versants):
    """`fonds` et `versants` : dict {(bassin, date): grille RGB}. Retourne 4 DataFrames."""
    sortie = Path(P2_DOSSIER_EXPORT)
    sortie.mkdir(parents=True, exist_ok=True)
    dates = P2_DATES
    tableaux = {}

    for i, bassin in enumerate(P2_BASSINS, start=1):
        grilles = {f"{bassin} {d}": fonds[(bassin, d)] + versants[(bassin, d)] for d in dates}
        df = calculer_pourcentages(grilles)
        tableaux[f"bassin{i}_1984_2024"] = df
        tracer_barres(df, f"{bassin} — Comparaison {dates[0]} vs {dates[-1]} (%)",
                      sortie / f"{i}_{bassin.lower()}_1984_vs_2024.png", P2_AFFICHER)

    for i, bassin in enumerate(P2_BASSINS, start=1):
        grilles = {}
        for d in dates:
            grilles[f"{d} - Fond de vallée"] = fonds[(bassin, d)]
            grilles[f"{d} - Versant"] = versants[(bassin, d)]
        df = calculer_pourcentages(grilles)
        tableaux[f"bassin{i}_fond_versant_dates"] = df
        tracer_barres(df, f"{bassin} — Fond de vallée vs Versant ({' et '.join(dates)}) (%)",
                      sortie / f"{i + 2}_{bassin.lower()}_fond_vs_versant.png", P2_AFFICHER)

    for cle, df in tableaux.items():
        df.to_csv(sortie / f"{cle}.csv", sep=";", decimal=",")
    return tableaux


def programme2_graphiques():
    fonds, versants = {}, {}
    for bassin, mot_cle in P2_BASSINS.items():
        for date in P2_DATES:
            fonds[(bassin, date)] = charger_grille_rgb_zones(
                trouver_fichier(P2_DOSSIER_ZONES, date, mot_cle, "_fond_vallee_rgb"))
            versants[(bassin, date)] = charger_grille_rgb_zones(
                trouver_fichier(P2_DOSSIER_ZONES, date, mot_cle, "_versants_rgb"))

    tableaux = generer_les_4_graphiques(fonds, versants)
    for nom, df in tableaux.items():
        print(f"\n--- {nom} ---")
        print(df.round(2))
    return tableaux



# 4. PROGRAMME 3 : CARTES DE CHANGEMENT (OSSAU ET MAULEON)

def lire_raster(path_tif):
    """Lit un raster 1 bande -> (données, masque NoData/NaN, transform, crs)."""
    with rasterio.open(path_tif) as src:
        if src.count != 1:
            raise ValueError(f"{path_tif} contient {src.count} bandes (1 attendue).")
        masque = src.read(1, masked=True)
        data = np.ma.getdata(masque)
        nan_mask = np.ma.getmaskarray(masque).copy()
        if np.issubdtype(data.dtype, np.floating):
            nan_mask |= np.isnan(data)
        return data, nan_mask, src.transform, src.crs


def _filtrer_geometries_bassin(gdf_bv, mot_cle_shp):
    """Filtre les entités du shapefile correspondant au bassin si un champ textuel matche."""
    if not mot_cle_shp or gdf_bv.empty:
        return gdf_bv
    mot = mot_cle_shp.lower()
    for col in gdf_bv.columns:
        if col == gdf_bv.geometry.name:
            continue
        masque = gdf_bv[col].astype(str).str.lower().str.contains(mot, na=False)
        if masque.any():
            return gdf_bv[masque]
    return gdf_bv


def _calculer_changement_bassin(nom_bassin, cfg_bassin, gdf_bv_base):
    """Calcule et affiche les cartes de changement pour un bassin donné."""
    data_ancien, nan_ancien, transform, crs = lire_raster(cfg_bassin["ancien"])
    data_nouveau, nan_nouveau, transform_nouv, crs_nouv = lire_raster(cfg_bassin["nouveau"])

    if data_ancien.shape != data_nouveau.shape:
        raise ValueError(f"[{nom_bassin}] Les deux grilles n'ont pas les mêmes dimensions !")
    if transform != transform_nouv or crs != crs_nouv:
        raise ValueError(f"[{nom_bassin}] Les deux grilles ne sont pas alignées (transform ou CRS différents) !")

    shape_hw = data_ancien.shape
    crs_cible = crs or CRS.from_epsg(EPSG_DEFAUT_L93)

    gdf_bv = _filtrer_geometries_bassin(gdf_bv_base, cfg_bassin.get("mot_cle_shp"))
    if gdf_bv.crs is None:
        gdf_bv = gdf_bv.set_crs(crs_cible)
    elif gdf_bv.crs != crs_cible:
        gdf_bv = gdf_bv.to_crs(crs_cible)

    dans_bv = geometry_mask(gdf_bv.geometry, out_shape=shape_hw, transform=transform,
                            invert=True, all_touched=False)

    codes_valides = list(CODES_CLASSES.values())
    valide_both = (
        ~nan_ancien & ~nan_nouveau
        & np.isin(data_ancien, codes_valides)
        & np.isin(data_nouveau, codes_valides)
    )
    dans_bv_valide = dans_bv & valide_both

    nouv_eau = data_nouveau == CODES_CLASSES["eau"]
    nouv_autres = data_nouveau == CODES_CLASSES["autres"]
    anc_eau = data_ancien == CODES_CLASSES["eau"]
    anc_autres = data_ancien == CODES_CLASSES["autres"]

    ouest, sud, est, nord = array_bounds(shape_hw[0], shape_hw[1], transform)
    extent = (ouest, est, sud, nord)

    legende = [
        mpatches.Patch(color=COULEUR_STABLE / 255.0, label="Stable (Bleu)"),
        mpatches.Patch(color=COULEUR_PERTE / 255.0, label="Perte (Rouge)"),
        mpatches.Patch(color=COULEUR_GAIN / 255.0, label="Gain (Vert)"),
        mpatches.Patch(color=COULEUR_BLANC / 255.0, label="NaN / Autres dans BV (Blanc)"),
        mpatches.Patch(color=COULEUR_HORS_BV / 255.0, label="Hors BV (Gris)"),
    ]

    cartes_bassin = {}
    transitions_bassin = {}

    for classe_cible in CLASSES_CHANGEMENT:
        code = CODES_CLASSES[classe_cible]

        anc_cible = dans_bv_valide & (data_ancien == code)
        nouv_cible = dans_bv_valide & (data_nouveau == code)

        mask_stable = anc_cible & nouv_cible
        mask_perte = anc_cible & ~nouv_cible
        mask_gain = nouv_cible & ~anc_cible

        img = np.full((*shape_hw, 3), 255, dtype=np.uint8)
        img[~dans_bv] = COULEUR_HORS_BV
        img[mask_stable] = COULEUR_STABLE
        img[mask_perte] = COULEUR_PERTE
        img[mask_gain] = COULEUR_GAIN
        cartes_bassin[classe_cible] = img

        transitions_bassin[classe_cible] = {
            "perte_vers_eau": int(np.count_nonzero(mask_perte & nouv_eau)),
            "perte_vers_autres": int(np.count_nonzero(mask_perte & nouv_autres)),
            "gain_depuis_eau": int(np.count_nonzero(mask_gain & anc_eau)),
            "gain_depuis_autres": int(np.count_nonzero(mask_gain & anc_autres)),
        }

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(img, extent=extent)
        ax.set_title(f"Carte de changement ({nom_bassin}) - {classe_cible}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend(handles=legende, loc="upper right", fontsize=8, framealpha=0.9)
        plt.tight_layout()
        plt.show()

        print(f"--- {nom_bassin} | {classe_cible} ---")
        print(f"Stable : {np.count_nonzero(mask_stable)} px | Perte : {np.count_nonzero(mask_perte)} px"
              f" | Gain : {np.count_nonzero(mask_gain)} px")
        print(transitions_bassin[classe_cible])

    return cartes_bassin, transitions_bassin


def programme3_cartes_changement():
    gdf_bv_base = gpd.read_file(P3_SHP_PATH)
    cartes_changement = {}
    transitions_detaillees = {}

    for nom_bassin, cfg_bassin in P3_BASSINS_CHANGEMENT.items():
        try:
            cartes_changement[nom_bassin], transitions_detaillees[nom_bassin] = (
                _calculer_changement_bassin(nom_bassin, cfg_bassin, gdf_bv_base)
            )
        except Exception as exc:
            print(f"Attention ({nom_bassin}) : {exc}")

    return cartes_changement, transitions_detaillees



# 5. PROGRAMME 4 : MATRICES DE CONFUSION (1990, 2000, 2006, 2012, 2018)

def _trouver_tif_annee(annee):
    """Cherche le .tif correspondant à `annee` et au bassin cible."""
    annee_str = str(annee)
    suffixe_2d = annee_str[-2:]
    for p in sorted(P4_DOSSIER_TIF.glob("*.tif")):
        nom = p.stem.lower()
        if "_fond_vallee_rgb" in nom or "_versants_rgb" in nom:
            continue
        if P4_BASSIN_MOT_CLE and P4_BASSIN_MOT_CLE.lower() not in nom:
            continue
        if annee_str in nom or f"clc{suffixe_2d}" in nom:
            return p
    raise FileNotFoundError(f"Aucun .tif trouvé pour l'année {annee} dans {P4_DOSSIER_TIF}.")


def _trouver_shp_clc_annee(annee):
    """Cherche le shapefile CLC correspondant à `annee`."""
    annee_str = str(annee)
    suffixe_2d = annee_str[-2:]
    for p in sorted(P4_DOSSIER_CLC.rglob("*.shp")):
        nom = p.stem.lower()
        parent = str(p.parent).lower()
        if P4_BASSIN_MOT_CLE and P4_BASSIN_MOT_CLE.lower() not in f"{nom}_{parent}":
            continue
        if annee_str in f"{nom}_{parent}" or suffixe_2d in nom:
            return p
    raise FileNotFoundError(f"Aucun .shp CLC trouvé pour l'année {annee} dans {P4_DOSSIER_CLC}.")


def _detecter_champ_clc(gdf, annee):
    """Détecte automatiquement le champ de code CLC dans le GeoDataFrame."""
    if P4_CLC_CODE_FIELD and P4_CLC_CODE_FIELD in gdf.columns:
        return P4_CLC_CODE_FIELD
    suffixe_2d = str(annee)[-2:]
    candidats = [f"CODE_{suffixe_2d}", f"code_{suffixe_2d}", "CODE_CLC", "code_clc", "CODE_18", "code_18"]
    for col in candidats:
        if col in gdf.columns:
            return col
    for col in gdf.columns:
        if "code" in col.lower() or "clc" in col.lower():
            return col
    raise KeyError(f"Champ de code CLC introuvable pour {annee}. Colonnes : {list(gdf.columns)}")


def _tracer_figure_matrice_confusion(cm_df, annee, exactitude, chemin_png=None):
    """Trace une figure lisible de la matrice de confusion (effectifs + % par ligne TIF)."""
    valeurs = cm_df.to_numpy(dtype=float)
    totaux_lignes = valeurs.sum(axis=1, keepdims=True)
    pourcentages = np.divide(valeurs * 100.0, totaux_lignes, out=np.zeros_like(valeurs), where=totaux_lignes > 0)

    fig, ax = plt.subplots(figsize=(8.8, 6.8))
    im = ax.imshow(pourcentages, cmap="Blues", vmin=0.0, vmax=100.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Part de la ligne TIF (%)", fontsize=10)

    ax.set_xticks(np.arange(len(cm_df.columns)))
    ax.set_yticks(np.arange(len(cm_df.index)))
    ax.set_xticklabels(cm_df.columns, rotation=20, ha="right", fontsize=9.5)
    ax.set_yticklabels(cm_df.index, fontsize=9.5)
    ax.set_title(
        f"Matrice de confusion {annee} — Exactitude globale : {exactitude:.2%}",
        fontsize=11.5, fontweight="bold", pad=12,
    )

    seuil = 50.0
    for i in range(valeurs.shape[0]):
        for j in range(valeurs.shape[1]):
            nb = int(valeurs[i, j])
            pct = pourcentages[i, j]
            couleur_texte = "white" if pct >= seuil else "#1A1A1A"
            ax.text(
                j, i, f"{nb:,}\n({pct:.1f}%)".replace(",", " "),
                ha="center", va="center", fontsize=8.2,
                fontweight="bold" if i == j else "normal",
                color=couleur_texte,
            )

    plt.tight_layout()
    if chemin_png is not None and P4_SAUVEGARDER_FIGURES:
        Path(chemin_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(chemin_png, dpi=220, bbox_inches="tight")

    if P4_AFFICHER_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def _calculer_matrice_une_annee(annee, chemin_tif, chemin_shp):
    """Calcule la matrice de confusion, les métriques et la figure pour une année donnée."""
    n = len(P4_CLASSES)

    with rasterio.open(chemin_tif) as src:
        tif_crs = src.crs or CRS.from_epsg(EPSG_DEFAUT_L93)
        transform, out_shape = src.transform, src.shape
        tif_idx = np.full(out_shape, -1, dtype=np.int16)

        if src.count >= 3:
            rgb = src.read([1, 2, 3])
            if np.issubdtype(rgb.dtype, np.floating):
                rgb = np.nan_to_num(rgb)
            rgb = rgb.astype(np.int32)
            cle = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
            for (r, g, b), class_id in P4_RGB_TO_CLASS.items():
                tif_idx[cle == ((r << 16) | (g << 8) | b)] = class_id
        else:
            bande = src.read(1, masked=True)
            data, nodata = np.ma.getdata(bande), np.ma.getmaskarray(bande)
            for code, class_id in P4_CODE_TO_CLASS.items():
                tif_idx[(data == code) & ~nodata] = class_id

    gdf = gpd.read_file(chemin_shp)
    if gdf.crs is None:
        gdf = gdf.set_crs(tif_crs)
    elif gdf.crs != tif_crs:
        gdf = gdf.to_crs(tif_crs)

    champ_code = _detecter_champ_clc(gdf, annee)
    codes = pd.to_numeric(gdf[champ_code], errors="coerce")
    class_ids = codes.map(lambda v: P4_CLC_TO_CLASS.get(int(v)) if pd.notna(v) else np.nan)
    garde = class_ids.notna() & gdf.geometry.notna() & ~gdf.geometry.is_empty
    if not garde.any():
        raise ValueError(f"Aucun polygone CLC reconnu pour {annee} dans '{champ_code}'.")

    clc_idx = rasterize(
        shapes=list(zip(gdf.geometry[garde], class_ids[garde].astype(int))),
        out_shape=out_shape,
        transform=transform,
        fill=-1,
        dtype="int16",
        all_touched=False,
    )

    valid = (tif_idx >= 0) & (clc_idx >= 0)
    if not valid.any():
        raise ValueError(f"Aucun pixel commun valide pour {annee} entre {chemin_tif.name} et {chemin_shp.name}.")

    y_pred = tif_idx[valid].astype(np.intp)
    y_true = clc_idx[valid].astype(np.intp)

    cm = np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)
    cm_tif_lignes = pd.DataFrame(
        cm.T,
        index=[f"TIF: {c}" for c in P4_CLASSES],
        columns=[f"CLC: {c}" for c in P4_CLASSES],
    )

    vrais_positifs = np.diag(cm).astype(float)
    effectif_clc = cm.sum(axis=1)
    effectif_tif = cm.sum(axis=0)
    precision = np.divide(vrais_positifs, effectif_tif, out=np.zeros(n), where=effectif_tif > 0)
    rappel = np.divide(vrais_positifs, effectif_clc, out=np.zeros(n), where=effectif_clc > 0)
    somme_pr = precision + rappel
    f1 = np.divide(2 * precision * rappel, somme_pr, out=np.zeros(n), where=somme_pr > 0)
    exactitude = float(vrais_positifs.sum() / cm.sum())

    rapport = pd.DataFrame(
        {
            "précision": precision,
            "rappel": rappel,
            "f1-score": f1,
            "effectif_clc": effectif_clc,
            "exactitude_globale": exactitude,
        },
        index=P4_CLASSES,
    )

    P4_DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    cm_tif_lignes.to_csv(P4_DOSSIER_SORTIE / f"matrice_confusion_{annee}.csv", sep=";")
    rapport.to_csv(P4_DOSSIER_SORTIE / f"metriques_{annee}.csv", sep=";")
    _tracer_figure_matrice_confusion(
        cm_tif_lignes,
        annee=annee,
        exactitude=exactitude,
        chemin_png=P4_DOSSIER_SORTIE / f"matrice_confusion_{annee}.png",
    )

    print(f"\n=== Année {annee} ({chemin_tif.name} vs {chemin_shp.name}) | Exactitude : {exactitude:.4f} ===")
    print(cm_tif_lignes)
    return cm_tif_lignes


def programme4_matrice_confusion(annees=P4_ANNEES):
    """Calcule, affiche et sauvegarde les matrices de confusion pour 1990, 2000, 2006, 2012 et 2018."""
    matrices = {}
    for annee in annees:
        try:
            tif_p = _trouver_tif_annee(annee)
            shp_p = _trouver_shp_clc_annee(annee)
            matrices[annee] = _calculer_matrice_une_annee(annee, tif_p, shp_p)
        except Exception as exc:
            print(f"Attention ({annee}) : {exc}")
    return matrices



# 6. PROGRAMME 5 : NDVI ET ÉVÉNEMENTS (FICHIERS .CSV DES DOSSIERS 64 ET ONF)

def extraire_annee(nom_fichier):
    """Première année comprise entre ANNEE_DEBUT et ANNEE_FIN dans le nom du fichier."""
    for m in re.findall(r"(19\d{2}|20\d{2})", nom_fichier):
        if ANNEE_DEBUT <= int(m) <= ANNEE_FIN:
            return int(m)
    return None


def _detecter_separateur(chemin_csv, encodage):
    """
    Détecte le séparateur d'un CSV d'après sa ligne d'en-tête (le caractère le plus
    fréquent parmi ; , tabulation |). Évite toute erreur de séparateur, que le fichier
    vienne du dossier 64 (une ligne par événement) ou du dossier ONF (champs entre
    guillemets contenant des retours à la ligne).
    """
    with open(chemin_csv, "r", encoding=encodage, errors="replace", newline="") as f:
        en_tete = f.readline()
    comptes = {s: en_tete.count(s) for s in P5_SEPARATEURS_POSSIBLES}
    meilleur = max(comptes, key=comptes.get)
    return meilleur if comptes[meilleur] > 0 else P5_SEPARATEUR_CSV


def _lire_csv_brut(chemin_csv):
    """Lecture tolérante : encodage et séparateur détectés, lignes mal formées ignorées."""
    derniere_erreur = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            sep = _detecter_separateur(chemin_csv, enc)
            try:
                df = pd.read_csv(chemin_csv, sep=sep, encoding=enc, low_memory=False)
            except pd.errors.ParserError:
                # Nombre de champs incohérent : moteur Python + lignes fautives ignorées
                df = pd.read_csv(chemin_csv, sep=sep, encoding=enc, engine="python",
                                 on_bad_lines="skip")
                print(f"  Attention : lignes mal formées ignorées dans {chemin_csv.name}.")
            df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
            return df
        except UnicodeDecodeError as e:
            derniere_erreur = e
    raise ValueError(f"Impossible de lire {chemin_csv} : {derniere_erreur}")


def _lire_csv_mouvements(chemin_csv):
    """Lit un CSV de mouvements (format 64 ou ONF) -> DataFrame ['annee', 'x', 'y', 'epsg', 'bassin']."""
    df = _lire_csv_brut(chemin_csv)

    # 1) Année : 'an_evt' (ONF) ou 'dateDebut' (64) ou année dans le nom du fichier
    if "an_evt" in df.columns:
        annees = pd.to_numeric(df["an_evt"], errors="coerce")
    elif "dateDebut" in df.columns:
        annees = pd.to_datetime(df["dateDebut"], format="%d/%m/%Y", errors="coerce").dt.year
        if annees.isna().all():
            annees = pd.to_datetime(df["dateDebut"], errors="coerce", dayfirst=True).dt.year
    else:
        annees = pd.Series(extraire_annee(chemin_csv.name), index=df.index)

    # 2) Coordonnées : (X_L93, Y_L93) ONF, (xsaisi, ysaisi) 64, ... ou (lon, lat)
    def num(col):
        return pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")

    if {"X_L93", "Y_L93"}.issubset(df.columns):
        xs, ys, epsg = num("X_L93"), num("Y_L93"), pd.Series(2154, index=df.index)
    elif {"x_l93", "y_l93"}.issubset(df.columns):
        xs, ys, epsg = num("x_l93"), num("y_l93"), pd.Series(2154, index=df.index)
    elif {"x", "y"}.issubset(df.columns):
        xs, ys, epsg = num("x"), num("y"), pd.Series(2154, index=df.index)
    elif {"xsaisi", "ysaisi"}.issubset(df.columns):
        xs, ys = num("xsaisi"), num("ysaisi")
        epsg = (pd.to_numeric(df["epsg"], errors="coerce").fillna(2154)
                if "epsg" in df.columns else pd.Series(2154, index=df.index))
    elif {"longitudeDoublePrec", "latitudeDoublePrec"}.issubset(df.columns):
        xs, ys, epsg = num("longitudeDoublePrec"), num("latitudeDoublePrec"), pd.Series(4326, index=df.index)
    else:
        raise ValueError(f"Colonnes de coordonnées non reconnues dans {chemin_csv.name} : {list(df.columns)}")

    # 3) Bassin : colonne 'nom_shp' (sinon nom du fichier) -> nom affiché
    if "nom_shp" in df.columns:
        brut = df["nom_shp"].astype(str)
    else:
        brut = pd.Series(chemin_csv.name, index=df.index)
    bassin = brut.map(lambda t: next((nom for mot, nom in P5_NOMS_BASSINS.items() if mot in t.lower()), None))
    bassin = bassin.fillna(pd.Series(
        next((nom for mot, nom in P5_NOMS_BASSINS.items() if mot in chemin_csv.name.lower()), "Bassin inconnu"),
        index=df.index))

    id_col = next((c for c in ("ev_code", "idMvt") if c in df.columns), None)
    id_source = df[id_col].astype(str) if id_col else pd.Series(np.nan, index=df.index)
    out = pd.DataFrame({"annee": annees, "x": xs, "y": ys, "epsg": epsg, "bassin": bassin,
                        "id_source": id_source})

    # 4) Exclusion des événements d'un bassin non traité (ex. Sainte-Engrâce / Licq)
    exclus = pd.Series(False, index=df.index)
    for col in ("nom_left", "nom_shp", "vallee"):
        if col in df.columns:
            txt = (df[col].astype(str).str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
                   .str.lower().str.replace(r"[^a-z]", "", regex=True))
            for mot in P5_BASSINS_EXCLUS:
                exclus |= txt.str.contains(mot, na=False)
    if exclus.any():
        print(f"  {int(exclus.sum())} événements d'un bassin non traité exclus dans {chemin_csv.name}.")
    out = out[~exclus]

    out = out.dropna(subset=["annee", "x", "y"])
    out["annee"] = out["annee"].astype(int)
    out["epsg"] = out["epsg"].astype(int)
    return out


def _lister_csv(chemins):
    """Fichiers .csv des dossiers (ou fichiers) indiqués."""
    fichiers = []
    for p in chemins:
        p = Path(p)
        if p.is_file() and p.suffix.lower() == ".csv":
            fichiers.append(p)
        elif p.is_dir():
            fichiers.extend(sorted(p.rglob("*.csv")))
        else:
            print(f"Attention : {p} introuvable, ignoré.")
    return fichiers


def charger_evenements():
    """Concatène tous les événements des dossiers 64 et ONF (format différent, même sortie)."""
    morceaux = []
    for f in _lister_csv(P5_DOSSIERS_CSV):
        try:
            ev = _lire_csv_mouvements(f)
        except ValueError as e:
            print(f"Fichier ignoré : {e}")
            continue
        ev["source"] = f.parent.name + "/" + f.name
        print(f"  {f.name} : {len(ev)} événements")
        morceaux.append(ev)
    if not morceaux:
        raise RuntimeError(f"Aucun événement lu dans {P5_DOSSIERS_CSV}.")
    ev = pd.concat(morceaux, ignore_index=True)
    # Un même événement (même identifiant) lu dans plusieurs fichiers/dossiers n'est compté qu'une fois
    doublons = ev["id_source"].notna() & ev.duplicated(subset=["id_source"], keep="first")
    if doublons.any():
        print(f"  {int(doublons.sum())} événements en double (même identifiant dans plusieurs fichiers) supprimés.")
        ev = ev[~doublons]
    ev = ev[(ev["annee"] >= ANNEE_DEBUT) & (ev["annee"] <= ANNEE_FIN)].reset_index(drop=True)
    ev["id_evt"] = ev.index
    return ev


def moyenne_locale(arr_ndvi, r, c, demi):
    """Moyenne du NDVI dans la fenêtre centrée sur (r, c), NaN / NoData ignorés."""
    h, w = arr_ndvi.shape
    r0, c0 = max(r - demi, 0), max(c - demi, 0)
    r1, c1 = min(r + demi + 1, h), min(c + demi + 1, w)
    valeurs = arr_ndvi[r0:r1, c0:c1]
    valeurs = valeurs[np.isfinite(valeurs)]
    return float(valeurs.mean()) if valeurs.size else np.nan


def _ndvi_aux_evenements(chemin_tif, ev):
    """NDVI moyen (fenêtre locale) à la position de chaque événement, pour un .tif."""
    resultat = np.full(len(ev), np.nan)
    with rasterio.open(chemin_tif) as src:
        crs = src.crs if src.crs is not None else CRS.from_epsg(P5_EPSG_DEFAUT_NDVI)
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan
        transform_tif, (h, w) = src.transform, src.shape

    demi = P5_TAILLE_FENETRE // 2
    for epsg, groupe in ev.groupby("epsg"):
        xs = [float(v) for v in groupe["x"]]
        ys = [float(v) for v in groupe["y"]]
        if CRS.from_epsg(int(epsg)) != crs:
            xs, ys = warp_transform(CRS.from_epsg(int(epsg)), crs, xs, ys)
        # Calcul direct (ligne, colonne) : ni rasterio.transform.rowcol ni l'inverse
        # d'Affine (~), qui plantent selon les versions (bug des propriétés en cache).
        ta, tb, tc, td, te, tf = (float(v) for v in tuple(transform_tif)[:6])
        det = ta * te - tb * td
        if det == 0:
            raise ValueError(f"Transformation du raster non inversible : {chemin_tif}")
        for i, x, y in zip(groupe.index, xs, ys):
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            col_f = (te * (x - tc) - tb * (y - tf)) / det
            row_f = (-td * (x - tc) + ta * (y - tf)) / det
            r, c = int(np.floor(row_f)), int(np.floor(col_f))
            if 0 <= r < h and 0 <= c < w:
                resultat[ev.index.get_loc(i)] = moyenne_locale(arr, r, c, demi)
    return resultat


def _tracer_ndvi_par_lieu(lieux, ndvi, annees, ev, chemin_png=None):
    """
    Un graphique par bassin (Ossau, Mauléon), dans une même figure : une courbe de NDVI par
    localisation (pixel touché + alentour proche) en fonction du temps, avec un point sur la
    courbe pour CHAQUE événement de cette localisation (à l'année de l'événement).
    """
    bassins = [b for b in P5_NOMS_BASSINS.values() if (lieux["bassin"] == b).any()]
    fig, axes = plt.subplots(len(bassins), 1, figsize=(12, 5 * len(bassins)), sharex=True, squeeze=False)
    annees_arr = np.array(annees, dtype=float)
    for ax, bassin in zip(axes[:, 0], bassins):
        idx_lieux = lieux.index[lieux["bassin"] == bassin]
        for k, i in enumerate(idx_lieux):
            couleur = plt.cm.tab20(k % 20)
            serie = ndvi[i]
            ok = np.isfinite(serie)
            if ok.sum() == 0:
                continue
            ax.plot(annees_arr[ok], serie[ok], "-", lw=0.8, alpha=0.6, color=couleur)
            # un point par événement de cette localisation (léger décalage si plusieurs la même année)
            evts = ev[ev["id_lieu"] == lieux.loc[i, "id_lieu"]].sort_values("annee")
            deja = {}
            for a in evts["annee"]:
                n = deja.get(a, 0)
                deja[a] = n + 1
                y_evt = float(np.interp(a, annees_arr[ok], serie[ok]))
                ax.scatter([a + 0.15 * n], [y_evt], s=22, color=couleur, edgecolor="k",
                           linewidth=0.5, zorder=3)
        n_evt = int((ev["bassin"] == bassin).sum())
        ax.set_title(f"{bassin} : {len(idx_lieux)} localisations, {n_evt} événements "
                     f"(une courbe par localisation, un point par événement)")
        ax.set_ylabel(f"NDVI (pixel + alentour, fenêtre {P5_TAILLE_FENETRE}x{P5_TAILLE_FENETRE})")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Année")
    fig.tight_layout()
    if chemin_png:
        fig.savefig(chemin_png, dpi=200)
    if P5_AFFICHER_FIGURES:
        plt.show()
    plt.close(fig)


def programme5_ndvi_evenements():
    # Plusieurs .tif possibles par année (ex. un pour Ossau, un pour Mauléon) : tous sont gardés
    fichiers_par_annee = {}
    for f in sorted(P5_DOSSIER_TIF.glob("*.tif")):
        annee = extraire_annee(f.name)
        if annee is not None:
            fichiers_par_annee.setdefault(annee, []).append(f)
    if not fichiers_par_annee:
        raise RuntimeError(f"Aucun .tif de {ANNEE_DEBUT} à {ANNEE_FIN} trouvé dans {P5_DOSSIER_TIF}.")
    annees = sorted(fichiers_par_annee)
    print(f"{sum(len(v) for v in fichiers_par_annee.values())} fichiers .tif NDVI, "
          f"{max(len(v) for v in fichiers_par_annee.values())} par année au maximum.")

    print("Lecture des événements (dossiers 64 et ONF réunis)...")
    ev = charger_evenements()
    # Seuls les bassins traités (Ossau, Mauléon) sont conservés
    ev = ev[ev["bassin"].isin(P5_NOMS_BASSINS.values())].reset_index(drop=True)

    # Une localisation = une courbe ; ses événements (tous dossiers confondus) sont ses points
    lieux = ev[["bassin", "x", "y", "epsg"]].drop_duplicates().reset_index(drop=True)
    lieux["id_lieu"] = lieux.index
    ev = ev.merge(lieux, on=["bassin", "x", "y", "epsg"], how="left")
    print(f"{len(ev)} événements sur {len(lieux)} localisations : "
          f"{ev.groupby('bassin').size().to_dict()}")

    ndvi = np.full((len(lieux), len(annees)), np.nan)
    for j, annee in enumerate(annees):
        print(f"NDVI {annee}...")
        # Chaque .tif de l'année renseigne les localisations qu'il couvre et que les précédents
        # ne couvraient pas (le raster d'Ossau ne couvre pas Mauléon, et inversement).
        col = np.full(len(lieux), np.nan)
        for f in fichiers_par_annee[annee]:
            manquants = lieux[np.isnan(col)]
            if manquants.empty:
                break
            valeurs = _ndvi_aux_evenements(f, manquants)
            col[manquants.index] = valeurs
        ndvi[:, j] = col

    for b in P5_NOMS_BASSINS.values():
        m = (lieux["bassin"] == b).to_numpy()
        if m.any() and not np.isfinite(ndvi[m]).any():
            print(f"ATTENTION : aucune valeur NDVI pour {b} ({int(m.sum())} localisations) : "
                  f"les .tif de {P5_DOSSIER_TIF} ne couvrent pas ce bassin ou sont dans un autre CRS.")

    P5_DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    table = pd.concat([lieux, pd.DataFrame(ndvi, columns=[f"ndvi_{a}" for a in annees])], axis=1)
    table.insert(5, "n_evenements", ev.groupby("id_lieu").size().reindex(lieux["id_lieu"]).to_numpy())
    table.to_csv(P5_DOSSIER_SORTIE / "ndvi_par_localisation.csv", sep=";", decimal=",",
                 index=False, encoding="utf-8-sig")
    ev[["id_lieu", "id_source", "bassin", "annee", "x", "y", "epsg", "source"]].to_csv(
        P5_DOSSIER_SORTIE / "evenements_retenus.csv", sep=";", decimal=",",
        index=False, encoding="utf-8-sig")
    print(f"Résultats enregistrés dans {P5_DOSSIER_SORTIE}")

    _tracer_ndvi_par_lieu(lieux, ndvi, annees, ev, P5_DOSSIER_SORTIE / "ndvi_evenements_par_localisation.png")
    return table



# 7. EXÉCUTION À LA SUITE

if __name__ == "__main__":
    if EXECUTER[1]:
        sorties_p1 = programme1_separer_zones()
    if EXECUTER[2]:
        tableaux = programme2_graphiques()
    if EXECUTER[3]:
        cartes_changement, transitions_detaillees = programme3_cartes_changement()
    if EXECUTER[4]:
        matrices_confusion = programme4_matrice_confusion()
    if EXECUTER[5]:
        table_ndvi_evenements = programme5_ndvi_evenements()