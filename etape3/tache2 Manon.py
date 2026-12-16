# programme 3 de cartes de changement 
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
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
#Matrice de confusion
##

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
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
import rasterio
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
