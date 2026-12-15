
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
