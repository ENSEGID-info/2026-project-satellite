#Lyla
 
# =============================================================================
# VERSION SIMPLIFIÉE : seules les lignes réellement utilisées avec les fichiers du sous-groupe 1 sont gardées.
#
# Ce que fait ce programme, en résumé :
#   1. il lit une image Landsat d'une vallée à une date (réflectance, c'est-à-dire déjà en grandeur physique) ;
#   2. il lit le masque qui indique quels pixels sont utilisables (pas de nuage, ni de neige, ni d'ombre) ;
#   3. il recale tout sur une grille commune en Lambert 93 ;
#   4. il calcule le NDVI (végétation) et le NDWI (eau) ;
#   5. il classe chaque pixel : eau, roche et sol nu, végétation rase, forêt ;
#   6. il enregistre les cartes (GeoTIFF), les histogrammes (PNG) et un tableau récapitulatif (CSV).
#
# Fichiers attendus dans le dossier (quatre fichiers par année et bassin) :
#   <AAAA>_<nom_bassin_versant>_red.tif    : bande rouge
#   <AAAA>_<nom_bassin_versant>_green.tif  : bande verte
#   <AAAA>_<nom_bassin_versant>_nir.tif    : proche infrarouge
#   <AAAA>_<nom_bassin_versant>_masque.tif : masque (1 = pixel utilisable, autre = inutilisable)
# Le satellite doit être indiqué manuellement dans SATELLITE en bas du script.
# =============================================================================

import re                                    # re : expressions régulières, pour chercher des motifs dans les noms de fichiers
from pathlib import Path                     # Path : manipuler des chemins de fichiers proprement

import numpy as np                           # numpy : calcul sur des tableaux de nombres (nos images)
import pandas as pd                          # pandas : tableaux (le bilan) et dates
import matplotlib                            # matplotlib : bibliothèque de graphiques (on règle son mode juste dessous)
matplotlib.use("Agg")                        # mode "Agg" : dessine dans des fichiers sans ouvrir de fenêtre (pas d'affichage à l'écran)
import matplotlib.pyplot as plt              # pyplot : les fonctions pour tracer (histogrammes)
import rasterio                              # rasterio : lire et écrire des images géographiques (GeoTIFF)
import geopandas as gpd                      # geopandas : lire des contours géographiques (les bassins)
from rasterio.features import rasterize      # rasterize : transforme des polygones en tableau de pixels (1 dedans, 0 dehors)
from rasterio.transform import from_origin   # from_origin : décrit la position d'une grille (coin haut-gauche + taille d'un pixel)
from rasterio.warp import reproject, Resampling, transform_bounds   # reproject : recaler une image ; Resampling : méthode ; transform_bounds : changer de projection l'emprise d'une image
from skimage.filters import threshold_multiotsu   # threshold_multiotsu : trouve des seuils automatiquement dans un histogramme

CRS_CIBLE = "EPSG:2154"                      # système de coordonnées de sortie : Lambert 93 (EPSG:2154), en mètres
NODATA = np.nan                              # UN SEUL nodata pour tout le programme (NDVI, NDWI, classes) : NaN (= case vide) ; "nodata" veut dire "pas de donnée"

# mots recherchés dans les descriptions du format "réflectance"
MOTS_BANDES = {                              # on repère chaque bande par un mot contenu dans sa description
    "red": ("rouge", "red"),                 # une bande dont la description contient "rouge" ou "red" est la bande rouge
    "green": ("vert", "green"),              # idem : "vert" ou "green" pour la bande verte
    "nir": ("pir", "nir"),                   # idem : "pir" (proche infrarouge en français) ou "nir" pour le proche infrarouge
}                                            # fin du dictionnaire

# 4 classes demandées par le sujet
GAMME_COULEURS = {                           # les seuils de classification et le nom de chaque classe
    "seuil_eau": 0.0,        # NDWI > seuil  -> eau   (au-dessus de cette valeur de NDWI, le pixel est de l'eau)
    "seuil_sol_nu": 0.25,    # NDVI < seuil  -> roche et sol nu   (en dessous de cette valeur de NDVI : sol nu)
    "seuil_foret": 0.55,     # NDVI >= seuil -> forêt   (à partir de cette valeur de NDVI : forêt)
    "noms": {1: "eau", 2: "roche et sol nu", 3: "végétation rase", 4: "forêt"},          # nom de chaque classe (1 eau, 2 sol nu, 3 rase, 4 forêt)
}                                            # fin du dictionnaire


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


def deduire_identifiant(nom):
    """Extrait l'année et le bassin depuis AAAA_nom_bassin_versant_red."""
    m = re.fullmatch(r"((?:19|20)\d{2})_(.+)_red", nom, re.IGNORECASE)
    if m is None:
        raise ValueError(
            f"Nom de fichier inattendu : {nom!r}. "
            "Format attendu : AAAA_nom_bassin_versant_red.tif"
        )
    annee, bassin = m.groups()
    return annee, bassin


# ----------------------------------------------------------------------------
# Lecture
# ----------------------------------------------------------------------------
def numeros_bandes_reflectance(descriptions):    # trouve le numéro des bandes rouge, vert, PIR d'après leur description
    """Numéros (à partir de 1) des bandes rouge, verte, PIR d'après leurs descriptions."""
    desc = [(d or "").lower() for d in descriptions]   # descriptions en minuscules ; "(d or '')" remplace "pas de description" (None) par un texte vide
    numeros = {}                             # dictionnaire vide : on y rangera le numéro de bande de chaque rôle
    for cle, mots in MOTS_BANDES.items():    # pour chaque rôle (red, green, nir) et ses mots-clés...
        for i, d in enumerate(desc):         # ...on parcourt les descriptions des bandes (i = position, d = description)
            if any(m in d for m in mots):    # si l'un des mots-clés apparaît dans la description de cette bande...
                numeros[cle] = i + 1         # ...on retient son numéro (rasterio numérote à partir de 1, d'où le +1)
                break                        # on arrête la recherche pour ce rôle (on garde la première bande trouvée)
    manquantes = [c for c in MOTS_BANDES if c not in numeros]    # rôles pour lesquels aucune bande n'a été trouvée
    if manquantes:                           # s'il en manque au moins un
        raise ValueError(f"Bandes introuvables {manquantes} dans les descriptions {list(descriptions)}")   # erreur qui liste ce qui manque
    return numeros                           # ex. {"red": 4, "green": 3, "nir": 5}


def lire_reflectance(chemin_red):
    """Lit les trois fichiers séparés red, green et nir."""
    chemin_red = Path(chemin_red)
    annee, bassin = deduire_identifiant(chemin_red.stem)
    chemins = {
        "red": chemin_red,
        "green": chemin_red.with_name(f"{annee}_{bassin}_green.tif"),
        "nir": chemin_red.with_name(f"{annee}_{bassin}_nir.tif"),
    }
    bandes = {}
    profil_reference = None
    for cle, chemin in chemins.items():
        if not chemin.exists():
            raise FileNotFoundError(f"Fichier de bande introuvable : {chemin.name}")
        with rasterio.open(chemin) as src:
            if src.count < 1:
                raise ValueError(f"Aucune bande dans {chemin.name}")
            if profil_reference is None:
                profil_reference = (src.shape, src.transform, src.crs)
            elif (src.shape, src.transform, src.crs) != profil_reference:
                raise ValueError(
                    f"Les fichiers red, green et nir ne sont pas parfaitement alignés : {chemin.name}"
                )
            bandes[cle] = src.read(1).astype("float32")
    _, transform, crs = profil_reference
    return bandes, transform, crs


def lire_masque(chemin_masque, forme):       # lit le masque et dit, pixel par pixel, s'il est MAUVAIS
    """Masque du SG1 : 1 = utilisable, NaN (ou autre) = inutilisable. Renvoie True si MAUVAIS."""
    with rasterio.open(chemin_masque) as src:    # ouvre le fichier du masque
        m = src.read(1)                      # lit sa bande 1 dans un tableau
    if m.shape != forme:                     # le masque doit avoir exactement la même taille que l'image de réflectance
        raise ValueError(f"Masque {Path(chemin_masque).name} de taille {m.shape} au lieu de {forme}")   # sinon erreur
    return ~(m == 1)    # NaN == 1 est faux -> mauvais   ("m == 1" : True là où le pixel est utilisable ; "~" inverse : True = MAUVAIS)


# ----------------------------------------------------------------------------
# Grille commune en Lambert 93
# ----------------------------------------------------------------------------
def _grille(xmin, ymin, xmax, ymax, resolution, geometries=None):   # fabrique la grille à partir d'un rectangle (le "_" au début : fonction interne, utilisée par les deux suivantes)
    xmin = np.floor(xmin / resolution) * resolution      # bord gauche arrondi vers le bas à un multiple de la résolution (pour que les pixels soient alignés)
    ymin = np.floor(ymin / resolution) * resolution      # bord bas arrondi vers le bas
    xmax = np.ceil(xmax / resolution) * resolution       # bord droit arrondi vers le haut
    ymax = np.ceil(ymax / resolution) * resolution       # bord haut arrondi vers le haut
    largeur = int(round((xmax - xmin) / resolution))     # nombre de colonnes de pixels
    hauteur = int(round((ymax - ymin) / resolution))     # nombre de lignes de pixels
    transform = from_origin(xmin, ymax, resolution, resolution)   # "carte d'identité" de la grille : coin haut-gauche + taille d'un pixel
    if geometries is None:                   # si on n'a pas de contours de bassins...
        dans_bassin = np.ones((hauteur, largeur), dtype=bool)     # ...tous les pixels comptent comme "dans le bassin" (tableau de True)
    else:                                    # sinon, on a des contours
        dans_bassin = rasterize(             # on transforme les polygones en tableau de pixels
            geometries,                      # les polygones des bassins
            out_shape=(hauteur, largeur),    # taille du tableau produit
            transform=transform,             # où se trouve la grille sur la Terre
            fill=0,                          # valeur des pixels hors polygone
            default_value=1,                 # valeur des pixels dans un polygone
            dtype="uint8",                   # type de nombre : entier de 0 à 255
            all_touched=True,                # un pixel touché par le contour, même un peu, compte comme dedans
        ).astype(bool)                       # on convertit 0/1 en False/True
    return {"forme": (hauteur, largeur), "transform": transform, "bassin": dans_bassin}   # on renvoie la grille sous forme de dictionnaire


def construire_grille(chemin_bassins, resolution=30.0):      # grille commune d'après le fichier des contours des bassins
    bassins = gpd.read_file(chemin_bassins).to_crs(CRS_CIBLE)    # lit les contours et les convertit en Lambert 93
    xmin, ymin, xmax, ymax = bassins.total_bounds        # rectangle qui englobe tous les bassins (en mètres)
    return _grille(xmin, ymin, xmax, ymax, resolution, bassins.geometry)   # on fabrique la grille, avec les polygones pour savoir quels pixels sont dans un bassin


def construire_grille_depuis_images(chemins_tif, resolution=30.0):     # grille commune d'après les images elles-mêmes (sans fichier de bassins)
    """Utile pour tester sans fichier de bassins : grille L93 englobant toutes les images données."""
    emprises = []                            # liste où l'on rangera le rectangle de chaque image
    for chemin in chemins_tif:               # pour chaque image donnée...
        with rasterio.open(chemin) as src:   # ...on l'ouvre
            emprises.append(transform_bounds(src.crs, CRS_CIBLE, *src.bounds))   # on convertit son rectangle en Lambert 93 (le * "déplie" les 4 bornes en 4 arguments)
    xmin = min(e[0] for e in emprises)       # bord gauche le plus à gauche parmi toutes les images
    ymin = min(e[1] for e in emprises)       # bord bas le plus bas
    xmax = max(e[2] for e in emprises)       # bord droit le plus à droite
    ymax = max(e[3] for e in emprises)       # bord haut le plus haut
    return _grille(xmin, ymin, xmax, ymax, resolution)   # on fabrique la grille qui englobe toutes les images (pas de contours : tous les pixels comptent)


def nom_vallee(chemin):
    """Extrait le nom du bassin depuis AAAA_nom_bassin_versant_red."""
    try:
        _, bassin = deduire_identifiant(Path(chemin).stem)
        return bassin
    except ValueError:
        return "toutes"


def vers_grille(tableau, transform, crs, grille, methode):   # recale un tableau (une bande) sur la grille commune
    hauteur, largeur = grille["forme"]       # taille de la grille commune
    destination = np.full((hauteur, largeur), NODATA, dtype="float32")   # tableau d'arrivée, d'abord rempli de NaN
    reproject(                               # recalcule l'image sur la nouvelle grille
        source=tableau.astype("float32"),    # le tableau de départ (en nombres à virgule, pour pouvoir porter des NaN)
        destination=destination,             # le tableau à remplir
        src_transform=transform,             # position du tableau de départ sur la Terre
        src_crs=crs,                         # projection du tableau de départ
        src_nodata=NODATA,                   # valeur qui signifie "vide" au départ : NaN
        dst_transform=grille["transform"],   # position de la grille commune
        dst_crs=CRS_CIBLE,                   # projection d'arrivée : Lambert 93
        dst_nodata=NODATA,                   # valeur "vide" à l'arrivée : NaN
        resampling=methode,                  # comment calculer un pixel d'arrivée à partir des pixels de départ
    )                                        # fin de l'appel
    return destination                       # le tableau recalé


# ----------------------------------------------------------------------------
# Calculs
# ----------------------------------------------------------------------------
def indice_normalise(a, b):                  # calcule (a - b) / (a + b), forme commune du NDVI et du NDWI
    with np.errstate(divide="ignore", invalid="ignore"):     # on coupe les avertissements "division par 0" (on gère ce cas juste après)
        res = (a - b) / (a + b)              # calcul sur TOUS les pixels d'un coup
    res[~np.isfinite(res)] = np.nan          # si le résultat n'est pas un nombre normal (division par 0, NaN...), on met NaN
    return res.astype("float32")             # float32 : précision suffisante, deux fois moins lourd en mémoire


def projeter(refl, mauvais_src, transform, crs, sat, grille):      # recale les 3 bandes et le masque sur la grille commune
    """Reprojette rouge/vert/PIR et le masque sur la grille. Renvoie (4, H, W) :
    bandes 0-2 = red, green, nir ; bande 3 = 1 si inutilisable (ou hors bassin)."""
    hauteur, largeur = grille["forme"]       # taille de la grille commune
    m_reflectance = Resampling.bilinear if sat == "landsat" else Resampling.average    # méthode pour la lumière : Landsat 30 m -> 30 m : interpolation ; Sentinel-2 10 m -> 30 m : moyenne
    m_masque = Resampling.nearest if sat == "landsat" else Resampling.max              # méthode pour le masque : Landsat : pixel le plus proche ; Sentinel-2 : le plus grand (1 > 0, donc mauvais dès qu'un sous-pixel l'est)

    raster = np.full((4, hauteur, largeur), np.nan, dtype="float32")   # tableau de 4 couches (rouge, vert, nir, masque), rempli de NaN
    for i, cle in enumerate(("red", "green", "nir")):    # boucle sur les 3 bandes de lumière (i = 0, 1, 2)
        raster[i] = vers_grille(refl[cle], transform, crs, grille, m_reflectance)      # on recale la bande et on la range dans la couche i

    # hors de l'image source, vers_grille renvoie NaN, et NaN != 0 -> "mauvais" : voulu
    mauvais = vers_grille(mauvais_src, transform, crs, grille, m_masque) != 0          # masque recalé ; "!= 0" : True pour 1 (mauvais) ET pour NaN (hors image)
    raster[3] = (mauvais | ~grille["bassin"]).astype("float32")      # couche 3 : 1 si mauvais OU hors des bassins ("|" = ou, "~" = non)
    return raster                            # tableau (4, hauteur, largeur)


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


def classe_pixel(p_NDVI, p_NDWI, gamme_couleurs=GAMME_COULEURS):   # classe chaque pixel selon son NDVI et son NDWI
    """Codes : 1 eau, 2 roche et sol nu, 3 végétation rase, 4 forêt, NaN sans donnée (float32)."""
    s_eau = gamme_couleurs["seuil_eau"]      # seuil d'eau (NDWI)
    s_nu = gamme_couleurs["seuil_sol_nu"]    # seuil de sol nu (NDVI)
    s_foret = gamme_couleurs["seuil_foret"]  # seuil de forêt (NDVI)

    p_classes = np.full(p_NDVI.shape, NODATA, dtype="float32")   # au départ, tous les pixels valent NaN = sans donnée (float32 pour pouvoir porter des NaN)
    ok = np.isfinite(p_NDVI) & np.isfinite(p_NDWI)       # True là où NDVI et NDWI existent (ni NaN ni infini)

    p_classes[ok & (p_NDVI < s_nu)] = 2                  # NDVI faible : roche et sol nu
    p_classes[ok & (p_NDVI >= s_nu) & (p_NDVI < s_foret)] = 3    # NDVI moyen : végétation rase
    p_classes[ok & (p_NDVI >= s_foret)] = 4              # NDVI élevé : forêt
    p_classes[ok & (p_NDWI > s_eau)] = 1      # l'eau l'emporte   (écrit en dernier : un pixel d'eau écrase sa classe précédente)
    return p_classes                         # tableau de 1 à 4, avec NaN là où il n'y a pas de donnée


def seuils_otsu(p_NDVI, p_NDWI, seuil_eau=0.0):      # seuils trouvés automatiquement, pour justifier les nôtres
    terre = p_NDVI[np.isfinite(p_NDVI) & np.isfinite(p_NDWI) & (p_NDWI <= seuil_eau)]   # NDVI des pixels avec donnée et qui ne sont pas de l'eau
    if terre.size < 1000 or np.ptp(terre) < 1e-3:        # trop peu de pixels, ou valeurs presque identiques (ptp = max - min) : calcul peu fiable
        return (np.nan, np.nan)              # on renvoie "pas de seuil"
    try:                                     # on essaie le calcul...
        s = threshold_multiotsu(terre, classes=3)        # 3 groupes de pixels -> 2 seuils qui les séparent au mieux
        return float(s[0]), float(s[1])      # seuil bas (sol nu / rase) et seuil haut (rase / forêt)
    except ValueError:                       # ...et si l'algorithme échoue
        return (np.nan, np.nan)              # on renvoie "pas de seuil"


# ----------------------------------------------------------------------------
# Sorties
# ----------------------------------------------------------------------------
def ecrire_raster(chemin, tableau, grille):  # enregistre un tableau en GeoTIFF (float32, nodata = NaN)
    profil = {                               # "profil" = les caractéristiques du fichier à créer
        "driver": "GTiff",                   # format de fichier : GeoTIFF
        "height": tableau.shape[0],          # nombre de lignes
        "width": tableau.shape[1],           # nombre de colonnes
        "count": 1,                          # une seule bande
        "dtype": "float32",                  # type de nombre stocké : à virgule (seul type qui accepte NaN), pour le NDVI, le NDWI ET les classes
        "crs": CRS_CIBLE,                    # projection : Lambert 93
        "transform": grille["transform"],    # position de la grille sur la Terre
        "nodata": NODATA,                    # valeur qui signifie "pas de donnée" : NaN
        "compress": "deflate",               # compression sans perte pour un fichier plus petit
    }                                        # fin du profil
    with rasterio.open(chemin, "w", **profil) as dst:    # ouvre le fichier en écriture ("w")
        dst.write(tableau.astype("float32"), 1)          # écrit le tableau dans la bande n°1


def gener_histo(p_NDVI, p_NDWI, chemin="histogrammes.png", gamme_couleurs=None):   # trace les histogrammes NDVI et NDWI
    classes = np.arange(-1.0, 1.0001, 0.1)   # bornes des barres : -1, -0.9, ..., 1 (largeur 0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))      # une figure avec 2 graphiques côte à côte (axes[0] à gauche, axes[1] à droite)

    axes[0].hist(p_NDVI[np.isfinite(p_NDVI)], bins=classes, color="seagreen", edgecolor="white")   # histogramme du NDVI (sans les NaN)
    axes[0].set_xlabel("NDVI")               # légende de l'axe horizontal
    axes[0].set_ylabel("Nombre de pixels")   # légende de l'axe vertical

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

    fig.tight_layout()                       # ajuste les marges pour que rien ne se chevauche
    fig.savefig(chemin, dpi=130)             # enregistre la figure dans un fichier image
    plt.close(fig)                           # ferme la figure pour libérer la mémoire
    return chemin                            # renvoie le chemin du fichier créé


# ----------------------------------------------------------------------------
# Traitement d'une image
# ----------------------------------------------------------------------------
def traiter_image(chemin_tif, grille, gamme_couleurs, dossier_sortie, satellite=None, date=None):
    """Traite un jeu de trois bandes séparées et son masque."""
    chemin_tif = Path(chemin_tif)  # chemin du fichier _red.tif
    photo = chemin_tif.stem
    annee, vallee = deduire_identifiant(photo)

    if satellite is None:
        raise ValueError(
            "Le nom des fichiers ne contient plus le satellite. "
            "Renseigne SATELLITE = 'landsat' ou 'sentinel2' dans le bloc principal."
        )
    sat = normaliser_satellite(satellite)
    # Les noms ne contenant que l'année, on utilise le 1er janvier comme date technique.
    # L'année réelle reste celle utilisée pour nommer les résultats.
    d = pd.to_datetime(date if date else f"{annee}-01-01", utc=True).tz_localize(None)

    refl, transform, crs = lire_reflectance(chemin_tif)
    chemin_masque = chemin_tif.with_name(f"{annee}_{vallee}_masque.tif")
    if not chemin_masque.exists():
        raise FileNotFoundError(f"Masque introuvable : {chemin_masque.name}")
    mauvais_src = lire_masque(chemin_masque, refl["red"].shape)
    nom = f"{annee}_{vallee}"

    raster = projeter(refl, mauvais_src.astype("float32"), transform, crs, sat, grille)
    grille_masque = applique_masque(raster)
    p_NDVI = photo_NDVI(grille_masque)
    p_NDWI = photo_NDWI(grille_masque)
    p_classes = classe_pixel(p_NDVI, p_NDWI, gamme_couleurs)

    sortie = Path(dossier_sortie)
    (sortie / "histogrammes").mkdir(parents=True, exist_ok=True)
    ecrire_raster(sortie / f"{nom}_ndvi.tif", p_NDVI, grille)
    ecrire_raster(sortie / f"{nom}_ndwi.tif", p_NDWI, grille)
    ecrire_raster(sortie / f"{nom}_classes.tif", p_classes, grille)
    gener_histo(p_NDVI, p_NDWI, str(sortie / "histogrammes" / f"hist_{nom}.png"), gamme_couleurs)

    n_bassin = int(grille["bassin"].sum())
    n_valide = int(np.isfinite(p_classes).sum())
    bilan = {"identifiant": photo, "date": d.strftime("%Y-%m-%d"), "satellite": sat,
             "pct_pixels_utilisables": round(100 * n_valide / n_bassin, 2)}
    for code, nom_classe in gamme_couleurs["noms"].items():
        bilan[f"pct_{nom_classe}"] = round(100 * float((p_classes == code).sum()) / max(n_valide, 1), 2)
    return bilan


def lancer(chemin_tif, chemin_bassins=None, dossier_sortie="sorties", resolution=30.0,
           satellite=None, date=None):
    """Traite un dossier contenant les fichiers _red, _green, _nir et _masque."""
    chemin_tif = Path(chemin_tif)
    if not chemin_tif.exists():
        raise FileNotFoundError(
            f"Chemin introuvable : {chemin_tif}\n"
            f"Dossier de travail actuel : {Path.cwd()}\n"
            "Vérifie que le dossier de données existe et que le chemin est complet."
        )
    if chemin_tif.is_dir():
        fichiers = sorted(chemin_tif.glob("*_red.tif"))
    else:
        fichiers = [chemin_tif]
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier *_red.tif trouvé dans {chemin_tif}")

    # Vérifie les noms avant de construire les grilles.
    for fichier in fichiers:
        deduire_identifiant(fichier.stem)

    if chemin_bassins:
        grille_unique = construire_grille(chemin_bassins, resolution)
        grilles = {nom_vallee(f): grille_unique for f in fichiers}
    else:
        grilles = {}
        for v in sorted({nom_vallee(f) for f in fichiers}):
            grilles[v] = construire_grille_depuis_images(
                [f for f in fichiers if nom_vallee(f) == v], resolution
            )

    bilans = []
    for fichier in fichiers:
        try:
            bilans.append(traiter_image(
                fichier, grilles[nom_vallee(fichier)], GAMME_COULEURS,
                dossier_sortie, satellite, date
            ))
            print("OK    ", fichier.name)
        except Exception as e:
            print("ERREUR", fichier.name, ":", e)
    if bilans:
        tableau = pd.DataFrame(bilans)
        Path(dossier_sortie).mkdir(parents=True, exist_ok=True)
        tableau.to_csv(Path(dossier_sortie) / "bilan_pretraitement.csv", index=False)
        return tableau
    return pd.DataFrame()


if __name__ == "__main__":                          # vrai seulement quand on LANCE ce fichier directement (pas quand on l'importe) : le programme démarre ici
    # --- à adapter ---
    # Chemin COMPLET du dossier extrait (clic droit sur le dossier > "Copier le chemin")
    CHEMIN_TIF = r"H:\TD_info\donnees\donnees_calculees\sorties_SG1"       # dossier (ou fichier) des images du sous-groupe 1 ; le "r" devant les guillemets évite le piège des "\"
    CHEMIN_BASSINS = None                                   # ex. "bassins.gpkg" ; None = grille déduite de l'image   (None = on n'utilise pas de fichier de contours)
    DOSSIER_SORTIE = r"H:\TD_info\donnees\donnees_calculees\sorties_SG2"  # dossier où écrire les résultats ; ATTENTION : il manque le "r" devant les guillemets (comme pour CHEMIN_TIF) : à ajouter, sinon un "\t", "\n" ou "\b" dans le chemin serait mal lu
    SATELLITE = "landsat"   # obligatoire puisque le satellite ne figure plus dans les noms ; choisir "landsat" ou "sentinel2"
    DATE = None        # None = utilise le 1er janvier de l'année présente dans le nom

    pd.set_option("display.width", 250)             # pandas : largeur d'affichage des tableaux (pour qu'ils ne soient pas coupés)
    pd.set_option("display.max_columns", None)      # pandas : afficher toutes les colonnes
    bilan = lancer(CHEMIN_TIF, CHEMIN_BASSINS, DOSSIER_SORTIE, satellite=SATELLITE, date=DATE)     # lance tout le traitement
    print(bilan)                                    # affiche le tableau récapitulatif
