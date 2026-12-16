#thais


# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import calendar
import os
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.errors import WindowError
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.ops import transform as transformer_geometrie


# ---------------------------------------------------------------------------
# Paramètres des catalogues
# ---------------------------------------------------------------------------

# Un seul endroit où sont décrits les satellites (adresse, collection, bandes).
# Les noms de bandes sont ceux du sujet.
CATALOGUES = {
    "landsat": {
        "url": "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        "collection": "landsat-c2-l2",
        "bandes_spectrales": ["red", "green", "nir08"],
        "bande_qualite": "qa_pixel",
    },
    "sentinel2": {
        "url": "https://earth-search.aws.element84.com/v1/search",
        "collection": "sentinel-2-l2a",
        "bandes_spectrales": ["red", "green", "nir"],
        "bande_qualite": "scl",
    },
}

# Service de signature des liens Planetary Computer (Landsat seulement).
URL_SIGNATURE = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"

DELAI_REQUETE_S = 60   # temps maximal d'attente d'une réponse (secondes)
PAGES_MAX = 50         # garde-fou contre une boucle de pages sans fin


def _verifier_satellite(satellite: str) -> None:
    """Lève une erreur si le satellite n'est pas géré."""
    if satellite not in CATALOGUES:
        raise ValueError("Satellite attendu : landsat ou sentinel2.")


# ---------------------------------------------------------------------------
# 1. Préparation : bassins, emprises, périodes
# ---------------------------------------------------------------------------

def lire_bassins(chemin_contour: str,
                 noms: list[str] | None = None) -> gpd.GeoDataFrame:
    """Lit le fichier des contours de bassins.

    Parameters
    ----------
    chemin_contour : str
        Chemin du shapefile des bassins (colonne nom obligatoire). Le fichier
        est reprojeté en Lambert 93 (EPSG:2154) s'il ne l'est pas.
    noms : list[str] ou None
        Noms des bassins à garder (ex. ["Ossau_Oloron", "Saison_Mauleon"]).
        None garde tous les bassins du fichier.

    Returns
    -------
    bassins : gpd.GeoDataFrame
        Une ligne par bassin, colonnes nom (str) et geometry (polygone,
        Lambert 93).
    """
    bassins = gpd.read_file(chemin_contour)

    if bassins.empty:
        raise ValueError("Le fichier des bassins est vide.")

    if "nom" not in bassins.columns:
        raise ValueError("Le fichier doit contenir une colonne nom.")

    if bassins.crs is None:
        raise ValueError("Le fichier ne possède pas de système de coordonnées.")

    bassins = bassins.to_crs("EPSG:2154")
    bassins = bassins[["nom", "geometry"]].copy()

    if noms is not None:
        bassins = bassins[bassins["nom"].isin(noms)].copy()
        if bassins.empty:
            raise ValueError(f"Aucun des bassins demandés n'existe : {noms}")

    if bassins.geometry.is_empty.any():
        raise ValueError("Le fichier contient une géométrie vide.")

    return bassins


def bassins_bbox(bassins: gpd.GeoDataFrame) -> list[float]:
    """Calcule l'emprise englobant tous les bassins, dans le format des catalogues.

    La fonction reprojette les polygones de Lambert 93 (mètres) vers
    EPSG:4326 (degrés) avant de calculer l'emprise.

    Parameters
    ----------
    bassins : gpd.GeoDataFrame
        Polygones des bassins (Lambert 93, EPSG:2154), issus de `lire_bassins`.

    Returns
    -------
    bbox : list[float]
        Rectangle qui encadre les bassins, [ouest, sud, est, nord] en degrés
        (EPSG:4326).
    """
    if bassins.empty:
        raise ValueError("Aucun bassin fourni.")

    bassins_4326 = bassins.to_crs("EPSG:4326")
    xmin, ymin, xmax, ymax = bassins_4326.total_bounds

    return [float(xmin), float(ymin), float(xmax), float(ymax)]


def emprise_bassin(bassins: gpd.GeoDataFrame,
                   nom: str) -> tuple[float, float, float, float]:
    """Donne l'emprise d'un seul bassin, pour lire une fenêtre dans une image.

    Parameters
    ----------
    bassins : gpd.GeoDataFrame
        Polygones des bassins (Lambert 93), issus de `lire_bassins`.
    nom : str
        Nom du bassin, valeur de la colonne `nom`.

    Returns
    -------
    emprise_l93 : tuple[float, float, float, float]
        (xmin, ymin, xmax, ymax) en Lambert 93 (m).
    """
    selection = bassins[bassins["nom"] == nom]

    if selection.empty:
        raise ValueError(f"Bassin introuvable : {nom}")

    xmin, ymin, xmax, ymax = selection.geometry.iloc[0].bounds

    return (float(xmin), float(ymin), float(xmax), float(ymax))


def construire_periodes(annees: list[int], mois_debut: int,
                        mois_fin: int) -> list[tuple[str, str]]:
    """Construit l'intervalle de dates à interroger pour chaque année.

    Parameters
    ----------
    annees : list[int]
        Années étudiées, une période par année
        (ex. list(range(1984, 2025)) pour 1984 à 2024 inclus).
    mois_debut : int
        Premier mois de la période, de 1 à 12 (ex. 5 pour mai).
    mois_fin : int
        Dernier mois de la période, de 1 à 12 (ex. 9 pour septembre).

    Returns
    -------
    periodes : list[tuple[str, str]]
        Couples (date_debut, date_fin) au format "AAAA-MM-JJ", dans l'ordre
        de `annees`. date_debut est le 1er jour de `mois_debut`, date_fin le
        dernier jour de `mois_fin`.
    """
    if not 1 <= mois_debut <= 12:
        raise ValueError("mois_debut doit être compris entre 1 et 12.")

    if not 1 <= mois_fin <= 12:
        raise ValueError("mois_fin doit être compris entre 1 et 12.")

    periodes = []

    for annee in annees:
        dernier_jour = calendar.monthrange(annee, mois_fin)[1]

        debut = date(annee, mois_debut, 1)
        fin = date(annee, mois_fin, dernier_jour)

        periodes.append((debut.isoformat(), fin.isoformat()))

    return periodes


# ---------------------------------------------------------------------------
# 2. Recherche dans le catalogue (requests uniquement)
# ---------------------------------------------------------------------------

def lire_toutes_les_pages(url_recherche: str, requete: dict) -> list[dict]:
    """Envoie une requête STAC et suit les liens "next" jusqu'à la dernière page.

    Parameters
    ----------
    url_recherche : str
        Adresse /search du catalogue.
    requete : dict
        Corps JSON de la requête (collections, bbox, datetime, limit).

    Returns
    -------
    features : list[dict]
        Toutes les images renvoyées, pages réunies (entrées STAC brutes).
    """
    features = []
    url = url_recherche
    methode = "POST"
    corps = dict(requete)

    for _ in range(PAGES_MAX):
        if methode == "POST":
            reponse = requests.post(url, json=corps, timeout=DELAI_REQUETE_S)
        else:
            reponse = requests.get(url, timeout=DELAI_REQUETE_S)
        reponse.raise_for_status()
        contenu = reponse.json()

        features.extend(contenu.get("features", []))

        # Page suivante : lien dont "rel" vaut "next" (absent à la dernière).
        suivant = next(
            (lien for lien in contenu.get("links", [])
             if lien.get("rel") == "next"),
            None,
        )
        if suivant is None:
            return features

        url = suivant.get("href", url)
        methode = suivant.get("method", "GET").upper()
        if methode == "POST":
            corps_suivant = suivant.get("body", {})
            if suivant.get("merge"):
                corps = {**corps, **corps_suivant}
            elif corps_suivant:
                corps = corps_suivant

    raise RuntimeError(
        f"Plus de {PAGES_MAX} pages de résultats : requête trop large."
    )


def rechercher_images(periodes: list[tuple[str, str]], bbox: list[float],
                      satellite: str, seuil_nuages_pct: float,
                      limit: int = 100) -> list[dict]:
    """Interroge le catalogue STAC du satellite et renvoie les images candidates.

    Le seuil porte sur la couverture nuageuse annoncée de la scène entière
    (métadonnée du catalogue) : il est volontairement large, le tri fin se
    fait ensuite sur les pixels du bassin. Il est appliqué sur les résultats
    reçus, donc une image sans couverture nuageuse annoncée est écartée. Les
    résultats sont lus page par page (`limit` images par page) jusqu'à
    épuisement : aucune image n'est perdue.

    Parameters
    ----------
    periodes : list[tuple[str, str]]
        Couples (date_debut, date_fin) au format "AAAA-MM-JJ", un par année.
    bbox : list[float]
        Emprise [ouest, sud, est, nord] en degrés (EPSG:4326), issue de
        `bassins_bbox`.
    satellite : str
        "landsat" (Planetary Computer) ou "sentinel2" (Earth Search).
    seuil_nuages_pct : float
        Couverture nuageuse maximale de la scène (%), de 0 à 100.
    limit : int
        Nombre d'images demandées par page au catalogue (ex. 100).

    Returns
    -------
    images : list[dict]
        Une entrée par image candidate. Clés : id (str), date ("AAAA-MM-JJ"),
        annee (int), satellite (str), pct_nuages_annonce (float, %),
        liens_bandes (dict : nom de bande -> lien non signé).
    """
    _verifier_satellite(satellite)

    catalogue = CATALOGUES[satellite]
    noms_bandes = catalogue["bandes_spectrales"] + [catalogue["bande_qualite"]]
    images = []

    for debut, fin in periodes:
        requete = {
            "collections": [catalogue["collection"]],
            "bbox": bbox,
            "datetime": f"{debut}T00:00:00Z/{fin}T23:59:59Z",
            "limit": limit,
        }

        for item in lire_toutes_les_pages(catalogue["url"], requete):
            proprietes = item.get("properties", {})

            nuages = proprietes.get("eo:cloud_cover")
            if nuages is None or nuages > seuil_nuages_pct:
                continue

            horodatage = (proprietes.get("datetime")
                          or proprietes.get("start_datetime"))
            if horodatage is None:
                continue
            date_image = horodatage[:10]

            liens = {
                nom: item["assets"][nom]["href"]
                for nom in noms_bandes
                if nom in item.get("assets", {})
            }

            images.append({
                "id": item["id"],
                "date": date_image,
                "annee": int(date_image[:4]),
                "satellite": satellite,
                "pct_nuages_annonce": float(nuages),
                "liens_bandes": liens,
            })

    return images


# ---------------------------------------------------------------------------
# 3. Lecture des bandes sur la zone d'un bassin
# ---------------------------------------------------------------------------

    """Signe un lien Planetary Computer pour pouvoir lire le fichier.

    Réservée à Landsat : les fichiers Sentinel-2 d'Earth Search sont publics
    (voir `lien_lisible`). Le lien signé expire : à demander juste avant la
    lecture, pas au moment de la recherche.

    Parameters
    ----------
    lien : str
        Lien d'origine non signé d'une bande Landsat.

    Returns
    -------
    lien_signe : str
        Lien signé, lisible par rasterio.
    """
import time

_CACHE_SIGNATURES: dict[str, str] = {}


def lien_signe(lien: str, max_tentatives: int = 8) -> str:
    if lien in _CACHE_SIGNATURES:
        return _CACHE_SIGNATURES[lien]

    for tentative in range(max_tentatives):
        reponse = requests.get(
            URL_SIGNATURE, params={"href": lien}, timeout=DELAI_REQUETE_S
        )
        if reponse.status_code == 429:
            attente = min(30.0, 2.0*(2**tentative))  # 1s, 2s, 4s, 8s...
            print(f"Limite 429 atteinte, pause de {attente : .0f} s...")
            time.sleep(attente)
            continue

        reponse.raise_for_status()
        signe = reponse.json()["href"]
        _CACHE_SIGNATURES[lien] = signe
        time.sleep(0.3)  # petite respiration entre deux signatures
        return signe

    reponse.raise_for_status()


def lien_lisible(lien: str, satellite: str) -> str:
    """Renvoie un lien que rasterio peut ouvrir, selon le satellite.

    Parameters
    ----------
    lien : str
        Lien d'une bande, tel que donné par le catalogue.
    satellite : str
        "landsat" (lien à signer) ou "sentinel2" (lien public).

    Returns
    -------
    lien_pret : str
        Lien signé pour Landsat, lien inchangé pour Sentinel-2.
    """
    _verifier_satellite(satellite)

    if satellite == "landsat":
        return lien_signe(lien)

    return lien


def lire_bande_fenetre(lien: str,
                       emprise_l93: tuple[float, float, float, float]
                       ) -> tuple[np.ndarray, dict]:
    """Lit une bande sur l'emprise d'un bassin, sans télécharger la scène entière.

    L'emprise est reprojetée de Lambert 93 vers le système de l'image (UTM),
    puis seule la fenêtre correspondante est lue. Si la scène ne couvre
    qu'une partie de l'emprise, seule la partie commune est lue et le
    géoréférencement du résultat reste correct.

    Parameters
    ----------
    lien : str
        Lien lisible de la bande (signé si Landsat).
    emprise_l93 : tuple[float, float, float, float]
        Emprise d'un seul bassin (xmin, ymin, xmax, ymax) en Lambert 93 (m),
        issue de `emprise_bassin`.

    Returns
    -------
    bande : np.ndarray
        Valeurs brutes de la bande sur la fenêtre, forme (lignes, colonnes),
        dans la projection d'origine de l'image. Le type entier d'origine est
        conservé.
    profil : dict
        Métadonnées rasterio (crs, transform, nodata, dtype) nécessaires pour
        réécrire la fenêtre en GeoTIFF.
    """
    with rasterio.open(lien) as src:
        emprise_image = transform_bounds(
            "EPSG:2154", src.crs, *emprise_l93, densify_pts=21
        )

        fenetre = from_bounds(*emprise_image, src.transform)
        fenetre = fenetre.round_offsets().round_lengths()

        # On ne garde que la partie de la fenêtre qui est dans l'image : sinon
        # rasterio renvoie un tableau tronqué alors que le décalage de la
        # fenêtre, lui, n'est pas corrigé (résultat décalé de plusieurs pixels).
        try:
            fenetre = fenetre.intersection(Window(0, 0, src.width, src.height))
        except WindowError as erreur:
            raise ValueError("L'image ne couvre pas l'emprise demandée.") \
                from erreur
        fenetre = fenetre.round_offsets().round_lengths()

        if fenetre.width < 1 or fenetre.height < 1:
            raise ValueError("L'image ne couvre pas l'emprise demandée.")

        bande = src.read(1, window=fenetre)
        transform_fenetre = src.window_transform(fenetre)

        profil = src.profile.copy()
        profil.update({
            "height": bande.shape[0],
            "width": bande.shape[1],
            "transform": transform_fenetre,
            "count": 1,
        })

    return bande, profil


def lire_bandes_image(image: dict,
                      emprise_l93: tuple[float, float, float, float],
                      satellite: str,
                      noms_bandes: list[str]) -> tuple[dict[str, np.ndarray], dict]:
    """Lit plusieurs bandes d'une image sur l'emprise d'un bassin.

    Parameters
    ----------
    image : dict
        Entrée issue de `rechercher_images` (clé liens_bandes).
    emprise_l93 : tuple[float, float, float, float]
        Emprise du bassin (xmin, ymin, xmax, ymax) en Lambert 93 (m).
    satellite : str
        "landsat" (liens à signer) ou "sentinel2".
    noms_bandes : list[str]
        Bandes à lire. Landsat : red, green, nir08, qa_pixel.
        Sentinel-2 : red, green, nir, scl.

    Returns
    -------
    bandes : dict[str, np.ndarray]
        Une clé par bande demandée, valeurs brutes, toutes de même forme
        (lignes, colonnes).
    profil : dict
        Métadonnées rasterio (crs, transform, nodata) communes aux bandes.
    """
    bandes = {}
    profil = None

    for nom in noms_bandes:
        if nom not in image["liens_bandes"]:
            raise KeyError(f"Bande absente : {nom}")

        lien = lien_lisible(image["liens_bandes"][nom], satellite)
        tableau, profil_bande = lire_bande_fenetre(lien, emprise_l93)

        if profil is None:
            profil = profil_bande
        elif tableau.shape != bandes[noms_bandes[0]].shape:
            raise ValueError(
                "Les bandes n'ont pas la même résolution ou emprise."
            )

        bandes[nom] = tableau

    return bandes, profil


# ---------------------------------------------------------------------------
# 4. Masque des pixels inutilisables et critères de choix
# ---------------------------------------------------------------------------

def creer_masque_inutilisable(qualite: np.ndarray, satellite: str) -> np.ndarray:
    """Marque les pixels inutilisables (nuages, ombres, neige, vides).

    Parameters
    ----------
    qualite : np.ndarray
        Bande de qualité en entiers (qa_pixel ou scl), forme (lignes, colonnes).
        Ne jamais la rééchantillonner par interpolation.
    satellite : str
        "landsat" (lecture des bits de qa_pixel) ou "sentinel2" (classes scl).

    Returns
    -------
    masque : np.ndarray
        Booléens, True = pixel inutilisable, même forme que `qualite`.
    """
    _verifier_satellite(satellite)

    if satellite == "landsat":
        # Bits de QA_PIXEL : 0 remplissage, 1 nuage dilaté, 2 cirrus,
        # 3 nuage, 4 ombre de nuage, 5 neige.
        bits_invalides = [0, 1, 2, 3, 4, 5]

        masque = np.zeros(qualite.shape, dtype=bool)
        for bit in bits_invalides:
            masque |= (qualite & (1 << bit)) != 0

        return masque

    # Classes de SCL inutilisables : 0 vide, 1 saturé, 3 ombre, 8 à 10 nuages,
    # 11 neige ou glace.
    classes_invalides = [0, 1, 3, 8, 9, 10, 11]
    return np.isin(qualite, classes_invalides)


def creer_masque_bassin(forme: tuple[int, int], profil: dict,
                        polygone_l93: object) -> np.ndarray:
    """Marque les pixels situés dans le polygone d'un bassin.

    Le polygone (Lambert 93) est reprojeté dans le système de l'image
    (`profil["crs"]`) avant d'être rasterisé sur la grille de la fenêtre.

    Parameters
    ----------
    forme : tuple[int, int]
        Forme (lignes, colonnes) de la fenêtre lue.
    profil : dict
        Métadonnées rasterio de la fenêtre (crs, transform).
    polygone_l93 : shapely.geometry.Polygon
        Polygone du bassin en Lambert 93 (m).

    Returns
    -------
    masque_bassin : np.ndarray
        Booléens, True = pixel dans le bassin, forme `forme`.
    """
    transformateur = Transformer.from_crs(
        "EPSG:2154", profil["crs"], always_xy=True
    )
    polygone_image = transformer_geometrie(
        transformateur.transform, polygone_l93
    )

    return rasterize(
        [(polygone_image, 1)],
        out_shape=forme,
        transform=profil["transform"],
        fill=0,
        dtype="uint8",
    ).astype(bool)


def calculer_pct_degages(masque_inutilisable: np.ndarray,
                         masque_bassin: np.ndarray) -> float:
    """Calcule le pourcentage de pixels utilisables dans un bassin.

    Seuls les pixels du bassin sont comptés (ceux du rectangle autour du
    bassin sont ignorés).

    Parameters
    ----------
    masque_inutilisable : np.ndarray
        Booléens, True = pixel inutilisable, issus de `creer_masque_inutilisable`.
    masque_bassin : np.ndarray
        Booléens, True = pixel dans le bassin, même forme.

    Returns
    -------
    pct_degages : float
        Part des pixels du bassin qui sont utilisables (%), de 0 à 100.
    """
    pixels_bassin = masque_bassin.sum()

    if pixels_bassin == 0:
        return 0.0

    pixels_utilisables = (masque_bassin & ~masque_inutilisable).sum()

    return float(100 * pixels_utilisables / pixels_bassin)


def evaluer_image(image: dict, bassins: gpd.GeoDataFrame,
                  satellite: str) -> dict:
    """Calcule les critères de choix d'une image candidate, bassin par bassin.

    Seule la bande de qualité est lue, sur l'emprise de chaque bassin : les
    autres bandes ne sont téléchargées que pour les images retenues. Si la
    scène ne couvre qu'une partie d'un bassin, la partie manquante compte
    comme inutilisable.

    Parameters
    ----------
    image : dict
        Entrée issue de `rechercher_images`.
    bassins : gpd.GeoDataFrame
        Polygones des bassins (Lambert 93), issus de `lire_bassins`.
    satellite : str
        "landsat" ou "sentinel2".

    Returns
    -------
    criteres : dict
        Clés : id, date, annee, satellite, pct_nuages_annonce (%),
        pct_degages_<nom du bassin> (%) pour chaque bassin,
        pct_degages_min (%, plus petite valeur parmi les bassins).
    """
    _verifier_satellite(satellite)
    nom_qualite = CATALOGUES[satellite]["bande_qualite"]

    criteres = {
        "id": image["id"],
        "date": image["date"],
        "annee": image["annee"],
        "satellite": satellite,
        "pct_nuages_annonce": image["pct_nuages_annonce"],
    }

    valeurs = []

    for _, bassin in bassins.iterrows():
        nom = str(bassin["nom"])

        bandes, profil = lire_bandes_image(
            image=image,
            emprise_l93=emprise_bassin(bassins, nom),
            satellite=satellite,
            noms_bandes=[nom_qualite],
        )
        qualite = bandes[nom_qualite]

        masque_inutilisable = creer_masque_inutilisable(qualite, satellite)
        masque_bassin = creer_masque_bassin(
            forme=qualite.shape,
            profil=profil,
            polygone_l93=bassin.geometry,
        )

        pct = calculer_pct_degages(masque_inutilisable, masque_bassin)

        # Part du bassin couverte par la scène : si l'image s'arrête au milieu
        # du bassin, les pixels absents ne sont pas dans la fenêtre lue et
        # `pct` les ignorerait. Tolérance de 2 % pour l'erreur de rasterisation.
        surface_pixel_m2 = (abs(profil["transform"].a)
                            * abs(profil["transform"].e))
        pixels_attendus = bassin.geometry.area / surface_pixel_m2
        part_couverte = min(1.0, masque_bassin.sum() / pixels_attendus)
        if part_couverte < 0.98:
            pct = pct * part_couverte

        criteres[f"pct_degages_{nom}"] = pct
        valeurs.append(pct)

    criteres["pct_degages_min"] = min(valeurs) if valeurs else 0.0

    return criteres


def evaluer_toutes_images(images: list[dict], bassins: gpd.GeoDataFrame,
                          satellite: str) -> pd.DataFrame:
    """Applique `evaluer_image` à toutes les images candidates.

    Une image qui ne peut pas être évaluée (lecture impossible, scène qui ne
    couvre pas un bassin) est ignorée et signalée par un message.

    Parameters
    ----------
    images : list[dict]
        Images issues de `rechercher_images`.
    bassins : gpd.GeoDataFrame
        Polygones des bassins (Lambert 93).
    satellite : str
        "landsat" ou "sentinel2".

    Returns
    -------
    tableau_criteres : pd.DataFrame
        Une ligne par image évaluée, une colonne par clé de `evaluer_image`.
    """
    resultats = []

    for image in images:
        try:
            resultats.append(evaluer_image(image, bassins, satellite))
        except Exception as erreur:
            print(f"Image ignorée {image.get('id', '')} : {erreur}")

    return pd.DataFrame(resultats)


# ---------------------------------------------------------------------------
# 5. Sélection d'une image par année
# ---------------------------------------------------------------------------

def selectionner_meilleures_images(tableau_criteres: pd.DataFrame,
                                   annees: list[int],
                                   pct_degages_min: float) -> pd.DataFrame:
    """Retient la meilleure image de chaque année et justifie le choix.

    Le classement se fait par année sur pct_degages_min (le bassin le moins
    bien couvert), puis, en cas d'égalité, sur la couverture nuageuse
    annoncée la plus faible. Si aucune image de l'année n'atteint le seuil,
    la moins mauvaise est gardée et signalée par sous_seuil = True. Une année
    sans aucune image garde sa ligne, avec un identifiant vide.

    Parameters
    ----------
    tableau_criteres : pd.DataFrame
        Une ligne par image candidate, issue de `evaluer_toutes_images`.
    annees : list[int]
        Années attendues (ex. list(range(1984, 2025))).
    pct_degages_min : float
        Pourcentage minimal de pixels dégagés exigé sur chaque bassin (%).

    Returns
    -------
    selection : pd.DataFrame
        Exactement une ligne par année de `annees`. Colonnes : id, date,
        annee, satellite, pct_nuages_annonce, pct_degages_min,
        pct_degages_<bassin>, sous_seuil (bool), justification (str).
    """
    selection = []

    colonnes_bassins = [
        colonne
        for colonne in tableau_criteres.columns
        if colonne.startswith("pct_degages_") and colonne != "pct_degages_min"
    ]

    colonnes_base = ["id", "date", "annee", "satellite",
                     "pct_nuages_annonce", "pct_degages_min"]

    for annee in annees:
        lignes = tableau_criteres[tableau_criteres["annee"] == annee].copy()

        if lignes.empty:
            ligne = {
                "id": "",
                "date": "",
                "annee": annee,
                "satellite": "",
                "pct_nuages_annonce": None,
                "pct_degages_min": None,
                "sous_seuil": True,
                "justification": "aucune image disponible",
            }
            for colonne in colonnes_bassins:
                ligne[colonne] = None

            selection.append(ligne)
            continue

        admissibles = lignes[lignes["pct_degages_min"] >= pct_degages_min]
        candidates = admissibles if not admissibles.empty else lignes

        meilleure = candidates.sort_values(
            by=["pct_degages_min", "pct_nuages_annonce"],
            ascending=[False, True],
        ).iloc[0]

        sous_seuil = meilleure["pct_degages_min"] < pct_degages_min
        pct_meilleure = float(meilleure["pct_degages_min"])

        # Pas de point-virgule dans le texte : c'est le séparateur du CSV.
        if sous_seuil:
            justification = (
                f"sous le seuil de {pct_degages_min:.0f} % : meilleure des "
                f"{len(lignes)} candidates, {pct_meilleure:.1f} % dégagés "
                f"sur le bassin le moins couvert"
            )
        else:
            justification = (
                f"meilleure des {len(lignes)} candidates : "
                f"{pct_meilleure:.1f} % dégagés sur le bassin le moins "
                f"couvert (seuil {pct_degages_min:.0f} %)"
            )

        ligne = {colonne: meilleure.get(colonne, None)
                 for colonne in colonnes_base + colonnes_bassins}
        ligne["sous_seuil"] = bool(sous_seuil)
        ligne["justification"] = justification

        selection.append(ligne)

    colonnes = colonnes_base + colonnes_bassins + ["sous_seuil", "justification"]

    return pd.DataFrame(selection)[colonnes]


# ---------------------------------------------------------------------------
# 6. Sorties : GeoTIFF et CSV
# ---------------------------------------------------------------------------

def ecrire_geotiff(tableau: np.ndarray, profil: dict,
                   chemin_sortie: str) -> None:
    """Écrit un tableau géoréférencé en GeoTIFF (1 bande en 2D ou N bandes en 3D)."""
    dossier = os.path.dirname(chemin_sortie)
    if dossier:
        os.makedirs(dossier, exist_ok=True)

    if tableau.ndim == 2:
        donnees = tableau[np.newaxis, :, :]
    elif tableau.ndim == 3:
        donnees = tableau
    else:
        raise ValueError("Le tableau doit être en 2D ou 3D.")

    nb_bandes, hauteur, largeur = donnees.shape
    profil_sortie = dict(profil)

    for cle in ("blockxsize", "blockysize", "tiled", "interleave"):
        profil_sortie.pop(cle, None)

    profil_sortie.update(
        driver="GTiff",
        count=nb_bandes,
        height=hauteur,
        width=largeur,
        dtype=str(donnees.dtype),
        compress="deflate",
    )

    with rasterio.open(chemin_sortie, "w", **profil_sortie) as sortie:
        sortie.write(donnees)


def exporter_images_retenues(selection: pd.DataFrame, images: list[dict],
                             bassins: gpd.GeoDataFrame, satellite: str,
                             dossier_sortie: str) -> None:
    """Écrit, pour chaque image retenue et chaque bassin, les bandes et le masque.

    Pour chaque année : lit les bandes red, green et nir (nir08 pour Landsat)
    ainsi que la bande de qualité, découpe sur le polygone du bassin (pixels
    hors bassin mis à nodata), puis écrit trois GeoTIFF de bandes et un
    masque. Nommage : {annee}_{bassin}_{bande}.tif et
    {annee}_{bassin}_masque.tif. Le masque est en float32 : 1.0 = pixel
    utilisable, NaN = pixel inutilisable (nuage, ombre, neige, vide) ou hors
    bassin. Les bandes gardent leurs valeurs brutes (pas de facteur d'échelle)
    et la projection d'origine de l'image. Une année sans image est sautée.

    Parameters
    ----------
    selection : pd.DataFrame
        Une image par année, issue de `selectionner_meilleures_images`.
    images : list[dict]
        Images issues de `rechercher_images` (pour retrouver les liens).
    bassins : gpd.GeoDataFrame
        Polygones des bassins (Lambert 93).
    satellite : str
        "landsat" ou "sentinel2".
    dossier_sortie : str
        Dossier où écrire les fichiers.

    Returns
    -------
    None
        Les fichiers sont écrits sur le disque.
    """
    _verifier_satellite(satellite)

    images_par_id = {image["id"]: image for image in images}
    nom_qualite = CATALOGUES[satellite]["bande_qualite"]
    noms_a_ecrire = CATALOGUES[satellite]["bandes_spectrales"]
    noms_a_lire = noms_a_ecrire + [nom_qualite]

    for _, ligne in selection.iterrows():
        identifiant = ligne["id"]

        # Année sans image : rien à écrire.
        if pd.isna(identifiant) or identifiant == "":
            continue

        annee = int(ligne["annee"])
        image = images_par_id[identifiant]

        for _, bassin in bassins.iterrows():
            nom = str(bassin["nom"])

            try:
                bandes, profil = lire_bandes_image(
                    image=image,
                    emprise_l93=emprise_bassin(bassins, nom),
                    satellite=satellite,
                    noms_bandes=noms_a_lire,
                )
            except Exception as erreur:
                print(f"Année {annee}, bassin {nom} ignoré : {erreur}")
                continue

            qualite = bandes[nom_qualite]
            masque_inutilisable = creer_masque_inutilisable(qualite, satellite)
            masque_bassin = creer_masque_bassin(
                forme=qualite.shape,
                profil=profil,
                polygone_l93=bassin.geometry,
            )

            # Bandes : valeurs brutes, pixels hors bassin mis à nodata.
            nodata = profil.get("nodata")
            if nodata is None:
                nodata = 0
            profil_bande = {**profil, "nodata": nodata}

            for nom_bande in noms_a_ecrire:
                bande = bandes[nom_bande]
                bande_decoupee = np.where(
                    masque_bassin, bande, nodata
                ).astype(bande.dtype)

                ecrire_geotiff(
                    bande_decoupee,
                    profil_bande,
                    os.path.join(dossier_sortie,
                                 f"{annee}_{nom}_{nom_bande}.tif"),
                )

            # Masque : 1.0 = utilisable, NaN = inutilisable ou hors bassin.
            masque_export = np.where(
                masque_inutilisable | ~masque_bassin, np.nan, 1.0
            ).astype("float32")
            profil_masque = {**profil, "nodata": np.nan}

            ecrire_geotiff(
                masque_export,
                profil_masque,
                os.path.join(dossier_sortie, f"{annee}_{nom}_masque.tif"),
            )


def exporter_tableau_images(selection: pd.DataFrame,
                            chemin_sortie: str) -> None:
    """Écrit le tableau des images retenues en CSV.

    Format : séparateur ";", décimale ".", encodage UTF-8, ligne d'en-tête,
    dates au format AAAA-MM-JJ, pourcentages à 2 décimales, valeur manquante
    = cellule vide, une ligne par année (triées par année).

    Parameters
    ----------
    selection : pd.DataFrame
        Tableau issu de `selectionner_meilleures_images`.
    chemin_sortie : str
        Chemin du fichier .csv à créer. Le dossier est créé s'il manque.

    Returns
    -------
    None
        Le fichier est écrit sur le disque.
    """
    dossier = os.path.dirname(chemin_sortie)
    if dossier:
        os.makedirs(dossier, exist_ok=True)

    tableau = selection.sort_values("annee").copy()

    # Un point-virgule dans le texte casserait les colonnes du CSV.
    if "justification" in tableau.columns:
        tableau["justification"] = (
            tableau["justification"].astype(str).str.replace(";", ",",
                                                             regex=False)
        )

    tableau.to_csv(
        chemin_sortie,
        sep=";",
        decimal=".",
        encoding="utf-8",
        index=False,
        na_rep="",
        float_format="%.2f",
    )


# ---------------------------------------------------------------------------
# 7. Chef d'orchestre
# ---------------------------------------------------------------------------

def executer_pipeline(chemin_contour: str, dossier_sortie: str,
                      annees: list[int], mois_debut: int, mois_fin: int,
                      satellite: str, seuil_nuages_pct: float,
                      pct_degages_min: float,
                      noms_bassins: list[str] | None = None) -> pd.DataFrame:
    """Enchaîne toutes les étapes du sous-groupe 1.

    Lit les bassins, cherche les images candidates, évalue leurs pixels
    dégagés sur chaque bassin, retient une image par année, puis écrit les
    GeoTIFF et le CSV (images_retenues.csv) remis au sous-groupe 2.

    Parameters
    ----------
    chemin_contour : str
        Chemin du shapefile des bassins.
    dossier_sortie : str
        Dossier où écrire les GeoTIFF et le CSV.
    annees : list[int]
        Années étudiées (ex. list(range(1984, 2025))).
    mois_debut : int
        Premier mois de la période de recherche (1 à 12).
    mois_fin : int
        Dernier mois de la période de recherche (1 à 12).
    satellite : str
        "landsat" ou "sentinel2".
    seuil_nuages_pct : float
        Couverture nuageuse maximale de la scène (%).
    pct_degages_min : float
        Pourcentage minimal de pixels dégagés exigé sur chaque bassin (%).
    noms_bassins : list[str] ou None
        Bassins à traiter (ex. ["Ossau_Oloron", "Saison_Mauleon"]). None
        traite tous les bassins du fichier, y compris le sous-bassin
        facultatif de Sainte-Engrâce.

    Returns
    -------
    selection : pd.DataFrame
        Tableau des images retenues, une ligne par année.
    """
    # 1. Préparation
    bassins = lire_bassins(chemin_contour, noms_bassins)
    bbox = bassins_bbox(bassins)
    periodes = construire_periodes(annees, mois_debut, mois_fin)

    # 2. Recherche des images candidates
    images = rechercher_images(periodes, bbox, satellite, seuil_nuages_pct)
    if not images:
        raise ValueError("Aucune image trouvée : élargir la période, "
                         "le seuil de nuages ou vérifier la bbox.")

    # 3. Évaluation (bande de qualité seulement) puis choix d'une image
    #    par année
    tableau_criteres = evaluer_toutes_images(images, bassins, satellite)
    if tableau_criteres.empty:
        raise ValueError("Aucune image n'a pu être évaluée.")

    selection = selectionner_meilleures_images(
        tableau_criteres, annees, pct_degages_min
    )

    # 4. Sorties : GeoTIFF des images retenues, puis CSV
    exporter_images_retenues(
        selection, images, bassins, satellite, dossier_sortie
    )
    exporter_tableau_images(
        selection, os.path.join(dossier_sortie, "images_retenues.csv")
    )

    return selection


# ---------------------------------------------------------------------------
# Essai du programme : ne s'exécute que si on lance CE fichier directement
# (bouton Run / F5 dans Spyder), pas quand un autre fichier l'importe.
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    # ===================== À REMPLIR ======================================
    # Chemin du shapefile des bassins (dossier partagé du projet). Utiliser
    # des "/" même sous Windows.
    CHEMIN_CONTOUR = "bassins_versants.shp"
    DOSSIER_SORTIE = "sorties_test"          # créé s'il n'existe pas
    NOMS_BASSINS = ["Ossau_Oloron", "Saison_Mauleon"]
    SATELLITE = "landsat"
    MOIS_DEBUT, MOIS_FIN = 5, 9              # mai à septembre
    SEUIL_NUAGES_PCT = 70.0                  # nuages max de la scène (%)
    PCT_DEGAGES_MIN = 80.0                   # pixels dégagés min par bassin (%)

    # Années : d'abord UNE seule, puis [1990, 2000, 2010], puis toutes.
    ANNEES = [1990]
    # ANNEES = list(range(1984, 2025))

    # Étape jusqu'où aller (1 à 6). Commencer à 1, lancer, vérifier, puis
    # passer à 2, etc. Si une étape plante, l'erreur est dans cette étape.
    DERNIERE_ETAPE = 6
    # ======================================================================

    if DERNIERE_ETAPE >= 1:
        print("=== Étape 1 : bassins et périodes (sans internet) ===")
        bassins = lire_bassins(CHEMIN_CONTOUR, NOMS_BASSINS)
        print(bassins)
        bbox = bassins_bbox(bassins)
        print("bbox [ouest, sud, est, nord] en degrés :", bbox)
        periodes = construire_periodes(ANNEES, MOIS_DEBUT, MOIS_FIN)
        print(periodes)

    if DERNIERE_ETAPE >= 2:
        print("=== Étape 2 : recherche dans le catalogue ===")
        images = rechercher_images(periodes, bbox, SATELLITE, SEUIL_NUAGES_PCT)
        print(len(images), "images candidates")
        for image in images[:5]:
            print(image["id"], image["date"], image["pct_nuages_annonce"])

    if DERNIERE_ETAPE >= 3:
        print("=== Étape 3 : lecture d'une bande sur un bassin ===")
        image = images[0]
        emprise = emprise_bassin(bassins, NOMS_BASSINS[0])
        lien = lien_lisible(image["liens_bandes"]["red"], SATELLITE)
        bande, profil = lire_bande_fenetre(lien, emprise)
        print("forme :", bande.shape, "| type :", bande.dtype,
              "| min/max :", bande.min(), bande.max())
        print("CRS :", profil["crs"], "| nodata :", profil["nodata"])

    if DERNIERE_ETAPE >= 4:
        print("=== Étape 4 : évaluation d'une image ===")
        print(evaluer_image(image, bassins, SATELLITE))

    if DERNIERE_ETAPE >= 5:
        print("=== Étape 5 : pipeline complet ===")
        selection = executer_pipeline(
            chemin_contour=CHEMIN_CONTOUR,
            dossier_sortie=DOSSIER_SORTIE,
            annees=ANNEES,
            mois_debut=MOIS_DEBUT,
            mois_fin=MOIS_FIN,
            satellite=SATELLITE,
            seuil_nuages_pct=SEUIL_NUAGES_PCT,
            pct_degages_min=PCT_DEGAGES_MIN,
            noms_bassins=NOMS_BASSINS,
        )
        print(selection[["id", "annee", "pct_degages_min", "justification"]])

    if DERNIERE_ETAPE >= 6:
        print("=== Étape 6 : contrôle visuel de la première année ===")
        import matplotlib.pyplot as plt

        annee, nom = ANNEES[0], NOMS_BASSINS[0]
        with rasterio.open(f"{DOSSIER_SORTIE}/{annee}_{nom}_red.tif") as f:
            rouge = f.read(1)
        with rasterio.open(f"{DOSSIER_SORTIE}/{annee}_{nom}_masque.tif") as f:
            masque = f.read(1)

        figure, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(rouge, cmap="gray")
        axes[0].set_title(f"Bande rouge {annee} - {nom}")
        axes[1].imshow(masque, cmap="viridis")
        axes[1].set_title("Masque (1 = utilisable, vide = NaN)")
        plt.show()


