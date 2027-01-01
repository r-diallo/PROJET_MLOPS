"""Chargement, nettoyage et mise au même format de bank-full et bank-additional."""
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Variables utilisées quand on travaille seulement sur bank-full
VARIABLES_COMPLET = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "campaign", "pdays", "previous", "poutcome", "deja_contacte",
]

# Variables qui existent dans les deux fichiers après harmonisation
VARIABLES_COMMUN = [
    "age", "job", "marital", "education", "housing", "loan",
    "contact", "month", "campaign", "poutcome", "deja_contacte",
]

# bank-additional détaille plus les diplômes que bank-full
EDUCATION = {
    "illiterate": "primary", "basic.4y": "primary", "basic.6y": "primary",
    "basic.9y": "secondary", "high.school": "secondary", "professional.course": "secondary",
    "university.degree": "tertiary",
}


def charger_donnees(chemin: str) -> pd.DataFrame:
    """
    Lire un fichier Bank Marketing (séparateur point-virgule).

    Parameters
    ----------
    chemin : str
        Chemin du fichier csv.

    Returns
    -------
    pd.DataFrame
        Les données brutes.
    """
    df = pd.read_csv(chemin, sep=";")
    logger.info("%s : %s lignes, %s colonnes", chemin, *df.shape)
    return df


def nettoyer_bank_full(df: pd.DataFrame) -> pd.DataFrame:
    """
    Appliquer à bank-full les règles de nettoyage décidées dans notebooks/mlops.ipynb.

    On enlève le client avec 275 contacts précédents (erreur probable) et on code
    pdays = -1 (jamais contacté) avec une variable binaire deja_contacte.

    Parameters
    ----------
    df : pd.DataFrame
        Données brutes bank-full.

    Returns
    -------
    pd.DataFrame
        Données nettoyées, avec l'index d'origine.
    """
    return (
        df[df["previous"] != 275]
        .assign(
            deja_contacte=lambda d: (d["pdays"] != -1).astype(int),
            pdays=lambda d: d["pdays"].replace(-1, 0),
        )
    )


def harmoniser(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mettre un des deux fichiers au format commun.

    Les deux fichiers ne codent pas les choses de la même façon :
    - education : 7 niveaux dans bank-additional, 3 dans bank-full ;
    - contact : « unknown » dans bank-full correspond à « telephone » dans bank-additional ;
    - poutcome : « unknown » / « other » dans bank-full, « nonexistent » dans bank-additional.

    duration est exclue, car on ne la connaît qu'après l'appel.

    Parameters
    ----------
    df : pd.DataFrame
        Données brutes d'un des deux fichiers.

    Returns
    -------
    pd.DataFrame
        Les colonnes de VARIABLES_COMMUN, avec l'index d'origine.
    """
    resultat = df.assign(
        education=df["education"].replace(EDUCATION),
        contact=df["contact"].replace("unknown", "telephone"),
        poutcome=df["poutcome"].replace(
            {"unknown": "aucun", "other": "aucun", "nonexistent": "aucun"}
        ),
    )
    resultat["deja_contacte"] = (resultat["poutcome"] != "aucun").astype(int)
    return resultat[VARIABLES_COMMUN]


def preparer(df: pd.DataFrame, variables: str) -> pd.DataFrame:
    """
    Construire les variables explicatives de bank-full.

    Parameters
    ----------
    df : pd.DataFrame
        Données brutes bank-full.
    variables : str
        « complet » (toutes les variables) ou « commun » (celles des deux fichiers).

    Returns
    -------
    pd.DataFrame
        Les variables explicatives.
    """
    df_clean = nettoyer_bank_full(df)
    if variables == "complet":
        return df_clean[VARIABLES_COMPLET]
    return harmoniser(df_clean)


def coder_cible(df: pd.DataFrame) -> pd.Series:
    """
    Transformer y (yes/no) en 1/0.

    Parameters
    ----------
    df : pd.DataFrame
        Données contenant la colonne y.

    Returns
    -------
    pd.Series
        1 si le client a souscrit, 0 sinon.
    """
    return (df["y"] == "yes").astype(int)
