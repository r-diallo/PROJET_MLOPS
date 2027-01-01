"""Repérer les appels présents à la fois dans bank-full et dans bank-additional."""
import logging
from difflib import SequenceMatcher

import pandas as pd

logger = logging.getLogger(__name__)

MOIS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
PREMIERE_ANNEE = 2008


def calculer_periode(df: pd.DataFrame) -> pd.Series:
    """
    Retrouver l'année et le mois de chaque appel (ex : 200805).

    L'année n'est pas dans les fichiers, mais les lignes sont triées par date
    (de mai 2008 à novembre 2010) : quand le mois recule, on change d'année.

    Parameters
    ----------
    df : pd.DataFrame
        Données brutes, dans l'ordre du fichier.

    Returns
    -------
    pd.Series
        La période au format AAAAMM.
    """
    numero_mois = df["month"].map(MOIS.index) + 1
    annee = PREMIERE_ANNEE + (numero_mois.diff() < 0).cumsum()
    return annee * 100 + numero_mois


def trouver_appels_communs(df_full: pd.DataFrame, df_add: pd.DataFrame) -> pd.DataFrame:
    """
    Associer les lignes des deux fichiers qui correspondent au même appel.

    Pour chaque mois, on aligne les deux suites (duration, campaign) dans l'ordre des
    fichiers. C'est un minimum : si l'ordre change dans un mois, des appels sont manqués.

    Parameters
    ----------
    df_full : pd.DataFrame
        Données brutes bank-full.
    df_add : pd.DataFrame
        Données brutes bank-additional.

    Returns
    -------
    pd.DataFrame
        Une ligne par appel commun, avec les colonnes index_full et index_add.
    """
    periode_full = calculer_periode(df_full)
    periode_add = calculer_periode(df_add)
    paires = []
    for periode in sorted(set(periode_full) & set(periode_add)):
        full = df_full[periode_full == periode]
        add = df_add[periode_add == periode]
        alignement = SequenceMatcher(
            None,
            list(zip(full["duration"], full["campaign"])),
            list(zip(add["duration"], add["campaign"])),
            autojunk=False,
        )
        for bloc in alignement.get_matching_blocks():
            for i in range(bloc.size):
                paires.append((full.index[bloc.a + i], add.index[bloc.b + i]))
    logger.info("%s appels communs trouvés sur %s", len(paires), len(df_add))
    return pd.DataFrame(paires, columns=["index_full", "index_add"])
