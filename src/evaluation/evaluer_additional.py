"""Job : test final du modèle sur bank-additional.

Il faut d'abord lancer : python -m src.models.train_gradient_boosting --variables commun
Puis : python -m src.evaluation.evaluer_additional
"""
import logging

import click
import joblib
import mlflow
import pandas as pd
from sklearn.base import clone

from src.data.appels_communs import calculer_periode, trouver_appels_communs
from src.data.harmonisation import charger_donnees, coder_cible, harmoniser, nettoyer_bank_full
from src.evaluation.metriques import calculer_metriques

logger = logging.getLogger(__name__)


def evaluer_par_groupe(
    df_full: pd.DataFrame, df_add: pd.DataFrame, sauvegarde: dict
) -> pd.DataFrame:
    """
    Évaluer le modèle sur bank-additional, avec et sans les appels déjà vus.

    Parameters
    ----------
    df_full : pd.DataFrame
        Données brutes bank-full.
    df_add : pd.DataFrame
        Données brutes bank-additional.
    sauvegarde : dict
        Contenu du fichier enregistré par train_gradient_boosting.

    Returns
    -------
    pd.DataFrame
        Une ligne de métriques par groupe d'appels.
    """
    communs = trouver_appels_communs(df_full, df_add)
    vus = communs["index_full"].isin(sauvegarde["index_train"])
    index_vus = communs.loc[vus, "index_add"]
    groupes = {
        "tout bank-additional": df_add.index,
        "appels vus a l'entrainement": index_vus,
        "appels communs non vus": communs.loc[~vus, "index_add"],
        "sans les appels vus": df_add.index.difference(index_vus),
    }
    lignes = []
    for nom, index in groupes.items():
        probas = sauvegarde["modele"].predict_proba(harmoniser(df_add.loc[index]))[:, 1]
        metriques = calculer_metriques(coder_cible(df_add.loc[index]), probas, sauvegarde["seuil"])
        lignes.append({"groupe": nom, "n": len(index), **metriques})
    return pd.DataFrame(lignes)


def evaluer_dans_le_temps(
    df_full: pd.DataFrame, df_add: pd.DataFrame, sauvegarde: dict, date_coupure: int
) -> pd.DataFrame:
    """
    Entraîner sur le passé (bank-full) et tester sur le futur (bank-additional).

    Un appel ne peut pas être des deux côtés de la date, donc aucun appel n'est partagé.
    Les paramètres et le seuil restent ceux du modèle enregistré.

    Parameters
    ----------
    df_full : pd.DataFrame
        Données brutes bank-full.
    df_add : pd.DataFrame
        Données brutes bank-additional.
    sauvegarde : dict
        Contenu du fichier enregistré par train_gradient_boosting.
    date_coupure : int
        Premier mois du test, au format AAAAMM.

    Returns
    -------
    pd.DataFrame
        Une ligne de métriques.
    """
    passe = nettoyer_bank_full(df_full[calculer_periode(df_full) < date_coupure])
    futur = df_add[calculer_periode(df_add) >= date_coupure]
    modele = clone(sauvegarde["modele"]).fit(harmoniser(passe), coder_cible(passe))
    probas = modele.predict_proba(harmoniser(futur))[:, 1]
    metriques = calculer_metriques(coder_cible(futur), probas, sauvegarde["seuil"])
    return pd.DataFrame([{"groupe": f"passe -> futur ({date_coupure})", "n": len(futur), **metriques}])


@click.command(help="Test final sur bank-additional.")
@click.option("--full", default="data/raw/bank-full.csv", help="Fichier bank-full.")
@click.option("--additional", default="data/raw/bank-additional-full.csv",
              help="Fichier bank-additional.")
@click.option("--modele", default="models/gradient_boosting_commun.joblib",
              help="Modèle entraîné avec --variables commun.")
@click.option("--date-coupure", default=200906, help="Début du test dans le temps (AAAAMM).")
@click.option("--sortie", default="docs/resultats_test_final.csv", help="Tableau des résultats.")
def main(full: str, additional: str, modele: str, date_coupure: int, sortie: str) -> None:
    """Lancer le test final et enregistrer les résultats."""
    df_full = charger_donnees(full)
    df_add = charger_donnees(additional).drop_duplicates()
    sauvegarde = joblib.load(modele)

    resultats = pd.concat([
        evaluer_par_groupe(df_full, df_add, sauvegarde),
        evaluer_dans_le_temps(df_full, df_add, sauvegarde, date_coupure),
    ])
    resultats.to_csv(sortie, index=False)

    mlflow.set_experiment("bank_marketing")
    for ligne in resultats.to_dict("records"):
        with mlflow.start_run(run_name=f"test_final - {ligne.pop('groupe')}"):
            mlflow.log_metrics(ligne)
    logger.info("Résultats du test final :\n%s", resultats.to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
