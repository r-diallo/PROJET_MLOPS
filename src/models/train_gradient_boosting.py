"""Job : entraîner le modèle Gradient Boosting sur bank-full.

Exemple : python -m src.models.train_gradient_boosting --variables complet
"""
import logging

import click
import joblib
import mlflow
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data.harmonisation import charger_donnees, coder_cible, preparer
from src.evaluation.metriques import calculer_metriques, choisir_seuil

logger = logging.getLogger(__name__)

GRILLE = {
    "histgradientboostingclassifier__learning_rate": [0.03, 0.05, 0.1],
    "histgradientboostingclassifier__max_leaf_nodes": [15, 31],
}


def decouper(X: pd.DataFrame, y: pd.Series) -> list:
    """
    Faire le même découpage 80/20 que dans notebooks/mlops.ipynb.

    Parameters
    ----------
    X : pd.DataFrame
        Variables explicatives.
    y : pd.Series
        Cible.

    Returns
    -------
    list
        X_train, X_test, y_train, y_test.
    """
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def creer_pipeline(X: pd.DataFrame) -> Pipeline:
    """
    Créer le pipeline : encodage des variables qualitatives puis Gradient Boosting.

    Parameters
    ----------
    X : pd.DataFrame
        Variables explicatives, pour repérer les colonnes qualitatives.

    Returns
    -------
    Pipeline
        Le pipeline non entraîné.
    """
    qualitatives = X.select_dtypes(exclude="number").columns.tolist()
    encodage = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), qualitatives),
        remainder="passthrough",
    )
    modele = HistGradientBoostingClassifier(max_iter=300, l2_regularization=1, random_state=42)
    return make_pipeline(encodage, modele)


def entrainer(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Chercher les meilleurs paramètres et le seuil par validation croisée.

    Parameters
    ----------
    X_train : pd.DataFrame
        Variables explicatives d'entraînement.
    y_train : pd.Series
        Cible d'entraînement.

    Returns
    -------
    dict
        Le modèle entraîné, son seuil, ses paramètres et son score de validation.
    """
    recherche = GridSearchCV(
        creer_pipeline(X_train), GRILLE, scoring="average_precision", cv=5, n_jobs=-1
    )
    recherche.fit(X_train, y_train)
    probas = cross_val_predict(
        recherche.best_estimator_, X_train, y_train, cv=5, method="predict_proba", n_jobs=-1
    )[:, 1]
    return {
        "modele": recherche.best_estimator_,
        "seuil": choisir_seuil(y_train, probas),
        "parametres": {cle.split("__")[1]: v for cle, v in recherche.best_params_.items()},
        "pr_auc_cv": round(float(recherche.best_score_), 3),
    }


@click.command(help="Entraîner le Gradient Boosting sur bank-full.")
@click.option("--donnees", default="data/raw/bank-full.csv", help="Fichier bank-full.")
@click.option("--variables", type=click.Choice(["complet", "commun"]), default="complet",
              help="commun = seulement les variables présentes aussi dans bank-additional.")
@click.option("--sortie", default="models", help="Dossier où enregistrer le modèle.")
def main(donnees: str, variables: str, sortie: str) -> None:
    """Lancer l'entraînement et l'évaluation sur le jeu de test."""
    df = charger_donnees(donnees)
    X = preparer(df, variables)
    y = coder_cible(df.loc[X.index])
    X_train, X_test, y_train, y_test = decouper(X, y)

    mlflow.set_experiment("bank_marketing")
    with mlflow.start_run(run_name=f"gradient_boosting_{variables}"):
        resultat = entrainer(X_train, y_train)
        probas = resultat["modele"].predict_proba(X_test)[:, 1]
        metriques = calculer_metriques(y_test, probas, resultat["seuil"])
        mlflow.log_params({**resultat["parametres"], "variables": variables,
                           "seuil": round(resultat["seuil"], 3)})
        mlflow.log_metrics({**metriques, "pr_auc_cv": resultat["pr_auc_cv"]})

        # On garde les lignes d'entraînement pour pouvoir vérifier les fuites au test final
        chemin = f"{sortie}/gradient_boosting_{variables}.joblib"
        joblib.dump({**resultat, "index_train": X_train.index}, chemin)
        mlflow.log_artifact(chemin)
    logger.info("Paramètres : %s, seuil : %.3f", resultat["parametres"], resultat["seuil"])
    logger.info("Résultats sur le test : %s", metriques)
    logger.info("Modèle enregistré dans %s", chemin)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
