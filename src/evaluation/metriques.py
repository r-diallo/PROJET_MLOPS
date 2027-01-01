"""Métriques communes à tous les modèles du groupe."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)


def choisir_seuil(y_vrai: pd.Series, probas: np.ndarray) -> float:
    """
    Trouver le seuil qui donne le meilleur F1.

    À calculer sur l'entraînement (validation croisée), jamais sur le test.

    Parameters
    ----------
    y_vrai : pd.Series
        Vraies réponses (0/1).
    probas : np.ndarray
        Probabilités prédites.

    Returns
    -------
    float
        Le seuil de décision.
    """
    precision, rappel, seuils = precision_recall_curve(y_vrai, probas)
    f1 = 2 * precision * rappel / np.maximum(precision + rappel, 1e-9)
    return float(seuils[f1[:-1].argmax()])


def calculer_metriques(y_vrai: pd.Series, probas: np.ndarray, seuil: float) -> dict:
    """
    Calculer les métriques d'un modèle.

    Le lift compare le taux de oui chez les 20 % de clients les mieux notés
    au taux moyen : un lift de 3 veut dire 3 fois plus de oui qu'en appelant au hasard.

    Parameters
    ----------
    y_vrai : pd.Series
        Vraies réponses (0/1).
    probas : np.ndarray
        Probabilités prédites.
    seuil : float
        Seuil à partir duquel on prédit « yes ».

    Returns
    -------
    dict
        Les métriques, arrondies à 3 décimales.
    """
    y_vrai = np.asarray(y_vrai)
    predictions = (probas >= seuil).astype(int)
    meilleurs = np.argsort(-probas)[: max(1, int(0.2 * len(probas)))]
    resultat = {
        "taux_oui": y_vrai.mean(),
        "roc_auc": roc_auc_score(y_vrai, probas),
        "pr_auc": average_precision_score(y_vrai, probas),
        "f1": f1_score(y_vrai, predictions),
        "precision": precision_score(y_vrai, predictions, zero_division=0),
        "rappel": recall_score(y_vrai, predictions),
        "lift_top20": y_vrai[meilleurs].mean() / y_vrai.mean(),
    }
    return {nom: round(float(valeur), 3) for nom, valeur in resultat.items()}
