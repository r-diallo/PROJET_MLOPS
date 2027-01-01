import numpy as np
import pandas as pd

from src.evaluation.metriques import calculer_metriques, choisir_seuil
from src.models.train_gradient_boosting import creer_pipeline


def test_metriques_modele_parfait():
    y = pd.Series([0, 0, 0, 0, 1])
    probas = np.array([0.1, 0.2, 0.1, 0.3, 0.9])
    metriques = calculer_metriques(y, probas, seuil=0.5)
    assert metriques["roc_auc"] == 1
    assert metriques["f1"] == 1
    assert metriques["lift_top20"] == 5


def test_choisir_seuil_separe_les_classes():
    assert choisir_seuil(pd.Series([0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.9])) == 0.6


def test_pipeline_accepte_une_modalite_inconnue():
    X = pd.DataFrame({"job": ["admin.", "student"] * 30, "age": range(60)})
    modele = creer_pipeline(X).fit(X, [0, 1] * 30)
    nouveau = pd.DataFrame({"job": ["metier_inconnu"], "age": [30]})
    assert modele.predict_proba(nouveau).shape == (1, 2)
