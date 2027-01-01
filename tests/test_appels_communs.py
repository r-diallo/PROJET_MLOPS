import pandas as pd

from src.data.appels_communs import calculer_periode, trouver_appels_communs


def test_calculer_periode_change_d_annee():
    df = pd.DataFrame({"month": ["nov", "dec", "jan", "mar"]})
    assert calculer_periode(df).tolist() == [200811, 200812, 200901, 200903]


def test_trouver_appels_communs():
    full = pd.DataFrame({"month": "may", "duration": [261, 151, 76, 92], "campaign": 1})
    add = pd.DataFrame({"month": "may", "duration": [261, 149, 76, 92], "campaign": 1})
    paires = trouver_appels_communs(full, add)
    assert paires["index_full"].tolist() == [0, 2, 3]
    assert paires["index_add"].tolist() == [0, 2, 3]


def test_pas_d_appel_commun_si_le_mois_est_different():
    full = pd.DataFrame({"month": ["may"], "duration": [261], "campaign": [1]})
    add = pd.DataFrame({"month": ["jun"], "duration": [261], "campaign": [1]})
    assert trouver_appels_communs(full, add).empty
