import pandas as pd

from src.data.harmonisation import VARIABLES_COMMUN, coder_cible, harmoniser, nettoyer_bank_full


def ligne(**valeurs):
    base = {
        "age": 40, "job": "admin.", "marital": "single", "education": "tertiary",
        "housing": "no", "loan": "no", "contact": "cellular", "month": "may",
        "campaign": 1, "pdays": -1, "previous": 0, "poutcome": "unknown", "y": "no",
    }
    return {**base, **valeurs}


def test_nettoyer_enleve_la_valeur_aberrante_et_code_pdays():
    df = pd.DataFrame([ligne(), ligne(previous=275), ligne(pdays=90, previous=2)])
    resultat = nettoyer_bank_full(df)
    assert resultat.index.tolist() == [0, 2]
    assert resultat["deja_contacte"].tolist() == [0, 1]
    assert resultat["pdays"].tolist() == [0, 90]


def test_harmoniser_donne_le_meme_resultat_pour_les_deux_fichiers():
    full = pd.DataFrame([ligne(contact="unknown")])
    add = pd.DataFrame([ligne(contact="telephone", education="university.degree",
                              poutcome="nonexistent", pdays=999)])
    pd.testing.assert_frame_equal(harmoniser(full), harmoniser(add))


def test_harmoniser_enleve_duration():
    df = pd.DataFrame([ligne(duration=300)])
    assert harmoniser(df).columns.tolist() == VARIABLES_COMMUN
    assert "duration" not in VARIABLES_COMMUN


def test_coder_cible():
    assert coder_cible(pd.DataFrame({"y": ["yes", "no"]})).tolist() == [1, 0]
