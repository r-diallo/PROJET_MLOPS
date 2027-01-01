# Partie Hassana : Gradient Boosting et test final

## Installer
```bash
pip install -r requirements.txt
```
Les fichiers `bank-full.csv` et `bank-additional-full.csv` doivent être dans `data/raw/`.

## Lancer les jobs (depuis la racine du projet)
```bash
# 1. Modèle avec toutes les variables de bank-full (à comparer avec les autres modèles)
python -m src.models.train_gradient_boosting --variables complet

# 2. Modèle avec les variables communes aux deux fichiers
python -m src.models.train_gradient_boosting --variables commun

# 3. Test final sur bank-additional (utilise le modèle de l'étape 2)
python -m src.evaluation.evaluer_additional

# Voir les expériences dans MLflow, puis lancer les tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
python -m pytest
```

## Fichiers
| Fichier | Rôle |
|---|---|
| `src/data/harmonisation.py` | charger, nettoyer (règles de `mlops.ipynb`), mettre les deux fichiers au même format |
| `src/data/appels_communs.py` | retrouver les appels présents dans les deux fichiers |
| `src/models/train_gradient_boosting.py` | job d'entraînement |
| `src/evaluation/metriques.py` | métriques et choix du seuil, utilisables pour les trois modèles |
| `src/evaluation/evaluer_additional.py` | job de test final |
| `notebooks/hassana_modelisation.ipynb` | analyse et commentaires |

## Résultats
Jeu de test de bank-full (20 %) :

| Modèle | ROC-AUC | PR-AUC | F1 | Précision | Rappel | Lift top 20 % |
|---|---|---|---|---|---|---|
| Gradient Boosting, toutes les variables | 0,806 | 0,466 | 0,497 | 0,462 | 0,539 | 3,19 |
| Gradient Boosting, variables communes | 0,787 | 0,432 | 0,470 | 0,448 | 0,494 | 2,98 |

Test final (détail dans `resultats_test_final.csv`) :

| Groupe | Appels | ROC-AUC |
|---|---|---|
| Tout bank-additional | 41 176 | 0,759 |
| Appels vus à l'entraînement | 22 149 | 0,792 |
| Appels communs non vus | 5 504 | 0,791 |
| Sans les appels vus | 19 027 | 0,715 |
| Entraînement avant juin 2009, test après | 4 962 | 0,605 |

## À savoir
- Au moins 67 % des lignes de bank-additional sont des appels déjà présents dans bank-full. Ce n'est donc pas un jeu de test indépendant.
- `duration` n'est pas utilisée, car on ne la connaît qu'après l'appel.
