# Journal des versions

Le numéro de version suit les TP : 0.N.0 à la fin du TP N. L'étiquette Git `v0.6.0` marque la première
version publiée comme paquet.

## Non publié

- Données versionnées avec DVC, expériences suivies dans MLflow, promotion du meilleur candidat.
- Explication des prédictions (SHAP), mesure du biais par groupe d'avis, deux graphiques dans la page.
- Fiche modèle : `docs/fiche-modele.md`.
- Images Docker de l'API et de la page, lancées par Compose avec MLflow en option ; `MODEL_PATH` indique le modèle.
- Assistant du cours : RAG local avec citations vérifiées, abstention, évaluation et page de questions.
- Pipeline d'entraînement Kubeflow, avec promotion ou refus signalé selon un seuil (`tp8/`).

## 0.6.0 (TP6) : le paquet

- Pour celui qui installe : une roue et une commande, `sentiment` (`--version`, `predict`, `serve`, `ui`).
  Le modèle n'est pas inclus : `SENTIMENT_MODELE` indique où il se trouve.
- Pour celui qui développe : `predict()` vit dans `sentiment_app/predict.py` et l'API l'importe sans modifier
  `sys.path`. `src/predict.py` reste pour la compatibilité.
- Pour la CI : scikit-learn est épinglé en 1.5 ; la roue est construite, installée et essayée hors du dépôt.

## 0.5.0 (TP5) : l'interface

- Page Streamlit : un avis, ou un fichier d'avis ; le client HTTP traduit chaque réponse de l'API.

## 0.4.0 (TP4) : tests et qualité

- Contrat d'entrée testé, abstention `INDETERMINE`, jeu d'or, tests d'intégration, contrat typé, ruff, mypy,
  pre-commit.

## 0.3.0 (TP3) : l'API

- FastAPI : `/health`, `/predict`, contrat Pydantic ; la CI entraîne le modèle avant les tests.

## 0.2.0 (TP2) : le modèle

- TF-IDF et régression logistique ; les métriques sont versionnées, le modèle ne l'est pas.

## 0.1.0 (TP1) : le cadrage

- Environnement Python 3.11, structure du dépôt, trois fiches de cadrage.
