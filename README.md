# sentiment-app : analyse de sentiment d'avis clients

Application fil rouge du cours *Développement et déploiement d'applications intelligentes*. Elle classe un avis
en français : **positif**, **négatif**, ou **à vérifier par un humain** quand le modèle hésite. Le but : traiter
en premier les avis négatifs.

```mermaid
flowchart LR
    U[Agent] --> P[Page Streamlit<br>ui/]
    P -->|HTTP| A[API FastAPI<br>api/]
    C[Commande sentiment<br>sentiment_app/cli.py] --> R[api/model.py<br>seuil d'abstention]
    A --> R --> M[(models/sentiment.joblib)]
    D[data/demo_reviews.csv] -->|src/train.py| M
    D -->|dvc repro| K[Modèle candidat] --> F[MLflow<br>alias champion]
```

## Installation (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
python src/make_demo.py
python src/train.py
python -m pytest -q
```

Sous Linux ou macOS, activez l'environnement avec `source .venv/bin/activate`. Le modèle n'est pas dans Git :
`src/train.py` le reconstruit en quelques secondes. Pour contribuer, lancez aussi `pre-commit install`.

## Utilisation

| Besoin | Commande |
| --- | --- |
| Classer un avis | `sentiment predict "Livraison rapide, très satisfait"` |
| Lancer l'API, documentation sur `http://localhost:8000/docs` | `sentiment serve` |
| Lancer la page web, l'API étant démarrée | `sentiment ui` |
| Voir les performances et les erreurs | `python src/evaluate.py` |
| Expliquer une prédiction | `python src/expliquer.py "Votre avis"` |
| Mesurer les écarts entre groupes d'avis | `python src/biais.py` |
| Rejouer le pipeline de données | `dvc repro` |
| Promouvoir la meilleure expérience | `python src/promote.py` |
| Ouvrir MLflow | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

Variables d'environnement, décrites dans `.env.example` : `API_URL` (adresse de l'API pour la page) et
`SENTIMENT_MODELE` (chemin du modèle si le paquet est installé hors du dépôt).

## Résultats

| Mesure | Démonstration (modèle servi) | Allociné |
| --- | ---: | ---: |
| Avis de test | 58 | 4 000 |
| F1 macro | 0,879 | 0,920 |
| Rappel des négatifs | 0,931 | 0,911 |

**Limites.** Le jeu de démonstration contient des doublons entre l'entraînement et le test : sans eux, le F1
tombe à 0,791 (voir `RAPPORT.md`). Le modèle comprend mal les avis qui se retournent (« bien, mais… »), la
négation et l'ironie. Détails dans `docs/fiche-modele.md`.

## Structure

```text
sentiment-app/
├── src/              données, entraînement, évaluation, explication, biais, promotion
├── sentiment_app/    paquet installable : prédiction et commande « sentiment »
├── api/              API FastAPI : contrat, seuil d'abstention, routes
├── ui/               page Streamlit, client HTTP, graphiques
├── tests/            tests pytest
├── data/             exemples, jeu d'or, empreinte DVC du jeu de démonstration
├── models/           mesures versionnées ; les modèles restent hors de Git
├── docs/             fiches de cadrage, notes de chaque semaine, fiche modèle
├── dvc.yaml, params.yaml, dvc.lock     pipeline reproductible
├── RAPPORT.md        rapport MLflow et DVC
└── CHANGELOG.md      journal des versions
```

## Membres du binôme

| Rôle | Nom | Identifiant GitHub | Travail de la semaine 1 |
| --- | --- | --- | --- |
| Membre A | Ali Mouda | @Ali-hub-dev | À compléter |
| Membre B1 | Sara El Asmar | À compléter | À compléter |
| Membre B2 | Chaimae Labzae | À compléter | À compléter |
