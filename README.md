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

## Avec Docker

Il faut Docker Desktop, et le modèle dans `models/` (`python src/make_demo.py`, puis `python src/train.py`).

```powershell
Copy-Item .env.example .env
docker compose up -d --build --wait
```

La page s'ouvre sur `http://localhost:8501` et l'API sur `http://localhost:8000/docs`. MLflow est facultatif :
`docker compose --profile tracking up -d`, puis `http://localhost:5000`. Si un port est déjà pris, changez-le dans
`.env`. Arrêt : `docker compose --profile tracking down`. Test de réception : `python scripts/smoke_test.py`.

## Assistant du cours (RAG local)

Il répond aux questions sur les TP 5, 6 et 7 avec des citations vérifiées, ou il s'abstient. Il faut
[Ollama](https://ollama.com) et son modèle (1,9 Go) ; le modèle d'embedding se télécharge au premier lancement, avec
`HF_HUB_OFFLINE=0` dans `.env`.

```powershell
ollama pull qwen2.5:3b
Copy-Item .env.example .env
python verif_tp7.py
python -m rag.ingest --vider
uvicorn api.main:app
```

Puis, dans un second terminal, `streamlit run ui/rag_app.py --server.port 8502`. Comptez 10 à 40 s par réponse.
Mesures et limites : `docs/RAPPORT_TP7.md`.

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
| Lancer le pipeline Kubeflow | voir `docs/RAPPORT_TP8.md` |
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
├── rag/, llm/        assistant du cours : index, recherche, réponse citée, évaluation
├── tp8/              pipeline d'entraînement Kubeflow, exécuté en local dans Docker
├── tests/            tests pytest
├── data/             exemples, jeu d'or, empreinte DVC du jeu de démonstration
├── models/           mesures versionnées ; les modèles restent hors de Git
├── docs/             fiches de cadrage, notes de chaque semaine, fiche modèle
├── dvc.yaml, params.yaml, dvc.lock     pipeline reproductible
├── Dockerfile, docker-compose.yml      API, page et MLflow en conteneurs
├── etapes/           versions intermédiaires du Dockerfile (TP6)
├── RAPPORT.md        rapport MLflow et DVC
└── CHANGELOG.md      journal des versions
```

## Auteur

Ali Mouda ([@Ali-hub-dev](https://github.com/Ali-hub-dev)), projet individuel.
