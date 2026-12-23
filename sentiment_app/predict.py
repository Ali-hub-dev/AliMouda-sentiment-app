#!/usr/bin/env python
"""Prédiction unitaire : la fonction que l'API et la commande « sentiment » appellent.

Le modèle n'est pas dans le paquet : la variable d'environnement SENTIMENT_MODELE indique
où il se trouve. Sans elle, c'est models/sentiment.joblib, à la racine du dépôt.

Usage :
  python src/predict.py "Livraison rapide, très satisfait"
  python src/predict.py --registre "..."   # le modèle « champion » du registre MLflow
  >>> from predict import predict ; predict("texte")
"""
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

import joblib

RACINE = Path(__file__).resolve().parents[1]
MODELE = RACINE / "models" / "sentiment.joblib"
URI_REGISTRE = "models:/sentiment@champion"


class PredictionModele(TypedDict):
    label: Literal["positive", "negative"]
    score: float


def chemin_modele() -> Path:
    """SENTIMENT_MODELE, sinon MODEL_PATH (l'image Docker), sinon le modèle du dépôt."""
    ailleurs = os.environ.get("SENTIMENT_MODELE") or os.environ.get("MODEL_PATH")
    return Path(ailleurs) if ailleurs else MODELE


@lru_cache(maxsize=1)
def charger_modele():
    """Chargé une seule fois par processus, pas à chaque appel."""
    chemin = chemin_modele()
    if not chemin.exists():
        raise FileNotFoundError(
            f"modèle introuvable : {chemin}. Dans le dépôt, lancez python src/train.py ; "
            "ailleurs, indiquez son chemin dans la variable SENTIMENT_MODELE."
        )
    return joblib.load(chemin)


def predict(texte: str) -> PredictionModele:
    """Renvoie {'label': 'positive'|'negative', 'score': float}."""
    if not isinstance(texte, str) or not texte.strip():
        raise ValueError("texte vide")
    pipeline = charger_modele()
    etiquette = pipeline.predict([texte])[0]
    score = float(pipeline.predict_proba([texte]).max())
    return {"label": etiquette, "score": round(score, 4)}


def predire_registre(texte: str) -> PredictionModele:
    """Prédit avec le modèle qui porte l'alias champion, quel que soit son numéro de version."""
    import mlflow

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")
    pipeline = mlflow.sklearn.load_model(URI_REGISTRE)
    score = float(pipeline.predict_proba([texte]).max())
    return {"label": pipeline.predict([texte])[0], "score": round(score, 4)}


def main() -> int:
    arguments = sys.argv[1:]
    registre = "--registre" in arguments
    texte = " ".join(a for a in arguments if a != "--registre")
    if not texte.strip():
        print(__doc__)
        return 2
    resultat = predire_registre(texte) if registre else predict(texte)
    print(f"{resultat['label']} (confiance {resultat['score']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
