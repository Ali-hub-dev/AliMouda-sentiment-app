#!/usr/bin/env python
"""Prédiction unitaire : la fonction que l'API et la commande « sentiment » appellent.

Le modèle n'est pas dans le paquet : la variable d'environnement SENTIMENT_MODELE indique
où il se trouve. Sans elle, c'est models/sentiment.joblib, à la racine du dépôt.

Usage :
  python src/predict.py "Livraison rapide, très satisfait"
  >>> from predict import predict ; predict("texte")
"""
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

import joblib

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"


class PredictionModele(TypedDict):
    label: Literal["positive", "negative"]
    score: float


def chemin_modele() -> Path:
    """SENTIMENT_MODELE si elle est définie, sinon le modèle du dépôt."""
    ailleurs = os.environ.get("SENTIMENT_MODELE")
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


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    resultat = predict(" ".join(sys.argv[1:]))
    print(f"{resultat['label']} (confiance {resultat['score']:.0%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
