"""Raccord entre l'API et le modèle entraîné au TP2.

L'API n'entraîne rien et ne connaît pas scikit-learn : elle appelle la fonction
predict() du paquet sentiment_app, qui charge le modèle une seule fois.
"""
import logging
from typing import Literal, TypedDict

from api.schemas import Etiquette
from sentiment_app.predict import charger_modele, chemin_modele
from sentiment_app.predict import predict as _predict

logger = logging.getLogger("sentiment_api")

MODEL_PATH = chemin_modele()  # lu dans l'environnement : le conteneur n'a pas le modèle au même endroit

# Sous cette confiance, l'API s'abstient et l'avis part vers un humain (voir docs/semaine4.md)
SEUIL_ABSTENTION = 0.60

# Étiquettes du modèle (TP2) -> étiquettes du contrat de l'API
CORRESPONDANCE: dict[str, Literal["POSITIVE", "NEGATIVE"]] = {
    "positive": "POSITIVE",
    "negative": "NEGATIVE",
}


class Prediction(TypedDict):
    label: Etiquette
    score: float
    text: str


class SentimentClassifier:
    """Enveloppe du modèle TP2 avec l'interface attendue par l'API."""

    model_name = "tfidf-logreg (TP2, models/sentiment.joblib)"

    def __init__(self) -> None:
        # Échoue immédiatement si le joblib manque ou ne convient pas : on ne démarre pas ainsi
        classes = set(charger_modele().classes_)
        if classes != set(CORRESPONDANCE):
            raise RuntimeError(f"classes du modèle inattendues : {sorted(classes)}")
        logger.info("Modèle lu dans %s", MODEL_PATH)

    def predict(self, text: str) -> Prediction:
        """Renvoie l'étiquette du contrat, la confiance et un aperçu du texte."""
        r = _predict(text)
        label: Etiquette = CORRESPONDANCE[r["label"]]
        if r["score"] < SEUIL_ABSTENTION:
            label = "INDETERMINE"
        return {"label": label, "score": r["score"], "text": text[:100]}


def load_model() -> SentimentClassifier:
    """Construit le classifier (le cache de chargement est dans sentiment_app/predict.py)."""
    return SentimentClassifier()
