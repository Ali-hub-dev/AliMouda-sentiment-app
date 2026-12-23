#!/usr/bin/env python
"""Entraîne et sauvegarde le modèle de sentiment.

Usage :
  python src/train.py              # jeu de démonstration (data/demo_reviews.csv)
  python src/train.py --allocine   # vrai jeu public : 20 000 avis Allociné
  python src/train.py --suivi      # étape « train » du pipeline DVC, suivie dans MLflow
  python src/train.py --suivi --ngram-max 3   # une expérience, sans modifier params.yaml

Produit : models/sentiment.joblib et models/metrics.json, le modèle servi par l'API.
Avec --suivi : models/candidat.joblib et models/candidat_metrics.json, entraînés sur les données
dédoublonnées de data/prepared. src/promote.py choisit ensuite le meilleur candidat.
"""
import argparse
import json
import os
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RACINE = Path(__file__).resolve().parents[1]
DEMO = RACINE / "data" / "demo_reviews.csv"
URL_ALLOCINE = (
    "https://huggingface.co/datasets/tblard/allocine/resolve/main/"
    "allocine/validation-00000-of-00001.parquet"
)
MODELE = RACINE / "models" / "sentiment.joblib"
METRIQUES = RACINE / "models" / "metrics.json"
PREPARED = RACINE / "data" / "prepared"
CANDIDAT = RACINE / "models" / "candidat.joblib"
CANDIDAT_METRIQUES = RACINE / "models" / "candidat_metrics.json"
EXPERIENCE = "sentiment-app"
SEUIL_F1 = 0.85
GRAINE = 42


def charger(allocine: bool) -> tuple[pd.DataFrame, str]:
    if allocine:
        df = pd.read_parquet(URL_ALLOCINE)
        df["label"] = df["label"].map({0: "negative", 1: "positive"})
        return df[["review", "label"]].dropna(), "allocine"
    if not DEMO.exists():
        raise SystemExit("data/demo_reviews.csv absent : lancez d'abord python src/make_demo.py")
    return pd.read_csv(DEMO), "demo"


def construire_pipeline(ngram_max: int = 2, min_df: int = 2, seed: int = GRAINE) -> Pipeline:
    """Vectoriseur et modèle dans un seul objet : la même transformation
    s'applique forcément à l'entraînement et en production."""
    if ngram_max < 1:
        raise ValueError(f"ngram_max doit valoir au moins 1, reçu : {ngram_max}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, ngram_max), min_df=min_df, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
    ])


def configurer_mlflow() -> None:
    """Base de suivi : MLFLOW_TRACKING_URI si elle est définie, sinon mlflow.db à la racine."""
    import mlflow

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{(RACINE / 'mlflow.db').as_posix()}")


def entrainer_suivi(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> tuple[float, str]:
    """Entraîne un candidat et journalise paramètres, métriques et modèle dans un run MLflow."""
    import mlflow
    import sklearn

    ngram_max, min_df, seed = params["ngram_max"], params["min_df"], params["seed"]
    pipeline = construire_pipeline(ngram_max, min_df, seed).fit(train["review"], train["label"])
    rapport = classification_report(
        test["label"], pipeline.predict(test["review"]), output_dict=True, zero_division=0
    )
    metriques = {
        "f1_macro": round(rapport["macro avg"]["f1-score"], 4),
        "accuracy": round(rapport["accuracy"], 4),
        "recall_negative": round(rapport["negative"]["recall"], 4),
    }
    CANDIDAT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, CANDIDAT)
    CANDIDAT_METRIQUES.write_text(
        json.dumps({**metriques, "n_train": len(train), "n_test": len(test)}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )

    mlflow.set_experiment(EXPERIENCE)
    with mlflow.start_run(run_name=f"tfidf-logreg-ngram{ngram_max}") as run:
        mlflow.log_params({"ngram_range": f"1-{ngram_max}", "min_df": min_df, "seed": seed})
        mlflow.log_metrics(metriques)
        mlflow.log_artifact(str(CANDIDAT_METRIQUES))
        mlflow.sklearn.log_model(
            pipeline, name="model", pip_requirements=[f"scikit-learn=={sklearn.__version__}"]
        )
    return metriques["f1_macro"], run.info.run_id


def main_suivi(ngram_max: int | None) -> int:
    import yaml

    if not (PREPARED / "train.csv").exists():
        raise SystemExit("data/prepared absent : lancez dvc repro, ou python src/prepare.py data/demo_reviews.csv")
    params = yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))["train"]
    if ngram_max is not None:
        params["ngram_max"] = ngram_max
    configurer_mlflow()
    f1, run_id = entrainer_suivi(
        pd.read_csv(PREPARED / "train.csv"), pd.read_csv(PREPARED / "test.csv"), params
    )
    print(f"F1 macro (test) : {f1:.4f} | run MLflow : {run_id}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocine", action="store_true", help="utiliser le jeu public Allociné")
    parser.add_argument("--suivi", action="store_true", help="entraîner un candidat suivi dans MLflow")
    parser.add_argument("--ngram-max", type=int, help="avec --suivi : remplace la valeur de params.yaml")
    args = parser.parse_args()
    if args.suivi:
        return main_suivi(args.ngram_max)

    df, source = charger(args.allocine)
    print(f"Source : {source}, {len(df)} avis ({(df.label == 'negative').sum()} négatifs)")

    # Découper AVANT toute transformation : sinon le jeu de test fuite dans l'entraînement
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["label"], test_size=0.2, random_state=GRAINE, stratify=df["label"]
    )
    print(f"{len(X_train)} avis d'entraînement, {len(X_test)} de test")

    pipeline = construire_pipeline()
    pipeline.fit(X_train, y_train)
    print(f"Vocabulaire : {len(pipeline.named_steps['tfidf'].vocabulary_)} termes")

    rapport = classification_report(y_test, pipeline.predict(X_test), output_dict=True, zero_division=0)
    f1 = rapport["macro avg"]["f1-score"]
    print(f"F1 macro sur le jeu de test : {f1:.3f} (seuil {SEUIL_F1})")

    MODELE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELE)
    METRIQUES.write_text(json.dumps({
        "source": source,
        "date": date.today().isoformat(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "f1_macro": round(f1, 4),
        "accuracy": round(rapport["accuracy"], 4),
        "recall_negative": round(rapport["negative"]["recall"], 4),
        "seuil_f1": SEUIL_F1,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Modèle : {MODELE.relative_to(RACINE)}")
    print(f"Métriques : {METRIQUES.relative_to(RACINE)} (versionné dans Git, contrairement au modèle)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
