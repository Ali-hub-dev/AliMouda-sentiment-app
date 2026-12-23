#!/usr/bin/env python
"""Promeut le meilleur run MLflow : registre de modèles et alias « champion ».

Usage : python src/promote.py
Code de retour : 0 si le modèle est promu, 1 s'il est refusé (score sous promote.min_f1).
"""
import sys
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parent))  # pour lancer depuis la racine
from train import EXPERIENCE, configurer_mlflow

RACINE = Path(__file__).resolve().parents[1]


def promouvoir(params: dict) -> tuple[bool, str]:
    """Cherche le meilleur run terminé ; l'enregistre et pose l'alias s'il atteint le seuil."""
    client = MlflowClient()
    experience = client.get_experiment_by_name(EXPERIENCE)
    if experience is None:
        return False, "Refusé : aucune expérience, lancez d'abord python src/train.py --suivi"
    metrique, seuil = params["metric"], params["min_f1"]
    runs = client.search_runs(
        [experience.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' and metrics.{metrique} >= 0",
        order_by=[f"metrics.{metrique} DESC"],
        max_results=1,
    )
    if not runs:
        return False, "Refusé : aucun run terminé"
    meilleur = runs[0]
    score, identifiant = meilleur.data.metrics[metrique], meilleur.info.run_id
    if score < seuil:
        return False, f"Refusé : F1 {score:.4f} < seuil {seuil:.2f} (run {identifiant})"
    version = mlflow.register_model(f"runs:/{identifiant}/model", params["model_name"])
    client.set_registered_model_alias(params["model_name"], params["alias"], version.version)
    return True, f"Promu : version {version.version} (F1 {score:.4f}, run {identifiant})"


def main() -> int:
    configurer_mlflow()
    params = yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))["promote"]
    promu, message = promouvoir(params)
    print(message)
    return 0 if promu else 1


if __name__ == "__main__":
    raise SystemExit(main())
