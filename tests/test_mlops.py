"""Tests du pipeline DVC et du suivi MLflow (TP5, MLOps).

MLflow utilise une base SQLite temporaire : ni mlflow.db ni le registre du projet ne sont touchés.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

mlflow = pytest.importorskip("mlflow")

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
import make_demo  # noqa: E402
import prepare  # noqa: E402
import promote  # noqa: E402
import train  # noqa: E402


@pytest.fixture(scope="session")
def params_du_projet() -> dict:
    return yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def jeux(tmp_path_factory, params_du_projet):
    """Le jeu de démonstration, généré dans un dossier temporaire puis préparé."""
    sortie = tmp_path_factory.mktemp("donnees") / "data" / "demo_reviews.csv"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(make_demo, "RACINE", sortie.parents[1])
        mp.setattr(make_demo, "SORTIE", sortie)
        make_demo.main()
    p = params_du_projet["prepare"]
    return prepare.preparer(pd.read_csv(sortie), p["test_size"], p["seed"])


@pytest.fixture
def suivi(tmp_path, monkeypatch):
    """Un MLflow vide et des sorties temporaires."""
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(train, "CANDIDAT", tmp_path / "candidat.joblib")
    monkeypatch.setattr(train, "CANDIDAT_METRIQUES", tmp_path / "candidat_metrics.json")
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(train.EXPERIENCE, artifact_location=(tmp_path / "artefacts").as_uri())
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


def test_nettoyage_retire_vides_et_doublons():
    brut = pd.DataFrame({"review": [" bien ", "bien", "  ", None, "nul"], "label": ["positive"] * 5})
    assert prepare.nettoyer(brut)["review"].tolist() == ["bien", "nul"]


def test_decoupage_stratifie_sans_avis_commun(jeux):
    entrainement, test = jeux
    assert not set(entrainement["review"]) & set(test["review"])
    parts = [(jeu["label"] == "negative").mean() for jeu in jeux]
    assert parts[0] == pytest.approx(parts[1], abs=0.03)


def test_ngram_max_agrandit_le_vocabulaire(jeux):
    tailles = [
        len(train.construire_pipeline(n, 2).fit(jeux[0]["review"], jeux[0]["label"])["tfidf"].vocabulary_)
        for n in (1, 2, 3)
    ]
    assert tailles == sorted(set(tailles))


def test_ngram_max_inferieur_a_1_refuse():
    with pytest.raises(ValueError, match="ngram_max"):
        train.construire_pipeline(0, 2, 42)


def test_run_journalise_et_modele_rechargeable(suivi, jeux, params_du_projet):
    params = params_du_projet["train"]
    f1, run_id = train.entrainer_suivi(*jeux, params)
    run = suivi.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["seed"] == str(params["seed"])
    assert run.data.params["ngram_range"] == f"1-{params['ngram_max']}"
    assert run.data.metrics["f1_macro"] == f1 and 0 <= f1 <= 1
    assert [a.path for a in suivi.list_artifacts(run_id)] == ["candidat_metrics.json"]
    modele = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    assert set(modele.classes_) == {"negative", "positive"}


def test_promotion_du_meilleur_puis_refus(suivi, jeux, params_du_projet):
    params, promotion = params_du_projet["train"], params_du_projet["promote"]
    scores = dict(train.entrainer_suivi(*jeux, {**params, "ngram_max": n})[::-1] for n in (1, 3))
    meilleur = max(scores, key=scores.__getitem__)

    promu, message = promote.promouvoir({**promotion, "min_f1": 1.01})
    assert not promu and message.startswith("Refusé")
    assert suivi.search_registered_models() == []

    promu, _ = promote.promouvoir({**promotion, "min_f1": 0.0})
    assert promu
    champion = suivi.get_model_version_by_alias(promotion["model_name"], promotion["alias"])
    assert champion.run_id == meilleur


def test_dvc_yaml_coherent_avec_params_et_scripts(params_du_projet):
    etapes = yaml.safe_load((RACINE / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    assert list(etapes) == ["prepare", "train"]
    for etape in etapes.values():
        for cle in etape["params"]:
            section, nom = cle.split(".")
            assert nom in params_du_projet[section], f"{cle} absent de params.yaml"
        for dependance in etape["deps"]:
            if dependance.startswith("src/"):
                assert (RACINE / dependance).is_file()
    assert set(etapes["prepare"]["outs"]) <= set(etapes["train"]["deps"])
