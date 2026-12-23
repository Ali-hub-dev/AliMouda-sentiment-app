"""Tests d'intégration : l'API telle qu'elle tourne vraiment (TP4, étapes C, D et E).

Les tests du TP3 vérifient des réponses ; ceux-ci vérifient le démarrage de l'API, son
abstention et son comportement quand le modèle manque ou tombe en panne.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

MODELE = Path(__file__).resolve().parents[1] / "models" / "sentiment.joblib"
pytestmark = pytest.mark.skipif(not MODELE.exists(), reason="modèle non produit : python src/train.py")

TEXTE = {"text": "Livraison rapide, produit conforme, très satisfait"}


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


def test_demarrage_reel_charge_le_modele(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert "TP2" in reponse.json()["model"]


def test_modele_absent_refuse_de_demarrer(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import api.model  # noqa: F401  (ajoute src/ au chemin d'import, pour « predict »)
    import predict
    from api.main import app

    monkeypatch.setattr(predict, "MODELE", tmp_path / "absent.joblib")
    predict.charger_modele.cache_clear()
    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


def test_modele_non_charge_repond_503(client, monkeypatch):
    monkeypatch.delattr(client.app.state, "classifier")
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=TEXTE).status_code == 503


@pytest.mark.parametrize("exception", [RuntimeError("bug interne"), ValueError("bug interne")],
                         ids=["RuntimeError", "ValueError"])
def test_modele_en_panne_repond_500(client, monkeypatch, exception):
    class ModeleEnPanne:
        def predict(self, text):
            raise exception

    monkeypatch.setattr(client.app.state, "classifier", ModeleEnPanne())
    reponse = client.post("/predict", json=TEXTE)
    assert reponse.status_code == 500
    assert "bug interne" not in reponse.text


def test_texte_inconnu_du_modele_indetermine(client):
    corps = client.post("/predict", json={"text": "zorglub flibustar quixomel"}).json()
    assert corps["label"] == "INDETERMINE"
    assert 0.5 <= corps["score"] < 0.6


@pytest.mark.parametrize("classes", [["negative", "neutral", "positive"], ["positive"]],
                         ids=["classe-en-trop", "classe-absente"])
def test_classes_inattendues_refusent_de_demarrer(monkeypatch, classes):
    from fastapi.testclient import TestClient

    import api.model
    from api.main import app

    monkeypatch.setattr(api.model, "charger_modele", lambda: SimpleNamespace(classes_=classes))
    with pytest.raises(RuntimeError, match="classes"), TestClient(app):
        pass
