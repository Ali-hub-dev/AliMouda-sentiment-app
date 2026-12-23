"""Contrôles de préparation du TP7. Exécuter depuis la racine du dépôt."""

import importlib
import json
import os
import shutil
import sys
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"  # avant d'importer les bibliothèques d'embedding

from llm.client import appeler, client
from rag.config import LLM_MODEL, RACINE
from rag.index import encoder


def dependances():
    modules = ("openai", "dotenv", "pydantic", "sentence_transformers", "chromadb", "torch")
    imports = {nom: importlib.import_module(nom) for nom in modules}
    if not imports["pydantic"].__version__.startswith("2."):
        raise ValueError("Pydantic 2 requis")
    return ", ".join(modules)


def verifier_modele():
    disponibles = {modele.id for modele in client().models.list()}
    if LLM_MODEL not in disponibles:
        raise ValueError(f"Modèle absent. Exécuter ollama pull {LLM_MODEL}")
    return LLM_MODEL


def verifier_json():
    debut = perf_counter()
    resultat = appeler(
        [{"role": "user", "content": 'Renvoie seulement le JSON {"ok": true}.'}],
        schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    )
    objet = json.loads(resultat.choices[0].message.content or "")
    if not isinstance(objet, dict) or objet.get("ok") is not True:
        raise ValueError("Objet JSON inattendu")
    return f"JSON valide en {perf_counter() - debut:.1f} s"


def verifier_embeddings():
    a, b, c = encoder(["Déployer une API avec Docker", "Lancer une API dans Docker", "Recette de tarte"])
    proche = sum(x * y for x, y in zip(a, b, strict=True))
    loin = sum(x * y for x, y in zip(a, c, strict=True))
    if len(a) != 384 or proche <= loin:
        raise ValueError(f"Dimension {len(a)}, proche {proche:.2f}, loin {loin:.2f}")
    return f"dimension {len(a)}, proche {proche:.2f} > loin {loin:.2f}"


def main() -> int:
    libres = shutil.disk_usage(RACINE).free / 10**9
    controles = [
        (lambda: sys.version.split()[0], (3, 11) <= sys.version_info[:2] <= (3, 13)),
        (dependances, True),
        (lambda: f"{len(client().models.list().data)} modèle(s) sur Ollama", True),
        (verifier_modele, True),
        (verifier_json, True),
        (verifier_embeddings, True),
        (lambda: f"{libres:.1f} Go libres", libres >= 2),
    ]
    reussis = 0
    for i, (tester, conforme) in enumerate(controles, 1):
        try:
            valeur = tester()
            print(f"[{'OK' if conforme else 'ÉCHEC'}] P{i} {valeur}", flush=True)
            reussis += conforme
        except Exception as erreur:
            print(f"[ÉCHEC] P{i} {erreur}", flush=True)
    print(f"Résultat : {reussis}/7 vérifications réussies")
    return int(reussis != 7)


if __name__ == "__main__":
    raise SystemExit(main())
