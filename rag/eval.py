"""Évalue le RAG sur data/eval/questions.jsonl.

  python -m rag.eval --recherche   # la recherche seule, quelques secondes
  python -m rag.eval               # le pipeline complet, avec le modèle : plusieurs minutes
"""
import argparse
import json
import unicodedata
from statistics import mean

from rag.config import RACINE, SEUIL
from rag.generate import repondre
from rag.index import rechercher

QUESTIONS = RACINE / "data" / "eval" / "questions.jsonl"


def simplifier(texte: str) -> str:
    """Minuscules, sans accents : « Réception » et « reception » se valent."""
    decompose = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in decompose if unicodedata.category(c) != "Mn")


def lire_questions() -> list[dict]:
    lignes = QUESTIONS.read_text(encoding="utf-8").splitlines()
    return [json.loads(ligne) for ligne in lignes if ligne.strip()]


def evaluer(avec_llm: bool) -> dict:
    details = []
    for q in lire_questions():
        ligne = {"question": q["question"], "source": q["source"]}
        if avec_llm:
            r = repondre(q["question"])
            passages, reponse = r["sources"], r["answer"]
            ligne |= {
                "llm_appele": r["llm_appele"], "abstention": reponse.hors_corpus,
                "rejetees": r["citations_rejetees"], "latence_s": r["latence_s"],
                "bonne_source": any(c.source == q["source"] for c in reponse.citations),
                "mots_cles": all(simplifier(m) in simplifier(reponse.reponse) for m in q["mots_cles"]),
                "reponse": reponse.reponse,
            }
        else:
            passages = rechercher(q["question"])
        ligne |= {
            "score_top": passages[0]["score"] if passages else 0.0,
            "retrouvee": any(p["source"] == q["source"] for p in passages),
        }
        details.append(ligne)
        print(json.dumps(ligne, ensure_ascii=False), flush=True)

    dedans = [d for d in details if d["source"]]
    dehors = [d for d in details if not d["source"]]
    bilan = {
        "rappel@k": round(mean(d["retrouvee"] for d in dedans), 2),
        "score_top_min_in": round(min(d["score_top"] for d in dedans), 3),
        "score_top_max_out": round(max(d["score_top"] for d in dehors), 3),
        "seuil": SEUIL,
    }
    if avec_llm:
        repondues = [d for d in dedans if not d["abstention"]]
        bilan |= {
            "reponses_dans_le_corpus": f"{len(repondues)}/{len(dedans)}",
            "exactitude_citations": round(mean(d["bonne_source"] for d in repondues), 2) if repondues else 0,
            "fidelite_mots_cles": round(mean(d["mots_cles"] for d in dedans), 2),
            "abstention_hors_corpus": round(mean(d["abstention"] for d in dehors), 2),
            "appels_llm": sum(d["llm_appele"] for d in details),
            "citations_rejetees": sum(d["rejetees"] for d in details),
            "latence_moyenne_s": round(mean(d["latence_s"] for d in details if d["llm_appele"]), 1),
        }
    return bilan


def main() -> int:
    parser = argparse.ArgumentParser(description="Évalue le RAG.")
    parser.add_argument("--recherche", action="store_true", help="sans appeler le modèle de langage")
    for cle, valeur in evaluer(not parser.parse_args().recherche).items():
        print(f"{cle:<26} {valeur}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
