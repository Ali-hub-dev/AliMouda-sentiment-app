"""Corpus -> index. À relancer après chaque changement dans data/corpus.

  python -m rag.ingest           # ajoute ou met à jour les passages
  python -m rag.ingest --vider   # reconstruit tout : nécessaire après un retrait ou une modification
"""
import argparse
from collections import Counter

from rag.chunking import decouper
from rag.config import CORPUS, NETTOYER
from rag.index import VERROU, collection, encoder, modele_embedding


def ingerer(vider: bool = False) -> dict:
    passages = [p for f in sorted(CORPUS.glob("*.md")) for p in decouper(f, NETTOYER)]
    rangs: Counter[str] = Counter()
    ids = []
    for p in passages:
        ids.append(f"{p['source']}:{rangs[p['source']]}")  # identifiant stable : relancer ne duplique rien
        rangs[p["source"]] += 1
    textes = [f"{p['section']}\n{p['texte']}" for p in passages]
    modele = modele_embedding()
    tronques = sum(
        len(modele.tokenizer(t)["input_ids"]) > modele.max_seq_length for t in textes
    )
    with VERROU:
        index = collection()
        if vider and (anciens := index.get(include=[])["ids"]):
            index.delete(ids=anciens)
        if passages:
            index.upsert(
                ids=ids,
                documents=[p["texte"] for p in passages],
                embeddings=encoder(textes),
                metadatas=[{c: p[c] for c in ("source", "section", "tp")} for p in passages],
            )
        return {"chunks": index.count(), "fichiers": dict(rangs), "tronques": tronques}


def main() -> int:
    parser = argparse.ArgumentParser(description="Indexe data/corpus.")
    parser.add_argument("--vider", action="store_true", help="reconstruire l'index entièrement")
    resultat = ingerer(parser.parse_args().vider)
    for nom, nombre in resultat["fichiers"].items():
        print(f"{nom} : {nombre} chunks")
    print(f"Index : {resultat['chunks']} chunks, dont {resultat['tronques']} tronqués par le modèle d'embedding")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
