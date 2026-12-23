"""Embeddings, collection ChromaDB et recherche des passages les plus proches."""
from functools import lru_cache
from threading import RLock

from rag.config import CHROMA_DIR, EMB_MODEL

VERROU = RLock()  # l'API répond dans plusieurs fils : un seul accès à l'index à la fois


@lru_cache(maxsize=1)
def modele_embedding():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMB_MODEL, device="cpu").float()


def encoder(textes: list[str]) -> list[list[float]]:
    return modele_embedding().encode(textes, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def client_chroma():
    import chromadb

    reglages = chromadb.Settings(anonymized_telemetry=False)  # rien ne quitte le poste
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=reglages)


def collection():
    return client_chroma().get_or_create_collection(
        "cours", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
    )


def rechercher(question: str, k: int = 4, tp: str | None = None) -> list[dict]:
    """Les k passages les plus proches, avec leur score cosinus, du meilleur au moins bon."""
    with VERROU:
        index = collection()
        if index.count() == 0:
            return []
        trouves = index.query(
            query_embeddings=encoder([question]),
            n_results=k,
            where={"tp": tp.upper()} if tp else None,
            include=["documents", "metadatas", "distances"],
        )
    return [
        {**meta, "texte": texte, "score": round(1 - distance, 4)}
        for meta, texte, distance in zip(
            trouves["metadatas"][0], trouves["documents"][0], trouves["distances"][0], strict=True
        )
    ]
