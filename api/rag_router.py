"""Routes du RAG (TP7), ajoutées à l'API du TP3 quand le paquet rag est présent."""
import logging
from urllib.parse import urlparse

from fastapi import APIRouter, HTTPException, Request

from rag.config import LLM_BASE_URL, LLM_MODEL, SEUIL
from rag.generate import repondre
from rag.index import VERROU, collection
from rag.ingest import ingerer
from rag.schemas import RagQuestion

logger = logging.getLogger("sentiment_api")
router = APIRouter(prefix="/v1/rag", tags=["RAG"])
LOCAL = {"127.0.0.1", "::1", "localhost"}


@router.get("/stats", summary="État de l'index")
def stats():
    try:
        with VERROU:
            chunks = collection().count()
    except Exception as e:
        logger.exception("Index inaccessible")
        raise HTTPException(503, "Index du RAG indisponible") from e
    return {"chunks": chunks, "modele_llm": LLM_MODEL, "seuil": SEUIL,
            "local": urlparse(LLM_BASE_URL).hostname in LOCAL}


@router.post("/ask", summary="Poser une question sur le cours")
def ask(corps: RagQuestion):
    """Réponse avec citations vérifiées, ou abstention (hors_corpus). 503 si le modèle est injoignable."""
    try:
        return repondre(corps.question, corps.k, corps.tp)
    except Exception as e:
        logger.exception("Échec du RAG")
        raise HTTPException(503, "Index ou modèle de langage indisponible") from e


@router.post("/ingest", summary="Réindexer le corpus (poste local seulement)")
def ingest(requete: Request, vider: bool = False):
    """Refusée si l'appel vient d'une autre machine, ou d'une page web d'un autre site."""
    origine = requete.headers.get("origin")
    if (requete.client is None or requete.client.host not in LOCAL
            or (origine and urlparse(origine).hostname not in LOCAL)):
        raise HTTPException(403, "Réindexation réservée au poste local")
    try:
        return ingerer(vider)
    except Exception as e:
        logger.exception("Échec de l'indexation")
        raise HTTPException(503, "Réindexation impossible") from e
