"""Appel du modèle de langage par l'API compatible OpenAI, celle d'Ollama en local.

Changer de fournisseur ne demande que de changer LLM_BASE_URL, LLM_API_KEY et LLM_MODEL dans .env.
"""
import os
from functools import lru_cache

from rag.config import LLM_BASE_URL, LLM_MODEL


@lru_cache(maxsize=1)
def client():
    from openai import OpenAI

    return OpenAI(
        base_url=LLM_BASE_URL,
        api_key=os.getenv("LLM_API_KEY", "ollama"),
        timeout=float(os.getenv("LLM_TIMEOUT", "240")),
        max_retries=0,
    )


def appeler(messages: list[dict[str, str]], schema: dict | None = None):
    """Un appel. Avec un schéma JSON, le serveur contraint la forme de la réponse."""
    options = {}
    if schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reponse", "schema": schema},
        }
    return client().chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "512")),
        **options,
    )
