"""Réglages du RAG, lus dans l'environnement puis dans .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[1]
load_dotenv(RACINE / ".env")  # une variable déjà définie dans la session l'emporte

CORPUS = RACINE / os.getenv("RAG_CORPUS", "data/corpus")
CHROMA_DIR = RACINE / os.getenv("CHROMA_DIR", "data/chroma")
EMB_MODEL = os.getenv("EMB_MODEL", "ibm-granite/granite-embedding-107m-multilingual")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
SEUIL = float(os.getenv("RAG_SEUIL", "0.60"))  # sous ce score, abstention sans appel au modèle
MOTS_MAX = int(os.getenv("RAG_MOTS_MAX", "150"))
NETTOYER = os.getenv("RAG_NETTOYER", "1") != "0"
