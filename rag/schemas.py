"""Contrats du RAG : la question reçue, la réponse attendue du modèle."""
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class Citation(BaseModel):
    source: str = Field(min_length=1)
    section: str = Field(min_length=1)
    extrait: str = Field(min_length=1)


class RagAnswer(BaseModel):
    reponse: str = Field(min_length=1)
    citations: list[Citation]
    confiance: float = Field(ge=0, le=1)
    hors_corpus: bool


class RagQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=2000)]
    k: int = Field(default=4, ge=1, le=8)
    tp: str | None = Field(default=None, pattern=r"(?i)^tp\d+$")
