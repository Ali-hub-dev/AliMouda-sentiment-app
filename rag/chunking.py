"""Découpage d'un document Markdown en passages : par titres, puis par nombre de mots."""
import re
from pathlib import Path

from rag.config import MOTS_MAX

CHEVAUCHEMENT = 20
TITRE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
COMMENTAIRE = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)


def sections(texte: str) -> list[tuple[str, str]]:
    """(titre, contenu) de chaque section. Un « # » dans un bloc de code n'est pas un titre."""
    resultat: list[tuple[str, list[str]]] = [("Introduction", [])]
    dans_code = False
    for ligne in texte.splitlines():
        if ligne.lstrip().startswith("```"):
            dans_code = not dans_code
        titre = None if dans_code else TITRE.match(ligne)
        if titre:
            resultat.append((titre[1], []))
        else:
            resultat[-1][1].append(ligne)
    return [(titre, "\n".join(lignes)) for titre, lignes in resultat]


def decouper(fichier: Path, nettoyer: bool = True, mots_max: int = MOTS_MAX) -> list[dict[str, str]]:
    """Passages d'un fichier. Le nettoyage retire les commentaires HTML, invisibles au lecteur."""
    texte = fichier.read_text(encoding="utf-8-sig")
    if nettoyer:
        texte = COMMENTAIRE.sub(" ", texte)
    numero = re.search(r"TP\d+", fichier.stem, re.IGNORECASE)
    passages = []
    for section, contenu in sections(texte):
        mots = contenu.split()
        for debut in range(0, len(mots), mots_max - CHEVAUCHEMENT):
            passages.append({
                "source": fichier.name,
                "section": section,
                "tp": numero[0].upper() if numero else "AUTRE",
                "texte": " ".join(mots[debut:debut + mots_max]),
            })
            if debut + mots_max >= len(mots):
                break
    return passages
