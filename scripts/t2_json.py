"""T2 : obtenir un JSON conforme à RagAnswer. Aucun passage n'est fourni : la forme n'est pas la vérité."""
import sys
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour lancer depuis la racine
from llm.client import appeler
from rag.schemas import RagAnswer

messages = [{"role": "user", "content": (
    "Qu'est-ce qu'un conteneur Docker ? Réponds seulement par un objet JSON : reponse (texte), citations "
    "(liste d'objets source, section, extrait), confiance (de 0 à 1), hors_corpus (booléen).")}]
for essai in (1, 2):
    debut = perf_counter()
    brut = appeler(messages).choices[0].message.content or ""  # sans schéma imposé, pour voir les erreurs
    print(f"\nEssai {essai}, {perf_counter() - debut:.1f} s\n{brut}")
    try:
        RagAnswer.model_validate_json(brut.strip().removeprefix("```json").removesuffix("```"))
        print("-> accepté par Pydantic")
        break
    except ValidationError as erreur:
        print(f"-> refusé : {erreur}")
        messages += [{"role": "assistant", "content": brut},
                     {"role": "user", "content": f"JSON refusé, corrige-le :\n{erreur}"}]
