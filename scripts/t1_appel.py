"""T1 : appeler le modèle local, mesurer la latence et les tokens."""
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour lancer depuis la racine
from llm.client import appeler
from rag.config import LLM_BASE_URL, LLM_MODEL

print(f"cible : {LLM_BASE_URL}  modèle : {LLM_MODEL}")
for question in ("Qu'est-ce qu'une API ? Une phrase.", "À quoi sert Docker ? Une phrase."):
    debut = perf_counter()
    r = appeler([{"role": "user", "content": question}])
    print(f"\n{question}\n{r.choices[0].message.content}")
    print(f"{perf_counter() - debut:.1f} s, {r.usage.prompt_tokens} tokens lus, {r.usage.completion_tokens} écrits")
