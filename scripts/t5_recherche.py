"""T5 : chercher des passages, sans le modèle de langage.

  python scripts/t5_recherche.py "Quelle commande reconstruit l'index ?" TP7
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour lancer depuis la racine
from rag.index import rechercher

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
for p in rechercher(sys.argv[1], tp=sys.argv[2] if len(sys.argv) > 2 else None):
    print(f"{p['score']:.2f}  {p['tp']:<6} {p['source']} § {p['section']}")
