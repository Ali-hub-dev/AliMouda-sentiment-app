"""T3 : comparer des phrases par le cosinus de leurs embeddings."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour lancer depuis la racine
from rag.index import encoder

PHRASES = [
    "Le colis est arrivé en miettes",
    "Produit cassé à la livraison",
    "Très satisfait, je recommande ce vendeur",
    "Client heureux de son achat",
    "Il pleut souvent à Tanger en hiver",
]
vecteurs = encoder(PHRASES)
for i, phrase in enumerate(PHRASES):
    scores = " ".join(f"{sum(x * y for x, y in zip(vecteurs[i], v, strict=True)):.2f}" for v in vecteurs)
    print(f"{i}  {scores}  {phrase}")
