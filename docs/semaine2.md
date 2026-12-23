# Semaine 2 : le modèle de sentiment

## Mesures

| Jeu | Avis de test | Vocabulaire | F1 macro | Rappel négatif | Erreurs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Démonstration (290 avis) | 58 | 316 | 0,879 | 0,931 | 7 |
| Allociné (20 000 avis) | 4 000 | 149 529 | 0,920 | 0,911 | 318 |

Le modèle conservé à la fin du TP2 est celui d'Allociné. Il respecte les deux seuils de la fiche de cadrage du cas 3 :
F1 macro d'au moins 0,85 et rappel d'au moins 0,90 sur la classe négative.

## Analyse des erreurs

Sur le jeu de démonstration, les 7 erreurs portent toutes sur des avis mitigés, dont la fin contredit
le début : « Se casse au bout de deux utilisations à la livraison, mais finalement excellent rapport
qualité prix » est positif, mais le modèle le classe négatif.
Le modèle additionne le poids des mots et des paires de mots sans savoir où ils se trouvent dans la
phrase : il ne voit donc pas que c'est la partie après « mais finalement » qui donne le verdict.
Pour corriger ces erreurs, il faudrait une représentation qui tienne compte de l'ordre et du contexte,
comme des embeddings de phrase ; en attendant, un avis à faible confiance doit être relu par un agent.

Les termes les plus influents (`python src/expliquer.py`) comprennent des mots porteurs de sentiment, comme
« cassé », mais aussi des mots-outils, « je », « en » ou « au » : le modèle a appris des tournures du jeu de
démonstration, pas seulement le sentiment.
