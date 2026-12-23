# Semaine 4 : tests approfondis et qualité, notes du binôme

## 1. Couverture

- Avant : 91 % de `api/`, lignes jamais exécutées dans `main.py` : 49, 77 à 79, 85 à 87.
- Ligne 49 : réponse 503 quand le modèle n'est pas chargé. Lignes 77 à 79 : réponse 500 quand le modèle
  tombe en panne. Lignes 85 à 87 : lancement direct du fichier par `python api/main.py`.
- Après : 98 % (97,75 %). Seul le lancement direct reste non exécuté ; aucune ligne n'est exclue de la mesure.

## 2. Défauts trouvés

| Symptôme | Test qui l'a révélé | Correction |
| --- | --- | --- |
| Un texte fait d'espaces reçoit bien 422, mais `detail` est une chaîne au lieu d'une liste | `test_frontieres_du_contrat[espaces]` | `field_validator` dans `api/schemas.py` : le schéma refuse, pas le modèle |
| Même défaut avec des blancs invisibles ; hypothesis a trouvé `'\x85'` | `test_propriete_texte_blanc_refuse` | Même règle `str.strip()` dans le schéma et dans `predict()` |
| Une `ValueError` interne du modèle répond 422, comme si le client était fautif, et montre le message interne | `test_modele_en_panne_repond_500[ValueError]` | Conversion en 422 retirée de `api/main.py` : toute panne répond 500 |
| Un texte de mots inventés est classé `NEGATIVE` | `test_texte_inconnu_du_modele_indetermine` | Verdict `INDETERMINE` sous le seuil, dans `api/model.py` |
| L'API démarre avec un modèle dont les classes ne sont pas celles du contrat | `test_classes_inattendues_refusent_de_demarrer` | Correspondance explicite, vérifiée au démarrage |

## 3. Seuil d'abstention

Un texte dont aucun mot n'est connu devient un vecteur TF-IDF nul : il ne reste que la constante de la
régression logistique, d'où une réponse à 52 %, presque un tirage au sort.

| Seuil | Avis traités | Exactitude | Erreurs | Vers un humain |
| ---: | ---: | ---: | ---: | ---: |
| 0,50 | 58 | 0,879 | 7 | 0 |
| 0,60 | 42 | 0,952 | 2 | 16 |
| 0,70 | 37 | 1,000 | 0 | 21 |

Seuil retenu : 0,60. 16 avis sur 58 (28 %) partent vers un humain et 5 erreurs sur 7 sont évitées. À 0,70
il n'y a plus d'erreur, mais 36 % des avis sont à relire. Avec 58 avis de test, ces chiffres restent
indicatifs.

## 4. Jeu d'or

- 20 avis, dont 7 difficiles : 8 justes, 8 abstentions, 4 erreurs franches déclarées.
- Les 4 erreurs portent sur une négation, une ironie et deux avis mitigés : le modèle pèse les mots sans
  comprendre leur ordre ni le ton. Sur les 13 avis faciles, il n'a aucune erreur franche mais s'abstient
  6 fois : son vocabulaire de 316 termes est petit. Il s'abstient aussi sur les 2 critiques de films.

## 5. Outils statiques

- Au départ : 11 remarques de ruff (imports, noms ambigus, `raise` sans `from`), aucune de mypy.
- Aucun des 5 défauts de la partie 2 n'avait été signalé. mypy était muet car `predict()` renvoyait un
  `dict` sans type ; avec `TypedDict` et `Literal`, il a refusé `.upper()`, qui renvoie un `str` quelconque.
- Ces outils vérifient la forme du code ; seuls les tests vérifient son comportement. Il faut les deux.

## 6. Biais

- Le modèle sert moins bien les avis avec un retournement : 10 justes sur 17 (0,588), contre 41 sur 41 pour les
  avis directs. La longueur n'est pas la cause : les 10 avis longs sans retournement sont tous justes.
- L'abstention protège le client, avec 2 erreurs restantes au lieu de 7, mais elle déplace le travail : 15 de ces
  17 avis partent vers un agent.
