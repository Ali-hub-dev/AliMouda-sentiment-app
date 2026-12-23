# Fiche modèle : sentiment-app

## Identité du modèle

Classifieur de sentiment du paquet `sentiment-app`, version 0.6.0. TF-IDF (mots et paires de mots) suivi d'une
régression logistique, entraîné le 23 décembre 2026 avec scikit-learn 1.5 sur le jeu de démonstration.

## Usage prévu

Aider les agents de la relation client à traiter d'abord les avis négatifs, parmi des avis courts en français
sur des achats en ligne. Le modèle trie la file ; l'agent lit l'avis et décide de la réponse.

## Usages exclus

- Répondre à un client, rembourser ou sanctionner un vendeur sans lecture humaine.
- Évaluer une personne, par exemple un employé cité dans un avis.
- Classer d'autres langues, des textes longs, ou des sujets médicaux ou juridiques.

## Données d'entraînement

232 avis d'entraînement et 58 de test, tirés de 290 avis générés par `src/make_demo.py` : 145 positifs, 145
négatifs, dont 100 mitigés et 30 neutres. Ces avis sont fictifs et construits à partir de phrases types :
seulement 192 sont différents. Ils ne couvrent ni les fautes d'orthographe, ni l'argot, ni la darija.

## Performances mesurées

Sur le jeu de test : F1 macro 0,879 et rappel des négatifs 0,931. Avec le seuil d'abstention de 0,60, l'API
répond à 42 avis sur 58 avec 2 erreurs ; les 16 autres partent vers un humain.

Ces chiffres sont optimistes : 27 des 58 avis de test figurent aussi à l'entraînement. Sans doublons, le F1 de
la même configuration est de 0,791 (`RAPPORT.md`).

## Limites connues

Les 7 erreurs du jeu de test sont des avis qui se retournent : « Taille trop petite et retour payant au
déballage, sauf que ensuite produit conforme à la description, très satisfait » est classé négatif. Sur les 20
avis du jeu d'or, le modèle fait 4 erreurs franches : une négation (« Je ne recommande pas ce produit »), une
ironie et deux avis mitigés. Il s'abstient sur 8 autres, car son vocabulaire est petit (316 termes).

## Biais mesurés

`python src/biais.py`, sur 58 avis :

| Groupe | Avis | Exactitude | Vers un humain |
| --- | ---: | ---: | ---: |
| Directs | 41 | 1,000 | 1 |
| Avec un retournement | 17 | 0,588 | 15 |

Les clients qui nuancent leur avis sont moins bien servis. La longueur n'est pas la cause : les 10 avis longs
sans retournement sont tous justes. Les effectifs sont petits, l'écart exact est donc incertain.

## Explicabilité

`python src/expliquer.py` montre les termes qui pèsent le plus : « cassé » et « facture » vers le négatif,
« service impeccable » et « en avance » vers le positif. Des mots-outils sans sentiment, « je », « en » et « au »,
pèsent aussi lourd : le modèle a retenu les tournures du jeu de démonstration.

## Conditions d'usage

Un humain relit tous les avis `INDETERMINE` avant toute réponse au client. Un agent contrôle aussi chaque
semaine un échantillon d'avis classés positifs, pour repérer les clients mécontents manqués. Aucune décision
concernant un client ne doit être prise sur la seule foi du modèle.

## Maintenance

Réentraîner avec `python src/train.py` quand les produits ou le vocabulaire des clients changent, ou si le
contrôle hebdomadaire montre plus d'erreurs. Garder scikit-learn 1.5 pour relire le modèle, mettre cette fiche à
jour, et indiquer un modèle placé ailleurs avec la variable `SENTIMENT_MODELE`.
