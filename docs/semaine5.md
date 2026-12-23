# Semaine 5 : l'interface, notes du binôme

## 1. Pourquoi l'interface n'importe-t-elle jamais `predict()` ni le fichier `.joblib` ?

L'interface ne connaît que l'adresse de l'API et le format de ses réponses. On peut donc réentraîner le
modèle ou changer le seuil sans toucher à la page, et toutes les règles (texte refusé, abstention) restent
à un seul endroit. La page peut aussi tourner sur une autre machine que le modèle, grâce à `API_URL`.

## 2. Que montre l'interface quand le modèle hésite, et pourquoi est-ce mieux qu'un verdict forcé ?

Pour « xqzvb wlkptr grombu », la page affiche « Je ne sais pas : à faire vérifier par un humain », 52 %, et
explique que la confiance est sous le seuil. Sans abstention, ce texte sans aucun sens serait annoncé
comme un avis négatif. L'agent sait donc quels avis relire, au lieu de se fier à un verdict presque tiré
au sort.

## 3. Que voit l'utilisateur quand l'API tombe ? Et le fichier `data/avis_exemple.csv` : combien d'avis partent vers un humain ?

API arrêtée, la page s'ouvre quand même et affiche « API injoignable : lancez d'abord uvicorn api.main:app »,
sans trace d'erreur technique. Sur les 6 avis du fichier d'exemple, 3 sont positifs, 2 négatifs et 1 part
vers un humain : « xqzvb wlkptr grombu ».

## Correction ajoutée au kit

Une cellule vide du CSV était lue par pandas comme `NaN`, puis envoyée à l'API comme le mot « nan » : elle
recevait un verdict au lieu d'un refus. La lecture est maintenant dans `client.lire_avis()`, qui garde les
textes vides et explique pourquoi un fichier est refusé (colonne `text` absente, encodage). Les tests sont
dans `tests/test_client.py`.
