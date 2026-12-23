# Semaine 3 : l'API, notes du binôme

L'API sert le modèle de démonstration (F1 macro 0,879), le même que celui entraîné par la CI :
`models/metrics.json` décrit donc ce modèle. Les mesures sur Allociné restent dans `semaine2.md`.

## 1. Pourquoi l'API refuse-t-elle de démarrer sans `models/sentiment.joblib`, plutôt que de démarrer et de répondre 503 ?

Sans le fichier, nous avons observé `FileNotFoundError: models/sentiment.joblib absent : lancez python
src/train.py`, puis `Application startup failed` : le serveur s'arrête aussitôt. Une API sans modèle ne
pourrait répondre à aucun avis, et attendre n'y changerait rien. L'arrêt montre la panne à la personne
qui déploie, avec la commande à lancer, au lieu de la laisser découvrir par les clients. Le code 503
reste utile pour une indisponibilité passagère.

## 2. Un texte vide est refusé deux fois : par Pydantic, puis par `predict()`. Est-ce redondant ?

Non, les deux contrôles n'arrêtent pas les mêmes textes. Avec `""`, Pydantic refuse la requête avant
l'appel du modèle (`string_too_short`). Avec trois espaces, le texte a bien un caractère au moins : il
passe Pydantic, et c'est `predict()` qui le refuse (`texte vide`). De plus, `predict()` peut être appelée
sans l'API, par exemple en ligne de commande : elle doit donc se protéger elle-même.

Limite observée : les deux refus donnent bien 422, mais `detail` est une liste dans le premier cas et une
simple chaîne dans le second. Un client doit donc gérer deux formats pour la même erreur.
