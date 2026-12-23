# TP5 : MLflow et DVC, rapport

## Adaptation à notre application

Le kit du TP classe les avis en trois sentiments ; notre application en a deux (`positive`, `negative`). Nos
scores diffèrent donc de ceux de l'énoncé. Le pipeline entraîne un **candidat** (`models/candidat.joblib`)
sans toucher au modèle servi par l'API (`models/sentiment.joblib`) : les TP précédents restent valides.

L'étape `prepare` a révélé un défaut du TP2 : le jeu de démonstration ne contient que 192 avis différents sur
290, et 27 des 58 avis de test figuraient aussi à l'entraînement. Le F1 de 0,879 était donc trop flatteur ;
sans doublons, la même configuration obtient 0,791.

## Les trois expériences

144 avis d'entraînement, 48 de test, `min_df = 2`, graine 42.

| n-gramme | Vocabulaire | F1 macro | Rappel négatif | Run MLflow |
| --- | ---: | ---: | ---: | --- |
| 1-1 | 112 | 0,7496 | 0,7391 | `739297b496de4de68d99b04dcdf40b4f` |
| 1-2 (référence) | 274 | 0,7913 | 0,7826 | `1bee6dc074b4482fbdd0969e8db6c188` |
| 1-3 (champion) | 463 | 0,8333 | 0,8696 | `0f2bf08c99a14ea0b9629f2528dddc38` |

**Seuil `min_f1` = 0,80** : il écarte les configurations à un et deux mots et laisse passer un modèle
nettement meilleur que le hasard (0,50). Avec 48 avis de test, un seul avis change le score d'environ 0,02 :
un seuil plus précis n'aurait pas de sens.

## Réponses aux questions

**1. Pourquoi le F1 macro ?** Il donne le même poids à chaque classe. Avec 95 avis positifs et 5 négatifs, un
modèle qui répond toujours « positif » a 95 % d'exactitude, mais un F1 macro d'environ 0,49 : il ne trouve
aucun avis négatif, alors que c'est notre besoin.

**2. Le meilleur modèle ?** Celui à trois mots (0,8333), à l'inverse de l'énoncé où un seul mot gagne. Nos
avis viennent de phrases types qui se répètent en partie : les suites de trois mots, comme « mais finalement excellent », y sont fréquentes et capturent un peu l'ordre des mots. Ce résultat ne se généralise pas : l'écart
entre 1-2 et 1-3 n'est que de 2 avis sur 48, et sur un petit jeu plus varié ces suites seraient trop rares.

**3. Où trouver les informations dans MLflow ?** Dans la page du run : paramètres et métriques dans
« Overview », `candidat_metrics.json` dans « Artifacts ». Modèle du meilleur run :
`models:/m-cbb140170ae648c4a46581337f09281e`.

**4. Le rôle de l'alias `champion` ?** C'est un nom stable qui désigne la version à servir. Le code charge
`models:/sentiment@champion` sans connaître son numéro. Pour déployer une nouvelle version, ou revenir à la
précédente, on déplace l'alias sans modifier ni relivrer le code.

**5. Pourquoi un code de retour non nul ?** Avec un seuil à 0,85, `promote.py` affiche « Refusé : F1 0.8333 <
seuil 0.85 » et renvoie 1. Une CI considère alors l'étape comme échouée et s'arrête : le modèle insuffisant
n'est pas déployé.

**6. Que contient `demo_reviews.csv.dvc` ?** Le nom du fichier, sa taille (24 721 octets) et son empreinte MD5
(`02c2fbc7…`). Git suit ce petit texte, qui désigne une version exacte des données ; le contenu est dans le
cache DVC et dans le stockage distant.

**7. Après suppression, `dvc pull` ?** Dans une copie du dépôt, nous avons retiré le CSV et le cache : `dvc
pull` a restauré un fichier identique octet pour octet. Le stockage distant joue pour les données le rôle de
GitHub pour le code : chacun récupère la version indiquée par le commit. Le nôtre est un dossier local
(`C:/dvc-remote`) ; une vraie équipe utiliserait un serveur ou un stockage partagé.

**8. `deps`, `params`, `outs`, `metrics` ?** `deps` : les fichiers lus (code et données). `params` : les
valeurs lues dans `params.yaml`. `outs` : les fichiers produits, mis en cache. `metrics` : des sorties
chiffrées, comparables avec `dvc metrics`. Si on modifie `src/train.py`, seule l'étape `train` est relancée.

**9. `min_df` de 2 à 3 ?** Seule `train` est réexécutée, car `min_df` n'est déclaré que dans cette étape ; DVC
affiche « Stage 'prepare' didn't change, skipping ». Le F1 reste à 0,7913 chez nous.

**10. Les lignes de `dvc exp show` ?** La branche (`main` chez nous, `master` dans l'énoncé) montre l'état
commité : 0,7913. `workspace` montre les fichiers actuels : `dvc exp run` y a appliqué `ngram_max = 3` et son
résultat, d'où 0,8333. `git checkout params.yaml dvc.lock models/candidat_metrics.json` puis `dvc checkout`
reviennent à la référence.

## Difficultés rencontrées

| Problème | Cause | Correction |
| --- | --- | --- |
| `dvc push` n'envoyait pas `demo_reviews.csv`, sans erreur | DVC lit la règle `data/*` du `.gitignore` comme « ignorer tout le dossier » | `data/?*`, équivalent pour Git |
| mypy ne démarre plus après l'installation de DVC 3.55 | versions opposées de `pathspec` | DVC 3.67 |
| MLflow 3.4 échoue à l'import | SQLAlchemy 2.1 incompatible | `sqlalchemy==2.0.*` |

## Tests

`tests/test_mlops.py` couvre la préparation, le suivi, la promotion et la cohérence de `dvc.yaml`, dont les deux
exercices : `ngram_max` inférieur à 1 refusé, et graine de `params.yaml` présente dans le run.

```text
$ pytest -q
1 failed, 113 passed, 4 xfailed
```

Le seul échec, `test_each_member_has_committed`, attend le commit d'un deuxième membre. Les 4 `xfailed` sont
les erreurs déclarées du jeu d'or (TP4).
