# Rapport de TP8 : orchestrer l'entraînement avec Kubeflow Pipelines

Ali Mouda, projet individuel. Windows 11, Docker 29.1.2, image `tp8-kfp` (Python 3.12, KFP 2.18.3).

Le pipeline prépare les données, compare plusieurs modèles, garde le meilleur, puis le promeut ou signale un refus.
Il utilise les données du kit, en trois sentiments : ses scores se comparent à ceux de l'énoncé du TP5, pas à ceux
de notre application, qui en a deux.

## T1 : sortie du pipeline au seuil 0,80

```text
train : 217 avis, test : 73 avis
ngram_max = 1 : F1 macro = 0.8445
ngram_max = 2 : F1 macro = 0.8368
ngram_max = 3 : F1 macro = 0.7693
Meilleur F1 : 0.8445
Modèle promu (F1 = 0.8445)
Durée : 9.4 s (seuil 0.8, cache inactif)
```

Les trois F1 sont ceux de l'énoncé du TP5. Le modèle à un seul mot gagne : sur 217 avis, les suites de mots plus longues sont
trop rares pour aider. Le modèle promu est le fichier `champion`, dans le dossier `promouvoir` de `local_outputs`.

## T2 : graphe du pipeline

Dépendances lues dans `pipeline.yaml` (`dependentTasks`), avec la branche de refus ajoutée au T5 :

```mermaid
flowchart LR
    P[preparer] --> E1[entrainer<br>ngram_max = 1]
    P --> E2[entrainer<br>ngram_max = 2]
    P --> E3[entrainer<br>ngram_max = 3]
    P --> E4[entrainer<br>ngram_max = 4]
    E1 --> C[choisir]
    E2 --> C
    E3 --> C
    E4 --> C
    C --> S{F1 ≥ seuil ?}
    S -->|oui| M[promouvoir]
    S -->|non| R[signaler_refus]
```

La boucle dépend de `preparer`, `choisir` dépend de la boucle, et la condition dépend de `choisir`. Aucune flèche ne
relie les essais : un cluster pourrait les lancer en même temps. Avant modification, le fichier contient quatre
lignes `image:`, une ligne `condition:` et la liste `raw: '[1, 2, 3]'`. Compiler n'entraîne rien : cela écrit
seulement la description du pipeline.

## T3 : seuil à 0,85, avant l'étape de refus

```text
ngram_max = 1 : F1 macro = 0.8445
ngram_max = 2 : F1 macro = 0.8368
ngram_max = 3 : F1 macro = 0.7693
Meilleur F1 : 0.8445
Pipeline 'sentiment-app' finished with status SUCCESS
Durée : 8.4 s (seuil 0.85, cache inactif)
```

Aucun modèle n'est promu, et le code de retour est 0. `SUCCESS` veut dire que les étapes prévues se sont bien
déroulées, pas qu'un modèle a été livré. En production, ce silence est gênant : l'équipe croit avoir un nouveau
modèle alors que l'ancien sert toujours, et une baisse de qualité peut durer sans que personne ne la voie. Au TP5,
`promote.py` renvoyait 1, ce qui arrêtait la chaîne.

## T4 : durées avec le cache

| Lancement | Durée | Étapes exécutées |
| --- | ---: | --- |
| Premier | 8,9 s | toutes |
| Deuxième, rien n'a changé | 0,1 s | aucune |
| Troisième, `ngram_max = 4` ajouté | 3,2 s | le nouvel essai, `choisir`, `promouvoir` |

Une étape est réutilisée si son code et ses entrées n'ont pas changé. Au troisième lancement, `preparer` et les
trois premiers essais sont repris du cache ; `choisir` reçoit une liste plus longue, donc il est relancé. Le quatrième
essai obtient 0,7564 et ne change pas le modèle retenu.

## T5 : signaler le refus

```python
@dsl.component(base_image=IMAGE)
def signaler_refus(f1: float, seuil: float):
    """Rend le refus visible : sans cette étape, le pipeline finit en SUCCESS sans rien dire."""
    print(f"Refus : F1 = {f1:.4f}, sous le seuil {seuil:.2f}")
```

```python
    with dsl.If(choix.outputs["Output"] >= seuil):
        promouvoir(candidat=choix.outputs["meilleur"], f1=choix.outputs["Output"])
    with dsl.Else():
        signaler_refus(f1=choix.outputs["Output"], seuil=seuil)
```

| Seuil | Fin de la sortie | Durée |
| ---: | --- | ---: |
| 0,85 | `Refus : F1 = 0.8445, sous le seuil 0.85` | 10,8 s |
| 0,80 | `Modèle promu (F1 = 0.8445)` | 11,1 s |

Les deux messages ne s'affichent jamais ensemble : l'autre branche est ignorée
(`condition evaluated to False`). Après recompilation, `pipeline.yaml` contient cinq lignes `image:` et deux lignes
`condition:`, la seconde étant la négation de la première.

**Limite.** Le refus est écrit, mais le pipeline finit toujours en `SUCCESS`. Pour prévenir vraiment quelqu'un,
cette étape devrait envoyer une alerte ; elle pourrait aussi échouer volontairement, si un refus doit bloquer la suite.

## Discussion

**Orchestrer ou tracer ?** Kubeflow décide quelle étape lancer, dans quel ordre, et transmet les résultats. MLflow
enregistre ce qui s'est passé : paramètres, scores, versions du modèle. Les deux se complètent.

**Kubeflow ou DVC ?** Les deux décrivent un graphe et ne refont pas ce qui n'a pas changé. `dvc repro` rejoue des
commandes sur un poste et relie les résultats à un commit Git. Kubeflow exécute chaque étape dans son conteneur, peut
répartir les essais sur plusieurs machines et choisir une branche selon un résultat.

**Pourquoi les imports dans la fonction ?** Chaque composant est exécuté seul, sans le reste du fichier. Un import
placé en haut n'existe pas pour lui, d'où une `NameError`. Rien n'est partagé en mémoire : un score passe comme
paramètre, un modèle comme fichier (artefact).

**Faut-il Kubeflow pour une entreprise de dix modèles ?** Probablement, si ces modèles sont réentraînés souvent par
plusieurs équipes : elles partageraient les mêmes étapes, les essais tourneraient en parallèle et chaque refus serait
suivi au même endroit. Il faut toutefois une équipe qui maîtrise Kubernetes, ou un service géré.

**Et pour sentiment-app ?** Non. Un seul modèle, une personne, et un entraînement complet de 9 secondes : `dvc repro`,
MLflow et la CI suffisent. L'administration d'un cluster coûterait bien plus que ce qu'elle ferait gagner. Je
changerais d'avis si l'entraînement durait des heures, ou devait se relancer chaque nuit.

## Reproduire

Docker Desktop démarré, depuis le dossier `tp8` :

```powershell
docker build -t tp8-kfp .
docker run --rm -v "${PWD}:/app" tp8-kfp python lancer.py
docker run --rm -v "${PWD}:/app" tp8-kfp python lancer.py 0.85
docker run --rm -v "${PWD}:/app" tp8-kfp python pipeline.py
```
