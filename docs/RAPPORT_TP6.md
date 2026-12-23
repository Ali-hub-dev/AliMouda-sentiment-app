# Rapport de TP6 : conteneuriser l'API et la déployer avec Docker Compose

Ali Mouda, projet individuel, 23 décembre 2026. Windows 11, Docker 29.1.2, Compose 2.40.3.

## 1. Mesures

| Mesure | Valeur | Contrôle |
| --- | ---: | --- |
| Contexte envoyé, v1 sans `.dockerignore` | 1,19 Go | T3 |
| Contexte envoyé, v1 avec `.dockerignore` | 2,62 Ko | T3 |
| `.env` visible dans l'image construite sans `.dockerignore` | oui | T3 |
| Taille de cette image, avec `.venv` et `.git` | 2,38 Go | T3 |
| Taille de la v1 | 760 Mo | T4 |
| v1 à froid | 240,5 s | T4 |
| v1 après modification de `api/main.py` | 310,8 s | T4 |
| Taille de la v2 | 590 Mo | T5 |
| v2 à froid | 250,4 s | T5 |
| v2 après modification de `api/main.py` | **7,1 s** | T5 |
| v2 après modification de `requirements-api.txt` | 244,0 s | T5 |
| Taille de la v3, en deux étapes | 607 Mo | T7 |
| v3 à froid | 234,6 s | T7 |

« À froid » : avec `--no-cache`. Ces durées comprennent le téléchargement des bibliothèques sur une connexion
lente : elles dépassent celles de l'énoncé et varient d'un essai à l'autre. L'objectif de moins de 5 s après une
modification du code n'est donc pas tout à fait atteint (7,1 s), mais l'installation est bien reprise du cache.

## 2. Test de réception

```text
$ python scripts/smoke_test.py --no-build --keep      (réponses JSON abrégées)
== Test de réception TP6 ==
1) Démarrage : docker compose up -d --wait
  [OK    ] docker compose up --wait (services healthy)
2) API
  [OK    ] GET /health répond 200 (code 200)
  [OK    ] l'API annonce son modèle ({"status":"OK","model":"tfidf-logreg (TP2, models/sentiment.joblib)"})
  [OK    ] POST /predict avis positif (pas NEGATIVE) ({"label":"POSITIVE","score":0.777, ...)
  [OK    ] POST /predict avis négatif (pas POSITIVE) ({"label":"NEGATIVE","score":0.7465, ...)
  [OK    ] POST /predict texte vide refusé (422) (code 422)
3) Interface
  [OK    ] Streamlit répond (/_stcore/health) (code 200)
4) Hygiène de l'image
  [OK    ] l'API ne tourne pas en root (uid 10001)
  [OK    ] aucun .env dans l'image

Résultat : 9/9 vérifications réussies
```

## 3. Expériences

| Essai | Observation |
| --- | --- |
| API sans le volume du modèle (T6) | `FileNotFoundError: modèle introuvable : /models/sentiment.joblib`, puis arrêt immédiat |
| Serveur sur `127.0.0.1` dans le conteneur (T6) | `/health` répond 200 depuis le conteneur, réponse vide depuis le poste (curl 52) |
| Mauvais `MODEL_PATH` dans Compose (T9) | l'API redémarre en boucle ; `ui` reste à l'état `Created`, jamais démarrée |
| `UVICORN_LOG_LEVEL=warning` (T10) | conteneur recréé avec la même image ; les lignes d'accès `GET /health` disparaissent |
| Profil `tracking` (T11) | MLflow absent par défaut ; avec le profil, réponse 200 après une vingtaine de secondes |

## 4. Réponses aux questions

**Q1. Cache.** Docker réutilise une couche si son instruction et les fichiers copiés n'ont pas changé ; dès
qu'une couche change, toutes les suivantes sont refaites. Dans la v1, `COPY . .` précède `pip install` : un
commentaire dans `api/main.py` invalide la copie, donc l'installation (310,8 s). Dans la v2,
`requirements-api.txt` est copié seul avant l'installation, et le code après : seule la copie du code est refaite
(7,1 s). Si on modifie `requirements-api.txt`, la couche d'installation est invalidée et tout est réinstallé
(244,0 s).

**Q2. Réseau.** (a) Dans un conteneur, `127.0.0.1` désigne le conteneur lui-même : le port publié par Docker
arrive par son interface réseau, que le serveur n'écoute pas. Notre essai le montre : 200 à l'intérieur, rien
depuis le poste. `0.0.0.0` fait écouter toutes les interfaces. (b) Dans `ui`, `localhost` serait le conteneur de
la page, où aucune API ne tourne. Compose place les services sur un même réseau, où chacun se joint par son nom,
d'où `http://api:8000`.

**Q3. Multi-étapes.** Non : la v3 fait 607 Mo et la v2 590 Mo. L'essentiel de l'image, ce sont les
bibliothèques (scikit-learn, SciPy, NumPy), nécessaires à l'exécution : la deuxième étape les recopie toutes, avec
en plus l'environnement virtuel et son propre pip. Le gain de 170 Mo entre la v1 et la v2 vient surtout du cache
de pip, qui n'est plus conservé : 77 Mo mesurés dans l'image, comptés deux fois, car la taille affichée par Docker
Desktop additionne les couches compressées et leur contenu décompressé. Deux étapes réduisent fortement la taille quand la construction demande des outils
inutiles ensuite, comme un compilateur C ou Node.js.

**Q4. Modèle en volume.** Avantages : on change de modèle sans reconstruire l'image, et l'image reste légère et
réutilisable. Inconvénients : l'image ne suffit pas à elle seule, il faut fournir le bon fichier sur chaque machine ;
et rien ne garantit que le code et le modèle vont ensemble, par exemple pour la version de scikit-learn.
J'embarquerais le modèle pour un déploiement sur plusieurs serveurs : une étiquette d'image désigne alors un
couple code et modèle testé, facile à remettre en cas de problème.

**Q5. Hygiène et secrets.** Sans `.dockerignore`, `.env` se trouvait dans l'image : toute personne qui la
télécharge peut lire les clés, même si un `RUN rm` les supprime ensuite, car la couche reste. L'image contenait
aussi `.git`, donc tout l'historique, et `.venv`, un environnement Windows inutile sous Linux : 2,38 Go au lieu de
760 Mo. Je fournirais une clé secrète à l'exécution, par un secret Compose ou une variable lue dans un `.env` non
versionné, jamais par `ENV`, `ARG` ou `COPY`.

## 5. Difficultés rencontrées

| Symptôme | Cause | Correction |
| --- | --- | --- |
| `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` | Docker Desktop n'était pas démarré | le lancer et attendre qu'il soit prêt |
| 3,2 Go libres sur C:, trop peu pour construire | fichiers d'échange WSL oubliés dans le dossier temporaire | suppression de ces fichiers : 12 Go récupérés |
| Port 5000 déjà utilisé | le MLflow d'un autre projet | `MLFLOW_PORT=5001` dans `.env`, sans toucher à Compose |
| `requirements.txt` trop lourd pour l'image | il contient les outils de tout le semestre, dont PyTorch | `requirements-api.txt` et `requirements-ui.txt`, y compris pour mesurer la v1 |

## 6. Choix par rapport à l'énoncé

Compose transmet `UVICORN_LOG_LEVEL` à l'API au lieu de lui donner tout le fichier `.env` : la clé `API_KEY`
n'entre pas dans le conteneur, et la pile démarre même sans `.env`. MLflow n'est publié que sur `127.0.0.1`, car il
n'a pas de mot de passe. L'extension facultative (image autonome) n'a pas été faite.
