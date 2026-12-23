# Semaine 6 : le paquet, notes du binôme

## 1. Pourquoi le modèle n'est-il pas dans la roue ? Comment le paquet le trouve-t-il ?

Le code et le modèle ne changent pas au même rythme : on peut réentraîner le modèle sans republier le code.
La roue ne contient que `api`, `sentiment_app` et `ui`, soit environ 12 Ko. Le paquet lit le chemin du
modèle dans la variable `SENTIMENT_MODELE` ; sans elle, il cherche `models/sentiment.joblib` à la racine du
dépôt.

## 2. Qu'est-ce qui a changé dans api/model.py quand predict() est entré dans le paquet, et pourquoi est-ce mieux ?

L'API ajoutait `src/` à `sys.path` avant d'importer `predict`, ce qui ne marchait que dans le dépôt et
obligeait à faire taire ruff. Elle écrit maintenant `from sentiment_app.predict import predict`, un import
ordinaire, valable dans le dépôt comme après `pip install`. `src/predict.py` renvoie au même module : les
anciens scripts et tests fonctionnent toujours.

## 3. La roue installée hors du dépôt : qu'a-t-il fallu lui fournir, et pourquoi scikit-learn est-il épinglé dans pyproject.toml ?

Dans un environnement neuf, `pip` a installé seul les dépendances déclarées. Il a seulement fallu fournir le
modèle : sans `SENTIMENT_MODELE`, `sentiment predict` répond « modèle introuvable » avec le code 1 ; avec la
variable, il répond `POSITIVE`, 0,777, comme dans le dépôt, et `sentiment serve` lance l'API.
scikit-learn est épinglé en 1.5 car le fichier joblib contient des objets internes de scikit-learn : une
autre version peut ne pas savoir les relire.
