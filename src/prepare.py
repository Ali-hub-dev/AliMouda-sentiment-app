#!/usr/bin/env python
"""Étape « prepare » du pipeline DVC : nettoie, dédoublonne et découpe les avis.

Le jeu de démonstration contient des avis répétés mot pour mot. Sans dédoublonnage, un même
avis se retrouve à l'entraînement et au test, et le score est trop flatteur.

Usage : python src/prepare.py data/demo_reviews.csv
Produit : data/prepared/train.csv et data/prepared/test.csv
"""
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "data" / "prepared"


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les blancs autour des avis, puis les avis vides et les doublons."""
    propre = df.dropna(subset=["review", "label"]).copy()
    propre["review"] = propre["review"].str.strip()
    propre = propre[propre["review"] != ""]
    return propre.drop_duplicates(subset="review").reset_index(drop=True)


def preparer(df: pd.DataFrame, test_size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpage stratifié : mêmes proportions de classes dans les deux jeux, aucun avis commun."""
    propre = nettoyer(df)
    train, test = train_test_split(
        propre, test_size=test_size, random_state=seed, stratify=propre["label"]
    )
    return train, test


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    params = yaml.safe_load((RACINE / "params.yaml").read_text(encoding="utf-8"))["prepare"]
    train, test = preparer(pd.read_csv(sys.argv[1]), params["test_size"], params["seed"])
    SORTIE.mkdir(parents=True, exist_ok=True)
    # Fins de ligne fixes : la même empreinte DVC sous Windows et sous Linux
    train.to_csv(SORTIE / "train.csv", index=False, lineterminator="\n")
    test.to_csv(SORTIE / "test.csv", index=False, lineterminator="\n")
    print(f"train : {len(train)} avis, test : {len(test)} avis -> data/prepared")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
