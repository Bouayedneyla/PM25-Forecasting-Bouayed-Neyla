"""Génération des folds temporels, spatiaux et standard (sauvegardés en JSON dans folds/)."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GroupKFold, StratifiedKFold
from config import SEED, STEP1_DATA, CLEANED_DATA, FOLDS

TEST_START = "2025-01-01"


def temporal_split():
    """Ensembles training / validation / test et folds temporels."""
    df = pd.read_csv(STEP1_DATA, float_precision="round_trip")
    assert df["date"].is_monotonic_increasing          # fichier déjà trié par date
    df = df.reset_index(drop=True)

    dev = df[df["date"] < TEST_START]                  # 2016-2024
    dates = np.sort(dev["date"].unique())

    df["fold"], df["set"] = -1, "training"
    folds = []
    # Découpage sur les DATES uniques, avec 1 jour d'écart entre train et validation
    for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5, gap=1).split(dates)):
        tr_idx = dev.index[dev["date"].isin(dates[tr])]
        va_idx = dev.index[dev["date"].isin(dates[va])]
        df.loc[va_idx, ["fold", "set"]] = [k, "validation"]
        folds.append({"fold": k, "train_indices": tr_idx.tolist(), "validation_indices": va_idx.tolist()})
    df.loc[df["date"] >= TEST_START, "set"] = "test"

    df.insert(0, "row_id", df.index)
    cols = ["row_id", "date", "fold", "set"] + [c for c in df.columns if c not in ("row_id", "date", "fold", "set")]
    df[cols].to_csv(CLEANED_DATA, index=False, lineterminator="\r\n")
    with open(FOLDS / "folds_temporal.json", "w", newline="\r\n") as f:
        json.dump(folds, f, indent=2)
    print(df["set"].value_counts())


def spatial_and_standard_folds():
    """Folds par station et folds aléatoires stratifiés. Le test (2025+) n'entre dans aucun fold."""
    df = pd.read_csv(CLEANED_DATA)
    dev = df[df["set"] != "test"]

    def save(splitter, name, y=None, groups=None):
        folds = [{"fold": k,
                  "train_indices": dev["row_id"].iloc[tr].tolist(),
                  "validation_indices": dev["row_id"].iloc[va].tolist()}
                 for k, (tr, va) in enumerate(splitter.split(dev, y, groups=groups))]
        with open(FOLDS / name, "w", newline="\r\n") as f:
            json.dump(folds, f, indent=2)
        return folds

    spatial = save(GroupKFold(n_splits=5), "folds_spatial.json", groups=dev["id"])
    # Folds standard : aléatoires mais stratifiés par déciles de PM2.5 (même distribution dans chaque fold)
    deciles = pd.qcut(dev["target"], 10, labels=False)
    save(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), "folds_standard.json", y=deciles)

    # Contrôle anti-fuite : aucune station commune entre train et validation
    for f in spatial:
        assert not set(df["id"].iloc[f["train_indices"]]) & set(df["id"].iloc[f["validation_indices"]])
    print("Folds spatiaux et standard créés.")
