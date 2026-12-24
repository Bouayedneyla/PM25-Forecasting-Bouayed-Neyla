"""Importance par permutation sur les modèles temporels sauvegardés, et stabilité du
classement entre folds (Spearman, Jaccard)."""
import itertools
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from config import SEED, MODELS, RESULTS
from features import load, folds, CHANNELS
from models import predict, rmse
from preprocessing import Preprocessor


def permutation_importance(model, pre, X, y, n_repeats=5, seed=SEED):
    """Hausse du RMSE quand on mélange une variable (fenêtre entière) entre les exemples."""
    rng = np.random.default_rng(seed)
    base = rmse(y, predict(model, pre, X))
    out = {}
    for c, name in enumerate(CHANNELS):
        if name == "pm25" and not pre.use_pm:
            continue
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, :, c] = X[rng.permutation(len(X)), :, c]
            scores.append(rmse(y, predict(model, pre, Xp)))
        out[name] = np.mean(scores) - base
    return out


def stability(table, k=5):
    """table : une ligne par variable, une colonne par fold."""
    rows = []
    for a, b in itertools.combinations(table.columns, 2):
        ta, tb = set(table[a].nlargest(k).index), set(table[b].nlargest(k).index)
        rows.append(dict(fold_a=a, fold_b=b, spearman=spearmanr(table[a], table[b])[0],
                         top_k=k, jaccard=len(ta & tb) / len(ta | tb)))
    return pd.DataFrame(rows)


def run():
    import keras
    d, X = load()
    y = d.target.values.astype("float32")
    imp = {}
    for k, (_, va) in enumerate(folds("temporal")):
        model = keras.models.load_model(MODELS / f"temporal_{k}.keras")
        with open(MODELS / f"temporal_{k}_preprocessor.pkl", "rb") as f:
            state = pickle.load(f)
        pre = Preprocessor(state["L"], state["use_pm"])
        pre.__dict__.update(state)
        imp[k] = permutation_importance(model, pre, X[va], y[va])
    table = pd.DataFrame(imp).rename_axis("feature")
    long = table.reset_index().melt("feature", var_name="cv_fold", value_name="rmse_increase")
    long.to_csv(RESULTS / "feature_importance.csv", index=False)
    stability(table).to_csv(RESULTS / "ranking_stability.csv", index=False)
