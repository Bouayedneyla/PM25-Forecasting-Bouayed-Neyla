"""Métriques (RMSE, MAE, R2...), intervalles bootstrap et tests de Wilcoxon."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from config import RESULTS

def metrics(o, p, b):
    e = o - p; pos = o > 0
    rmse, mae = np.sqrt(np.mean(e**2)), np.mean(np.abs(e))
    return dict(rmse=rmse, mae=mae, r2=1 - np.sum(e**2) / np.sum((o - o.mean())**2),
                mape=100 * np.mean(np.abs(e[pos]) / o[pos]),
                smape=100 * np.mean(2 * np.abs(e) / (np.abs(o) + np.abs(p) + 1e-8)),
                nrmse=rmse / o.mean(), mase=mae / np.mean(np.abs(o - b)))

def boot(o, p, b, n=2000):
    rng = np.random.default_rng(42)
    out = [metrics(o[i], p[i], b[i]) for i in (rng.integers(0, len(o), len(o)) for _ in range(n))]
    return {k: np.percentile([m[k] for m in out], [2.5, 97.5]) for k in out[0]}

def _test(name, unit, scheme, a, b):
    d = a - b
    stat, p = wilcoxon(a, b)
    return dict(comparison=name, unit=unit, cv_scheme=scheme, metric="rmse", n_pairs=len(d),
                mean_a=a.mean(), mean_b=b.mean(), mean_diff=d.mean(), statistic=stat, p_value=p)


def compare():
    """Écrit results/comparisons.csv à partir des résultats déjà enregistrés."""
    rows = []
    # 1) Test 2025+ : RMSE par station, BiLSTM contre persistance
    t = pd.read_csv(RESULTS / "test_predictions.csv")
    per = t.groupby("id").apply(lambda g: pd.Series(dict(
        a=np.sqrt(np.mean((g.target - g.prediction) ** 2)),
        b=np.sqrt(np.mean((g.target - g.persistence) ** 2)))))
    rows.append(_test("bilstm_pm25 vs persistence_pm25", "station (test)", "temporal", per.a, per.b))
    # 2) Validation croisée : RMSE par fold (5 paires seulement : p minimale = 0.0625)
    r = pd.read_csv(RESULTS / "results.csv")
    r = r[(r.metric == "rmse") & (r.dataset_split == "validation") & (r.cv_fold >= 0)
          & r.robustness_variant.isna() & (r.train_size == 1)
          & ~r.notes.fillna("").str.startswith("training-size")]
    for scheme, g in r.groupby("cv_scheme"):
        w = g.pivot_table(index="cv_fold", columns="model_id", values="value")
        for other in w.columns.drop("bilstm_pm25"):
            rows.append(_test(f"bilstm_pm25 vs {other}", "fold", scheme, w.bilstm_pm25, w[other]))
    out = pd.DataFrame(rows)
    # correction de Holm pour les comparaisons multiples
    order = np.argsort(out.p_value.values)
    adj = np.maximum.accumulate(out.p_value.values[order] * np.arange(len(out), 0, -1))
    out.loc[out.index[order], "p_holm"] = np.minimum(adj, 1)
    out.to_csv(RESULTS / "comparisons.csv", index=False)
    return out
