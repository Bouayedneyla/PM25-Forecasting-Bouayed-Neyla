"""Baselines, metrics, bootstrap CIs, required CSV files and figures."""
import json, hashlib, platform, datetime as dt
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ROOT, RESULTS, FIGURES, CACHE
from features import load
from test_evaluation import metrics, boot

d, _ = load()
y = d.target.values.astype(float)
R, F, C = RESULTS, FIGURES, CACHE
HW = "CPU Intel Xeon 2.10GHz (container); no GPU"

# persistence: last value of the station strictly before day t
s = d.sort_values(["id", "date"], kind="stable")
pers = s.groupby("id").target.shift(1).reindex(d.index).values

def base_pred(ev, tr):
    p = pers[ev].copy(); p[np.isnan(p)] = y[tr].mean(); return p

def get(name):
    z = np.load(C / f"{name}.npz"); return z, json.load(open(C / f"{name}.json"))

rows, folds_vals = [], {}
def add(mid, split, scheme, fold, o, p, b, meta=None, ci=True, **extra):
    m = metrics(o, p, b); cis = boot(o, p, b, 2000) if ci else {}
    group = "baseline" if mid.startswith("persistence") else "G17"
    for k, v in m.items():
        row = dict(model_id=mid, model_group=group, model_family="baseline" if group == "baseline" else "neural",
            dataset_split=split, cv_scheme=scheme,
            cv_purpose={"temporal": "selection", "spatial": "generalization"}.get(scheme, "diagnostic"),
            cv_repetition=0, cv_fold=fold, niveau="global" if fold == -1 else "fold", metric=k,
            is_primary=k == "rmse", value=v, ci_lower=cis[k][0] if ci else np.nan,
            ci_upper=cis[k][1] if ci else np.nan, n_samples=len(o), train_size=1.0, horizon_step=1,
            baseline_metric_value=np.mean(np.abs(o - b)) if k == "mase" else np.nan,
            random_state=42, hardware=HW,
            fold_file=f"folds_{'standard' if scheme=='random_diagnostic' else scheme}.json")
        if meta:
            row.update(seed_group="seed_set_A", fit_time_sec=meta["fit_time_sec"],
                search_time_sec=meta["search_time_sec"], inference_time_sec=meta["inference_time_sec"],
                model_size_mb=meta["model_size_mb"], n_parameters=meta["n_parameters"],
                n_features=meta["n_features"], notes="log1p+standard target; train-only median imputation; missing indicators")
        row.update(extra); rows.append(row)
    return m

SCHEMES = [("temporal", "temporal", "bilstm_pm25"), ("spatial", "spatial", "bilstm_pm25"),
           ("spatialnopm", "spatial", "bilstm_nopm_pm25"), ("random", "random_diagnostic", "bilstm_pm25")]
for prefix, scheme, mid in SCHEMES:
    for k in range(5):
        z, meta = get(f"{prefix}_{k}"); ev, tr = z["ev"], z["tr"]; b = base_pred(ev, tr)
        folds_vals.setdefault((mid, scheme, "validation"), []).append(add(mid, "validation", scheme, k, y[ev], z["p_ev"], b, meta))
        folds_vals.setdefault((mid, scheme, "train"), []).append(add(mid, "train", scheme, k, y[tr], z["p_tr"], base_pred(tr, tr), meta, ci=False))
        if prefix in ("temporal", "spatial", "random"):
            folds_vals.setdefault(("persistence_pm25", scheme, "validation"), []).append(add("persistence_pm25", "validation", scheme, k, y[ev], b, b))

rng = np.random.default_rng(42)
for (mid, scheme, split), L in folds_vals.items():
    for k in L[0]:
        v = np.array([m[k] for m in L])
        lo, hi = np.percentile(rng.choice(v, (2000, len(v))).mean(1), [2.5, 97.5])
        base = dict(next(r for r in rows if r["model_id"] == mid and r["cv_scheme"] == scheme and r["dataset_split"] == split and r["metric"] == k))
        base.update(cv_fold=-1, niveau="global", value=v.mean(), std=v.std(ddof=1), ci_lower=lo, ci_upper=hi,
                    n_samples=sum(r["n_samples"] for r in rows if r["model_id"] == mid and r["cv_scheme"] == scheme and r["dataset_split"] == split and r["metric"] == k and r["cv_fold"] >= 0),
                    baseline_metric_value=np.nan)
        rows.append(base)

z, meta = get("test_seed42"); ev, tr = z["ev"], z["tr"]; b = base_pred(ev, tr); p = z["p_ev"]
add("bilstm_pm25", "test", "temporal", -1, y[ev], p, b, meta)
add("bilstm_pm25", "train", "temporal", -1, y[tr], z["p_tr"], base_pred(tr, tr), meta, ci=False, notes="final development fit")
add("persistence_pm25", "test", "temporal", -1, y[ev], b, b)
zn, mn = get("test_nopm"); add("bilstm_nopm_pm25", "test", "temporal", -1, y[ev], zn["p_ev"], b, mn)
for sd in (0, 1, 2):
    zz, mm = get(f"test_seed{sd}")
    add("bilstm_pm25", "test", "temporal", -1, y[ev], zz["p_ev"], b, mm, robustness_variant=f"seed_{sd}", random_state=sd, config_rank=1)
for f in (10, 25, 50, 75, 100):
    zz, mm = get("temporal_4" if f == 100 else f"size_{f}")
    add("bilstm_pm25", "validation", "temporal", 4, y[zz["ev"]], zz["p_ev"], base_pred(zz["ev"], zz["tr"]), mm,
        train_size=f / 100, notes="training-size sensitivity (most recent fraction)")
rob = json.load(open(R / "robustness.json"))
for key, v in rob.items():
    rank, var = key.split("|")
    rows.append(dict(model_id="bilstm_pm25", model_group="G17", model_family="neural", dataset_split="validation",
        cv_scheme="temporal", cv_purpose="selection", cv_repetition=0, cv_fold=-1, niveau="global", metric="rmse",
        is_primary=True, value=v["rmse"], n_samples=v["n"], train_size=1.0, horizon_step=1, config_rank=int(rank),
        robustness_variant=var, delta_vs_reference=v["rmse"] - rob[f"{rank}|reference"]["rmse"] if f"{rank}|reference" in rob else np.nan,
        random_state=42, hardware=HW, notes="robustness on development inner split"))
cols = ("model_id model_group model_family dataset_split cv_scheme cv_purpose cv_repetition cv_fold niveau metric is_primary value std "
        "ci_lower ci_upper n_samples train_size horizon_step forecast_origin baseline_metric_value config_rank robustness_variant "
        "delta_vs_reference random_state seed_group fit_time_sec search_time_sec inference_time_sec model_size_mb n_parameters "
        "n_trees hardware n_features fold_file notes").split()
res = pd.DataFrame(rows).reindex(columns=cols); res.to_csv(R / "results.csv", index=False)

hp = []
tuning = json.load(open(R / "tuning.json"))
for fold, name in [(k, f"temporal_{k}") for k in range(5)] + [(-1, "test_seed42")]:
    _, meta = get(name)
    for r, c in enumerate(meta["candidates"]):
        vals = dict(c, batch_size=256, patience=7, loss="mse", horizon=1, optimizer="adam",
                    epochs=meta["inner_epochs"][r], inner_val_rmse=meta["inner_scores"][r])
        hp += [dict(model_id="bilstm_pm25", model_group="G17", cv_repetition=0, cv_fold=fold, config_rank=r + 1,
                    is_selected=r == meta["selected"], hyperparameter=k, value=str(v)) for k, v in vals.items()]
pd.DataFrame(hp).to_csv(R / "hyperparameters.csv", index=False)

import keras, tensorflow, optuna, sklearn
stamps = [f.stat().st_mtime for f in C.glob("*.json")]
code = b"".join(f.read_bytes() for f in sorted((ROOT / "src").glob("*.py")))
pd.DataFrame([dict(model_id="bilstm_pm25", model_group="G17", description="BiLSTM, past 7/14 days, horizon 1 day",
    pipeline_hash=hashlib.sha256(code).hexdigest()[:12],
    library_versions=json.dumps({"tensorflow": tensorflow.__version__, "keras": keras.__version__, "optuna": optuna.__version__, "numpy": np.__version__, "pandas": pd.__version__}),
    python_version=platform.python_version(), hardware=HW, search_strategy="optuna_tpe", n_trials=tuning["n_trials"],
    search_space_id="G17_v1", fold_file="folds_temporal.json;folds_spatial.json;folds_standard.json",
    start_time=dt.datetime.fromtimestamp(min(stamps)).isoformat(timespec="seconds"),
    end_time=dt.datetime.fromtimestamp(max(stamps)).isoformat(timespec="seconds"), git_commit="", notes="seed 42")]).to_csv(R / "experiments.csv", index=False)

t = d.iloc[ev][["row_id", "date", "id", "sensor_name", "target"]].copy()
t["prediction"], t["persistence"] = p, b
t.to_csv(R / "test_predictions.csv", index=False)
mon = t.groupby(t.date.dt.to_period("M")).apply(lambda g: pd.Series(dict(n=len(g),
    rmse_bilstm=np.sqrt(np.mean((g.target - g.prediction)**2)), rmse_persistence=np.sqrt(np.mean((g.target - g.persistence)**2)))))
mon.to_csv(R / "test_monthly_rmse.csv")
lev = t.groupby(pd.cut(t.target, [-1, 12, 25, 50, 1e9], labels=["<=12", "12-25", "25-50", ">50"]), observed=False).apply(
    lambda g: pd.Series(dict(n=len(g), mean_bias=(g.prediction - g.target).mean(), rmse=np.sqrt(np.mean((g.target - g.prediction)**2)))))
lev.to_csv(R / "test_error_by_level.csv")

def save(n): plt.tight_layout(); plt.savefig(F / n, dpi=160); plt.close()
ax = mon[["rmse_bilstm", "rmse_persistence"]].plot.bar(figsize=(9, 4)); ax.set_ylabel("RMSE (µg/m³)"); ax.set_title("Test RMSE by month"); save("test_monthly_rmse.png")
plt.figure(figsize=(5, 5)); plt.scatter(t.target, t.prediction, s=4, alpha=.3); m = max(t.target.max(), t.prediction.max()); plt.plot([0, m], [0, m], "k--")
plt.xlabel("Observed PM2.5"); plt.ylabel("Predicted PM2.5"); plt.title("Test set"); save("test_scatter.png")
q = res[(res.metric == "rmse") & (res.dataset_split == "validation") & (res.cv_fold >= 0) & res.robustness_variant.isna() & (res.train_size == 1) & ~res.notes.fillna("").str.startswith("training-size")]
q = q.assign(k=q.model_id + " / " + q.cv_scheme).pivot_table(index="cv_fold", columns="k", values="value")
ax = q.plot.bar(figsize=(9, 4.5)); ax.set_ylabel("RMSE (µg/m³)"); ax.legend(fontsize=7); save("cv_rmse_by_fold.png")
q = res[res.notes.fillna("").str.startswith("training-size") & (res.metric == "rmse")]
plt.figure(figsize=(6, 3.5)); plt.plot(q.train_size * 100, q.value, "o-"); plt.xlabel("Training data used (%)"); plt.ylabel("Validation RMSE"); save("robustness_plot.png")

g = res[(res.niveau == "global") & res.robustness_variant.isna() & res.metric.isin(["rmse", "mae", "r2", "mase"])]
print(g.pivot_table(index=["model_id", "cv_scheme", "dataset_split"], columns="metric", values="value").round(3))
print(mon.round(2)); print(lev.round(2)); print(len(rob), "robustness")
