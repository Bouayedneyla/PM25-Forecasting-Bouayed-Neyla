"""Optuna-TPE (50 trials, seed 42) on the inner split of temporal fold 0's TRAINING data only."""
import json, sys, time
import numpy as np
import optuna
from config import SEED, CACHE, RESULTS
from features import load, folds
from models import inner_search

d, X = load()
y = d.target.values.astype("float32")
train0 = folds("temporal")[0][0]
dates = d.date.values[train0]
cut = np.quantile(dates.astype("int64"), 0.85)
tr, va = train0[dates.astype("int64") <= cut], train0[dates.astype("int64") > cut]

def objective(trial):
    cfg = dict(hidden_size=trial.suggest_categorical("hidden_size", [32, 64, 128]),
               num_layers=trial.suggest_categorical("num_layers", [1, 2, 3]),
               dropout=trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3, 0.5]),
               learning_rate=trial.suggest_categorical("learning_rate", [1e-4, 5e-4, 1e-3]),
               window_size=trial.suggest_categorical("window_size", [7, 14]))
    score, ep, _ = inner_search(cfg, X, y, tr, va, max_epochs=40)
    trial.set_user_attr("best_epoch", ep)
    return score

study = optuna.create_study(direction="minimize", study_name="bilstm",
                            storage=f"sqlite:///{CACHE}/optuna.db", load_if_exists=True,
                            sampler=optuna.samplers.TPESampler(seed=SEED))
N, budget, t0 = 50, float(sys.argv[1]) if len(sys.argv) > 1 else 1e9, time.time()
while len([t for t in study.trials if t.state.name == "COMPLETE"]) < N and time.time() - t0 < budget:
    study.optimize(objective, n_trials=1)
done = [t for t in study.trials if t.state.name == "COMPLETE"]
print(len(done), "trials; best", study.best_value, study.best_params)
if len(done) >= N:
    top, seen = [], []
    for t in sorted(done, key=lambda t: t.value):
        if t.params not in seen:
            seen.append(t.params)
            top.append(dict(t.params, inner_rmse=t.value))
        if len(top) == 3:
            break
    json.dump({"top3": top, "n_trials": len(done), "n_inner_train": len(tr), "n_inner_val": len(va),
               "search_time_sec": sum(t.duration.total_seconds() for t in done)},
              open(RESULTS / "tuning.json", "w"), indent=1)
    study.trials_dataframe().to_csv(RESULTS / "optuna_trials.csv", index=False)
    print(top)
