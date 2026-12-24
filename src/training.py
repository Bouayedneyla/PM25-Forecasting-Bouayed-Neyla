"""Run every experiment as a cached, resumable job. Usage : python scripts/run_training.py [secondes]"""
import json, sys, time, pickle
import numpy as np
from config import CACHE, MODELS, RESULTS
from features import load, folds
from models import inner_search, refit, predict

d, X = load()
y = d.target.values.astype("float32")
dnum = d.date.values.astype("datetime64[D]").astype(int)
TOP = json.load(open(RESULTS / "tuning.json"))["top3"]
TOP = [{k: v for k, v in c.items() if k != "inner_rmse"} for c in TOP]
DEV = np.where(d.set.values != "test")[0]
TEST = np.where(d.set.values == "test")[0]

def split_inner(tr, scheme, seed=42):
    """15 % inner validation taken strictly inside the outer training data."""
    rng = np.random.default_rng(seed)
    if scheme == "temporal":
        m = dnum[tr] <= np.quantile(dnum[tr], 0.85)
    elif scheme == "spatial":
        ids = d.id.values[tr]
        held = rng.choice(np.unique(ids), max(1, int(0.15 * len(np.unique(ids)))), replace=False)
        m = ~np.isin(ids, held)
    else:
        m = rng.random(len(tr)) >= 0.15
    return tr[m], tr[~m]

def run(name, scheme, tr, ev, cands, seed=42, use_pm=True, save_model=False):
    out = CACHE / f"{name}.npz"
    if out.exists():
        return
    t0 = time.time()
    itr, iva = split_inner(tr, scheme)
    stage = CACHE / f"{name}.inner.json"      # checkpoint: inner search survives interruptions
    if stage.exists():
        search = json.load(open(stage))
    else:
        search = []
        for c in cands:
            cfg = dict(c, use_pm=use_pm)
            score, ep, hist = inner_search(cfg, X, y, itr, iva, seed=seed)
            search.append((score, ep, cfg, {k: [float(v) for v in h] for k, h in hist.items()}))
        json.dump(search, open(stage, "w"))
    best = int(np.argmin([s[0] for s in search]))
    _, ep, cfg, hist = search[best]
    model, pre, fit_time = refit(cfg, X, y, tr, ep, seed=seed)
    predict(model, pre, X[ev[:256]])
    t = time.time(); p_ev = predict(model, pre, X[ev]); inf_time = time.time() - t
    p_tr = predict(model, pre, X[tr])
    path = MODELS / f"{name}.keras"
    model.save(path)
    size = path.stat().st_size / 1e6
    if save_model:
        pickle.dump(pre.__dict__, open(MODELS / f"{name}_preprocessor.pkl", "wb"))
    else:
        path.unlink()
    meta = dict(cfg=cfg, selected=best, inner_scores=[s[0] for s in search],
                inner_epochs=[s[1] for s in search], candidates=cands, epochs=ep,
                fit_time_sec=fit_time, search_time_sec=time.time() - t0 - fit_time,
                inference_time_sec=inf_time, model_size_mb=size,
                n_parameters=model.count_params(), n_features=pre.transform(X[ev[:1]]).shape[2],
                history={k: [float(v) for v in h] for k, h in hist.items()})
    np.savez_compressed(out, ev=ev, p_ev=p_ev, tr=tr, p_tr=p_tr)
    json.dump(meta, open(CACHE / f"{name}.json", "w"))
    print(name, "rmse", round(float(np.sqrt(np.mean((y[ev] - p_ev) ** 2))), 3), "epochs", ep,
          "cand", best, f"{time.time()-t0:.0f}s", flush=True)

def jobs():
    T, S, R = folds("temporal"), folds("spatial"), folds("standard")
    for k, (tr, va) in enumerate(T):
        yield dict(name=f"temporal_{k}", scheme="temporal", tr=tr, ev=va, cands=TOP, save_model=True)
    yield dict(name="test_seed42", scheme="temporal", tr=DEV, ev=TEST, cands=TOP, save_model=True)
    for s in (0, 1, 2):
        yield dict(name=f"test_seed{s}", scheme="temporal", tr=DEV, ev=TEST, cands=TOP[:1], seed=s)
    yield dict(name="test_nopm", scheme="temporal", tr=DEV, ev=TEST, cands=TOP[:1], use_pm=False)
    for k, (tr, va) in enumerate(S):
        yield dict(name=f"spatial_{k}", scheme="spatial", tr=tr, ev=va, cands=TOP[:1])
        yield dict(name=f"spatialnopm_{k}", scheme="spatial", tr=tr, ev=va, cands=TOP[:1], use_pm=False)
    for k, (tr, va) in enumerate(R):
        yield dict(name=f"random_{k}", scheme="random", tr=tr, ev=va, cands=TOP[:1])
    tr, va = T[4]
    order = tr[np.argsort(dnum[tr], kind="stable")]
    for frac in (10, 25, 50, 75):      # most recent x % preceding the validation block
        sub = np.sort(order[-int(len(order) * frac / 100):])
        yield dict(name=f"size_{frac}", scheme="temporal", tr=sub, ev=va, cands=TOP[:1])

def robustness():
    """Top-3 configs, one step up/down, scored on the development inner split (never on test)."""
    itr, iva = split_inner(DEV, "temporal")
    path = RESULTS / "robustness.json"
    res = json.load(open(path)) if path.exists() else {}
    for r, c in enumerate(TOP):
        for v, change in [("reference", {}), ("hp_up", {"hidden_size": 64}),
                          ("hp_down", {"learning_rate": 5e-4})]:
            key = f"{r+1}|{v}"
            if key in res:
                continue
            if time.time() - T0 > BUDGET:
                return False
            score, ep, _ = inner_search(dict(c, **change), X, y, itr, iva)
            res[key] = dict(rmse=score, epochs=ep, cfg=dict(c, **change), n=len(iva))
            json.dump(res, open(path, "w"))
            print(key, score, flush=True)
    return True

if __name__ == "__main__":
    T0, BUDGET = time.time(), float(sys.argv[1]) if len(sys.argv) > 1 else 1e12
    for j in jobs():
        if (CACHE / f"{j['name']}.npz").exists():
            continue
        if time.time() - T0 > BUDGET:
            print("PAUSED"); break
        run(**j)
    else:
        if robustness():
            print("ALL DONE")
