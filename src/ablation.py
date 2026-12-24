"""Ablation : effet du retrait de l'historique de PM2.5 (modèle bilstm_nopm_pm25)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import RESULTS, FIGURES


def run():
    r = pd.read_csv(RESULTS / "results.csv")
    r = r[r.metric.isin(["rmse", "mae", "r2"]) & (r.niveau == "global") & r.robustness_variant.isna()
          & (r.train_size == 1) & r.model_id.str.startswith("bilstm")]
    r = r[(r.dataset_split == "test") | ((r.dataset_split == "validation") & (r.cv_scheme == "spatial"))]
    w = r.pivot_table(index=["dataset_split", "cv_scheme", "metric"], columns="model_id", values="value")
    w = w.rename(columns={"bilstm_pm25": "full", "bilstm_nopm_pm25": "without_pm25_history"})
    w["delta"] = w.without_pm25_history - w["full"]
    w = w.reset_index()
    w.insert(0, "ablation", "pm25_history")
    w.to_csv(RESULTS / "ablation.csv", index=False)
    q = w[w.metric == "rmse"]
    q = q.set_index(q.dataset_split + " / " + q.cv_scheme)[["full", "without_pm25_history"]]
    ax = q.plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylabel("RMSE (µg/m³)")
    plt.tight_layout()
    plt.savefig(FIGURES / "ablation_barplot.png", dpi=160)
    plt.close()
    return w
