"""Construction des variables : fenêtres de retards (t-L ... t-1), vitesse du vent,
encodage cyclique du jour de l'année. Aucune information du jour t n'entre dans la fenêtre."""
import json
import numpy as np
import pandas as pd
from config import CLEANED_DATA, GEE_DAILY, FOLDS

MAX_L = 14
EXO = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v", "wind_speed",
       "NO2", "CO", "O3", "AOD"]
CHANNELS = EXO + ["doy_sin", "doy_cos", "pm25"]
FLAGGED = ["temperature_celsius", "NO2", "CO", "O3", "pm25"]   # missingness indicators

def load():
    """Return (dataset, X) with X of shape (n_rows, MAX_L, len(CHANNELS)), NaN = missing."""
    d = pd.read_csv(CLEANED_DATA, parse_dates=["date"])
    assert (d.row_id.values == np.arange(len(d))).all()
    g = pd.read_csv(GEE_DAILY, parse_dates=["date"])
    g["wind_speed"] = np.hypot(g.wind_u, g.wind_v)
    start = g.date.min()
    n_days = (max(g.date.max(), d.date.max()) - start).days + 1
    X = np.full((len(d), MAX_L, len(CHANNELS)), np.nan, dtype="float32")
    cal = pd.date_range(start - pd.Timedelta(days=MAX_L), periods=n_days + MAX_L)
    ang = 2 * np.pi * cal.dayofyear.values / 365.25
    day = (d.date - start).dt.days.values
    for sid, idx in d.groupby("id").indices.items():
        series = np.full((len(cal), len(CHANNELS)), np.nan, dtype="float32")
        gs = g[g.id == sid]
        series[(gs.date - start).dt.days.values + MAX_L, :len(EXO)] = gs[EXO].values
        series[:, len(EXO)], series[:, len(EXO) + 1] = np.sin(ang), np.cos(ang)
        series[day[idx] + MAX_L, -1] = np.log1p(d.target.values[idx])
        for i in idx:
            X[i] = series[day[i]: day[i] + MAX_L]      # days t-14 ... t-1
    return d, X

def folds(name):
    with open(FOLDS / f"folds_{name}.json") as f:
        return [(np.array(x["train_indices"]), np.array(x["validation_indices"])) for x in json.load(f)]
