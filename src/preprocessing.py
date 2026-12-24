"""Nettoyage des données, valeurs manquantes et scaling."""
import numpy as np
import pandas as pd
from config import RAW_DATA, STEP1_DATA
from features import CHANNELS, FLAGGED

PM25_MIN, PM25_MAX = 0, 500   # valeurs invalides : PM2.5 <= 0 ou >= 500 (dont -999 et 1000)
MIN_OBS = 100                 # nombre minimal de mesures valides par station


def clean_data():
    """combined_gee_pm25.csv -> cleaned_step1.csv."""
    df = pd.read_csv(RAW_DATA)
    print(f"Lignes brutes : {len(df)}")

    # 1) Valeurs PM2.5 invalides
    valid = df[(df["pm25"] > PM25_MIN) & (df["pm25"] < PM25_MAX)]
    print(f"PM2.5 invalides supprimés : {len(df) - len(valid)}")

    # 2) Stations trop courtes pour une modélisation temporelle
    counts = valid.groupby("id")["pm25"].transform("size")
    clean = valid[counts >= MIN_OBS]
    print(f"Stations de moins de {MIN_OBS} mesures : {valid['id'].nunique() - clean['id'].nunique()} "
          f"({len(valid) - len(clean)} lignes supprimées)")

    # 3) Colonnes : la cible est renommée 'target', 'datetime_utc' (redondante) est retirée.
    #    Les NaN de NO2, CO et O3 sont conservés : l'imputation se fait dans chaque fold (sans fuite).
    clean = clean.drop(columns="datetime_utc").rename(columns={"pm25": "target"})
    clean = clean[["date", "id", "latitude", "longitude", "temperature_celsius", "pressure_mb",
                   "wind_u", "wind_v", "NO2", "CO", "O3", "AOD", "sensor_name", "target"]]
    # 4) Ordre final : par date puis par station
    clean = clean.sort_values(["date", "id"])
    clean.to_csv(STEP1_DATA, index=False)
    print(f"Lignes conservées : {len(clean)}")


class Preprocessor:
    """Median imputation + indicators + standardisation, fitted on training windows only."""
    def __init__(self, L, use_pm=True):
        self.L, self.use_pm = L, use_pm

    def _window(self, X):
        W = X[:, -self.L:, :]
        return W if self.use_pm else W[:, :, :-1]

    def fit(self, X, y):
        flat = self._window(X).reshape(-1, self._window(X).shape[2])
        self.med = np.nanmedian(flat, axis=0)
        filled = np.where(np.isnan(flat), self.med, flat)
        self.mean, self.std = filled.mean(0), filled.std(0) + 1e-8
        ly = np.log1p(y)
        self.ym, self.ys = ly.mean(), ly.std()
        return self

    def transform(self, X):
        W = self._window(X)
        flags = [CHANNELS.index(c) for c in FLAGGED if self.use_pm or c != "pm25"]
        miss = np.isnan(W[:, :, flags]).astype("float32")
        Z = (np.where(np.isnan(W), self.med, W) - self.mean) / self.std
        return np.concatenate([Z, miss], axis=2).astype("float32")

    def y_transform(self, y):
        return ((np.log1p(y) - self.ym) / self.ys).astype("float32")

    def y_inverse(self, z):
        return np.clip(np.expm1(z * self.ys + self.ym), 0, None)
