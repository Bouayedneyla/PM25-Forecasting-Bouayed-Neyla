"""Partie 1 - script 4 : audit et analyse exploratoire.
Entrées : data/raw/combined_gee_pm25.csv, data/processed/cleaned_dataset.csv
Sorties : results/Exploratory_Data.csv, results/Exploratory_temporal.csv, results/eda/, figures/
L'audit descriptif porte sur tout le jeu nettoyé ; les associations et diagnostics temporels
n'utilisent que le développement (avant 2025) pour ne pas regarder le test."""
import json, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ruptures as rpt
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from config import SEED, RAW_DATA, CLEANED_DATA, RESULTS, FIGURES
warnings.filterwarnings("ignore")

OUT = RESULTS / "eda"; OUT.mkdir(exist_ok=True)
MID, GROUP = "bilstm_pm25", "G17"
raw = pd.read_csv(RAW_DATA)
df = pd.read_csv(CLEANED_DATA, parse_dates=["date"])
df["wind_speed"] = np.hypot(df.wind_u, df.wind_v)
dev = df[df.set != "test"]
NUM = {"target": ("Target", "µg/m³"), "AOD": ("AOD", "dimensionless"), "NO2": ("NO2", "mol/m²"),
       "CO": ("CO", "mol/m²"), "O3": ("O3", "mol/m²"), "temperature_celsius": ("Meteorological", "°C"),
       "pressure_mb": ("Meteorological", "hPa"), "wind_u": ("Meteorological", "m/s"),
       "wind_v": ("Meteorological", "m/s"), "wind_speed": ("Meteorological", "m/s")}
cols = list(NUM)

# ---------- 1. Audit ----------
corr = dev[cols].corr()
filled = dev[cols].fillna(dev[cols].median())
vif_cols = [c for c in cols if c not in ("target", "wind_speed")]
vif = dict(zip(vif_cols, np.diag(np.linalg.inv(filled[vif_cols].corr().values))))
dup_key = int(df.duplicated(["date", "latitude", "longitude", "id"]).sum())

def station_series(col, sid_frame):
    return sid_frame.set_index("date")[col].asfreq("D")          # calendrier journalier régulier

def med_acf(col, maxlag):
    """ACF médiane entre stations ; les jours manquants restent manquants."""
    series = [station_series(col, g) for _, g in dev.groupby("id")]
    return np.array([np.nanmedian([s.autocorr(k) for s in series]) for k in range(1, maxlag + 1)])

def pacf_from_acf(r):                                            # Durbin-Levinson
    phi, out = np.array([]), []
    for k in range(len(r)):
        a = (r[k] - phi @ r[:k][::-1]) / (1 - phi @ r[:k])
        phi = np.append(phi - a * phi[::-1], a); out.append(a)
    return np.array(out)

acf, pacf = {}, {}
for c in cols:
    acf[c] = med_acf(c, 30); pacf[c] = pacf_from_acf(acf[c])

rows = []
for c in cols:
    x = df[c].dropna(); q1, med, q3 = x.quantile([.25, .5, .75]); iqr = q3 - q1
    n_iqr = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    n_z = int((np.abs((x - x.mean()) / x.std()) > 3).sum())
    v = x.values.reshape(-1, 1)
    n_if = int((IsolationForest(contamination="auto", random_state=42).fit_predict(v) == -1).sum())
    n_lof = int((LocalOutlierFactor(n_neighbors=50).fit_predict(v) == -1).sum())
    partner = corr[c].drop(c).abs().idxmax()
    pair = dev[[c, "target"]].dropna()
    assoc, pval = "", np.nan
    if c != "target":
        r, pval = stats.pearsonr(pair[c], pair.target)
        rho = stats.spearmanr(pair[c], pair.target)[0]
        mi = mutual_info_regression(pair[[c]], pair.target, random_state=42)[0]
        assoc = f"pearson_r={r:.3f}; spearman={rho:.3f}; mi={mi:.3f}"
    cut = 1.96 / np.sqrt(dev.groupby("id").size().median())
    nlags = int(np.argmax(np.abs(pacf[c]) < cut)) if (np.abs(pacf[c]) < cut).any() else 30
    adf = np.median([adfuller(g[c].dropna(), maxlag=14)[1] for _, g in dev.groupby("id") if g[c].count() > 60])
    rows.append(dict(model_id=MID, model_group=GROUP, variable=c, family=NUM[c][0], type="numeric",
        unit=NUM[c][1], n_total=len(df), n_missing=int(df[c].isna().sum()), pct_missing=100 * df[c].isna().mean(),
        n_unique=int(x.nunique()), n_duplicates_key=dup_key, min=x.min(), q1=q1, median=med, q3=q3, max=x.max(),
        mean=x.mean(), std=x.std(), skewness=x.skew(), kurtosis=x.kurt(), iqr=iqr,
        n_out_iqr=n_iqr, pct_out_iqr=100 * n_iqr / len(x), n_out_z=n_z, pct_out_z=100 * n_z / len(x),
        n_out_if=n_if, pct_out_if=100 * n_if / len(x), n_out_lof=n_lof, pct_out_lof=100 * n_lof / len(x),
        n_sentinel_low=int((raw.pm25 <= 0).sum()) if c == "target" else 0,
        n_sentinel_high=int((raw.pm25 >= 500).sum()) if c == "target" else 0,
        n_removed_total=len(raw) - len(df), max_abs_corr=abs(corr[c][partner]), corr_partner=partner,
        vif=vif.get(c, np.nan), modalities=np.nan, target_assoc=assoc, target_pval=pval,
        acf_lag1=acf[c][0], acf_lag24=acf[c][23], pacf_lag1=pacf[c][0], n_lags_recommended=nlags,
        adf_p=adf, is_leakage_suspect=False,
        notes="ACF lags are in days (daily data)" + ("; outliers kept (plausible pollution episodes)" if c == "target" else "")))
for c, fam, typ in [("id", "ID", "id"), ("sensor_name", "ID", "categorical"), ("latitude", "Spatial", "numeric"),
                    ("longitude", "Spatial", "numeric"), ("date", "Calendar", "datetime")]:
    rows.append(dict(model_id=MID, model_group=GROUP, variable=c, family=fam, type=typ, unit="dimensionless" if c in ("id", "sensor_name") else ("date" if c == "date" else "degrees"),
        n_total=len(df), n_missing=int(df[c].isna().sum()), pct_missing=100 * df[c].isna().mean(),
        n_unique=df[c].nunique(), n_duplicates_key=dup_key, n_removed_total=len(raw) - len(df),
        modalities=df[c].nunique() if typ in ("id", "categorical") else np.nan, is_leakage_suspect=False,
        notes="not used as model input" if c != "date" else "only day-of-year sine/cosine used"))
pd.DataFrame(rows).to_csv(RESULTS / "Exploratory_Data.csv", index=False)

# ---------- 2. Diagnostics temporels par station et par variable ----------
def monthly_missing(g, c):
    return json.dumps({str(k): round(float(v), 1) for k, v in (g[c].isna().groupby(g.date.dt.to_period("M")).mean() * 100).items()})

rows = []
for sid, g in dev.groupby("id"):
    g = g.sort_values("date"); gaps = g.date.diff().dt.total_seconds().dropna()
    span = (g.date.max() - g.date.min()).days + 1
    miss = {k: monthly_missing(g, k) for k in ("NO2", "CO", "O3")}
    for c in cols:
        x = g[c].dropna()
        if len(x) < 30:
            continue
        s = station_series(c, g); r = np.array([s.autocorr(k) for k in range(1, 25)])
        t = (g.date[x.index] - g.date.min()).dt.days
        slope = stats.linregress(t, x)
        half = len(x) // 2; ks = stats.ks_2samp(x.iloc[:half], x.iloc[half:])
        month = x.groupby(g.date[x.index].dt.month).median()
        z = ((x - x.mean()) / x.std()).values
        breaks = len(rpt.Pelt(model="l2", min_size=30, jump=5).fit(z).predict(pen=3 * np.log(len(z)))) - 1
        target = c == "target"
        rows.append(dict(model_id=MID, model_group=GROUP, variable=c, node_id=sid, n_records=len(x),
            t_min=g.date.min().date(), t_max=g.date.max().date(), sampling_interval_median_sec=gaps.median(),
            sampling_interval_std_sec=gaps.std(), pct_missing_intervals=100 * (1 - len(x) / span),
            acf_lag1=r[0], acf_lag7=r[6], acf_lag24=r[23], pacf_lag1=r[0],
            ljung_box_p=acorr_ljungbox(x, lags=[14]).lb_pvalue.iloc[0], adf_p=adfuller(x, maxlag=14)[1],
            kpss_p=kpss(x, nlags="auto")[1], trend_slope_per_day=slope.slope, trend_pval=slope.pvalue,
            diurnal_amplitude=np.nan, seasonal_amplitude=month.max() - month.min(),
            target_drift_stat=ks.statistic, target_drift_pval=ks.pvalue,
            n_days_above_25=int((x > 25).sum()) if target else np.nan,
            n_days_above_50=int((x > 50).sum()) if target else np.nan,
            pct_days_above_25=100 * (x > 25).mean() if target else np.nan,
            pct_days_above_50=100 * (x > 50).mean() if target else np.nan,
            regime_breaks=breaks, cv_strategy_recommended="temporal", gap_between_train_test_sec=86400,
            n_cycles_observed=g.date.dt.year.nunique(), no2_pct_missing_by_month=miss["NO2"],
            co_pct_missing_by_month=miss["CO"], o3_pct_missing_by_month=miss["O3"],
            notes="daily data: no diurnal cycle; tests computed on observed values (gaps not filled)"))
tem = pd.DataFrame(rows); tem.to_csv(RESULTS / "Exploratory_temporal.csv", index=False)

# ---------- 3. Tables et figures ----------
def save(n):
    plt.tight_layout(); plt.savefig(FIGURES / n, dpi=140); plt.close()
for kind in ("hist", "box"):
    fig, ax = plt.subplots(2, 5, figsize=(15, 6))
    for a, c in zip(ax.ravel(), cols):
        a.hist(df[c].dropna(), bins=50) if kind == "hist" else a.boxplot(df[c].dropna()); a.set_title(c)
    save("eda_histogrammes.png" if kind == "hist" else "box.png")
for method in ("pearson", "spearman"):
    m = dev[cols].corr(method=method)
    plt.figure(figsize=(8, 7)); plt.imshow(m, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=60, ha="right"); plt.yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            plt.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    save("correlation_matrix.png" if method == "pearson" else "corr_spearman.png")
pred = [c for c in cols if c != "target"]
s = dev.sample(5000, random_state=42)
fig, ax = plt.subplots(3, 3, figsize=(11, 9))
for a, c in zip(ax.ravel(), pred):
    a.scatter(s[c], s.target, s=3, alpha=.3); a.set_yscale("log"); a.set_xlabel(c); a.set_ylabel("PM2.5")
save("scatter_target.png")
miss = df[["NO2", "CO", "O3", "AOD"]].isna().groupby(df.date.dt.to_period("M")).mean() * 100
miss.plot(figsize=(11, 4)); plt.ylabel("% missing"); save("missing_by_month.png")
(df[["NO2", "CO", "O3"]].isna().groupby(df.id).mean() * 100).to_csv(OUT / "missing_by_station.csv")
df.groupby(["id", "sensor_name"]).size().rename("n_obs").to_csv(OUT / "observations_by_station.csv")
g = df.groupby(df.date.dt.to_period("M")).target
drift = pd.DataFrame({"median": g.median(), "q1": g.quantile(.25), "q3": g.quantile(.75), "pct_above_25": g.apply(lambda x: 100 * (x > 25).mean())})
drift.to_csv(OUT / "monthly_drift.csv")
x = drift.index.to_timestamp()
plt.figure(figsize=(11, 4)); plt.plot(x, drift["median"]); plt.fill_between(x, drift.q1, drift.q3, alpha=.3); plt.ylabel("PM2.5 median and IQR"); save("monthly_drift.png")
yearly = df.groupby(df.date.dt.year).target.agg(n="size", median="median", q1=lambda x: x.quantile(.25), q3=lambda x: x.quantile(.75), pct_above_25=lambda x: 100 * (x > 25).mean(), pct_above_50=lambda x: 100 * (x > 50).mean())
yearly.to_csv(OUT / "yearly_drift.csv")
plt.figure(figsize=(9, 4)); plt.boxplot([g.values for _, g in dev.groupby(dev.date.dt.month).target], showfliers=False); plt.title("PM2.5 by month"); plt.xlabel("Month"); plt.ylabel("µg/m³"); save("seasonality.png")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for a, v, n in [(ax[0], acf["target"], "ACF"), (ax[1], pacf["target"], "PACF")]:
    a.bar(range(1, 31), v); a.set_title(f"{n} of PM2.5 (median over stations)"); a.set_xlabel("Lag (days)")
save("acf_pacf.png")
ll = {}
for c in ["AOD", "NO2", "CO", "O3", "temperature_celsius", "wind_speed"]:
    pairs = [(station_series("target", g), station_series(c, g)) for _, g in dev.groupby("id")]
    ll[c] = [np.nanmedian([t.corr(p.shift(k)) for t, p in pairs]) for k in range(8)]
ll = pd.DataFrame(ll).rename_axis("lag_days"); ll.to_csv(OUT / "lead_lag.csv")
ll.plot(figsize=(9, 4)); plt.ylabel("corr(PM2.5 at t, predictor at t-lag)"); save("lead_lag.png")
season = dev.date.dt.month.map(lambda m: ["DJF", "MAM", "JJA", "SON"][(m % 12) // 3])
dev.groupby(season)[["target", "AOD"]].apply(lambda g: g.target.corr(g.AOD)).rename("corr_PM25_AOD").to_csv(OUT / "aod_by_season.csv")

t = tem[tem.variable == "target"]
print(pd.read_csv(RESULTS / "Exploratory_Data.csv")[["variable", "pct_missing", "mean", "std", "median", "max", "skewness", "vif", "corr_partner", "max_abs_corr", "target_assoc", "acf_lag1", "n_lags_recommended", "n_out_iqr"]].head(10).to_string())
print(t[["pct_missing_intervals", "acf_lag1", "acf_lag7", "regime_breaks"]].median().to_dict())
print("stations", len(t), "adf<0.05", (t.adf_p < .05).mean(), "kpss<0.05", (t.kpss_p < .05).mean(), "drift", (t.target_drift_pval < .05).mean())
print("above25", 100 * (df.target > 25).mean(), "above50", 100 * (df.target > 50).mean())
print(yearly.round(2)); print(ll.round(3)); print(pd.read_csv(OUT / "aod_by_season.csv"))
