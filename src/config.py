"""Chemins du projet et graine aléatoire."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FOLDS = ROOT / "folds"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
CACHE = ROOT / "cache"
REFERENCE = ROOT / "reference"

RAW_DATA = RAW / "combined_gee_pm25.csv"
GEE_DAILY = RAW / "gee_features_daily.csv"
STEP1_DATA = PROCESSED / "cleaned_step1.csv"
CLEANED_DATA = PROCESSED / "cleaned_dataset.csv"

for _p in (PROCESSED, FOLDS, RESULTS, FIGURES, MODELS, CACHE):
    _p.mkdir(parents=True, exist_ok=True)
