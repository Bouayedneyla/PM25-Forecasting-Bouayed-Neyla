"""Optionnel : compare les sorties aux fichiers de référence placés dans reference/."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import filecmp
from config import CLEANED_DATA, FOLDS, REFERENCE

for f in [CLEANED_DATA, FOLDS / "folds_temporal.json", FOLDS / "folds_spatial.json", FOLDS / "folds_standard.json"]:
    ref = REFERENCE / f.name
    if not ref.exists():
        print(f.name, "référence absente")
        continue
    print(f.name, "IDENTIQUE" if filecmp.cmp(f, ref, shallow=False) else "DIFFÉRENT")
