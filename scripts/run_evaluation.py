"""Évaluation finale : results.csv (si cache/ existe) et comparisons.csv."""
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from config import CACHE
from test_evaluation import compare

if (CACHE / "test_seed42.npz").exists():
    runpy.run_path(str(SRC / "consolidate.py"), run_name="__main__")
else:
    print("cache/ absent : results.csv existant conservé (lancer run_training.py pour le régénérer).")
print(compare().to_string(index=False))
