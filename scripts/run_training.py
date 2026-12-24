"""Entraînement. Options : --tune (Optuna, 50 essais) et une durée maximale en secondes."""
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
args = [a for a in sys.argv[1:] if a != "--tune"]
tune = "--tune" in sys.argv
sys.argv = [sys.argv[0]] + args
if tune:
    runpy.run_path(str(SRC / "tuning.py"), run_name="__main__")
else:
    runpy.run_path(str(SRC / "training.py"), run_name="__main__")
