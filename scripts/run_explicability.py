"""Importance des variables et stabilité du classement (nécessite TensorFlow)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from explainability import run

run()
