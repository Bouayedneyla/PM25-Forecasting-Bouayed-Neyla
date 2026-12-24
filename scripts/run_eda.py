"""Analyse exploratoire : CSV dans results/, figures dans figures/."""
import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
runpy.run_path(str(SRC / "eda.py"), run_name="__main__")
