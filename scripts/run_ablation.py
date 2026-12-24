"""Ablation : results/ablation.csv et figures/ablation_barplot.png."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from ablation import run

print(run().to_string(index=False))
