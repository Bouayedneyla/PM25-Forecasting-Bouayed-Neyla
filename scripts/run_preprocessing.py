"""Nettoyage puis création des folds (à lancer en premier)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from preprocessing import clean_data
from splits import temporal_split, spatial_and_standard_folds

clean_data()
temporal_split()
spatial_and_standard_folds()
