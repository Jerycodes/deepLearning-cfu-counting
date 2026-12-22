"""E18: Spezies-Optionen im Datensatz – nur Reinkulturen einer Spezies (species_filter), Ziel pro Spezies (count_species)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu.data.dataset import CFUDataset, apply_species_options, species_counts  # noqa: E402


def _boxes(tmp_path):
    b = pd.DataFrame({"image_id": ["1", "1", "1", "2", "2", "3"],
                      "label": ["E.coli", "E.coli", "S.aureus", "S.aureus", "Defect", "E.coli"],
                      "x": 0, "y": 0, "w": 5, "h": 5, "is_colony": [True, True, True, True, False, True]})
    path = tmp_path / "boxes.csv"
    b.to_csv(path, index=False)
    return path


def _table():
    # Mischplatte, Reinkultur S. aureus, Reinkultur E. coli, leere Platte
    return pd.DataFrame({"image_id": ["1", "2", "3", "4"],
                         "species_set": ["E.coli|S.aureus", "S.aureus", "E.coli", None],
                         "count_class": ["countable", "countable", "countable", "empty"],
                         "n_colonies": [3, 1, 1, 0]})


def test_species_counts_ignores_defects(tmp_path):
    assert species_counts("S.aureus", _boxes(tmp_path)).to_dict() == {"1": 1, "2": 1}


def test_filter_keeps_pure_plates_and_empty():
    t = apply_species_options(_table(), {"species_filter": ["E.coli"], "include_empty": True})
    assert t["image_id"].tolist() == ["3", "4"]
    t = apply_species_options(_table(), {"species_filter": ["E.coli"], "include_empty": False})
    assert t["image_id"].tolist() == ["3"]


def test_count_species_target(tmp_path):
    t = apply_species_options(_table(), {"count_species": "E.coli", "boxes_file": str(_boxes(tmp_path))})
    assert t["n_target"].tolist() == [2, 0, 1, 0]          # nur die E.-coli-Kolonien, 0 ohne E. coli
    ds = CFUDataset(t.assign(path=""), transform=None, target="log1p")
    assert np.allclose(ds.y, np.log1p([2, 0, 1, 0]))


def test_without_options_unchanged():
    t = apply_species_options(_table(), {})
    assert "n_target" not in t.columns and len(t) == 4
    ds = CFUDataset(t.assign(path=""), transform=None, target="count")
    assert ds.y.tolist() == [3, 1, 1, 0]                    # Standard: alle Kolonien
