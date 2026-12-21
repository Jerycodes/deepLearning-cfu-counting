"""Smoke-Test der ganzen Pipeline auf einem synthetischen Mini-AGAR (CPU, ~1 Minute).

    pytest -q
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from cfu.data.agar_index import build_index, colony_centers  # noqa: E402
from cfu.data.duplicates import assign_dish_groups, find_duplicate_pairs  # noqa: E402
from cfu.data.prepare_images import prepare  # noqa: E402
from cfu.data.splits import make_grouped_split, make_official_split, verify_split  # noqa: E402
from synthetic_agar import make  # noqa: E402


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("agar")
    make(root)
    return root


def test_index_and_duplicates(synthetic):
    index, boxes = build_index(synthetic, verbose=False)
    assert len(index) == 174
    assert set(index["count_class"]) == {"countable", "empty", "uncountable"}
    assert (index[index["count_class"] == "uncountable"]["n_colonies"] == -1).all()
    pairs = find_duplicate_pairs(index, colony_centers(boxes), verbose=False)
    truth = {tuple(map(str, p)) for p in json.load(open(synthetic / "synthetic_duplicates.json"))}
    found = {tuple(sorted((a, b))) for a, b in zip(pairs["image_id_a"], pairs["image_id_b"])}
    truth = {tuple(sorted(p)) for p in truth}
    # alle gefundenen Paare sind echte Duplikate (keine falsch positiven)
    assert found <= truth, found - truth
    assert len(found) >= 0.5 * len(truth)
    index = assign_dish_groups(index, pairs)
    assert (index["dish_group"] > 0).all()


def test_splits(synthetic):
    index, boxes = build_index(synthetic, verbose=False)
    index = assign_dish_groups(index, find_duplicate_pairs(index, colony_centers(boxes), verbose=False))
    official = make_official_split(index)
    assert set(official["split"]) <= {"train", "val", "unused"}
    grouped = make_grouped_split(index, verbose=False)
    v = verify_split(index, grouped, verbose=False)
    assert v["ok"], v["problems"]
    used = grouped[grouped["split"].isin(["train", "val", "test"])]
    assert (used.groupby("dish_group")["split"].nunique() == 1).all()
    assert not (used["count_class"] == "uncountable").any()
    assert (used[used["split"] == "test"]["official_split"] != "train").all()


def test_train_and_evaluate(synthetic, tmp_path):
    index, _ = build_index(synthetic, verbose=False)
    prepared = tmp_path / "prepared"
    prepare(index, synthetic, prepared / "agar_lowres_1024", max_side=96, subsets=["lowres"], verbose=False)
    env = dict(os.environ, CFU_AGAR_ROOT=str(synthetic), CFU_PREPARED_ROOT=str(prepared), CFU_CHECKPOINT_ROOT=str(tmp_path / "ckpt"))
    # Splits für diesen Test ins Repo schreiben? Nein – wir nutzen die vorhandenen data/splits nur, wenn sie zum Index passen.
    splits_dir = ROOT / "data" / "splits"
    if not (splits_dir / "grouped_v1.csv").exists():
        pytest.skip("keine Split-Datei im Repo")
    split = pd.read_csv(splits_dir / "grouped_v1.csv", dtype={"image_id": str})
    labels = pd.read_csv(prepared / "agar_lowres_1024" / "labels.csv", dtype={"image_id": str})
    if len(set(split["image_id"]) & set(labels["image_id"])) < 20:
        pytest.skip("Split im Repo gehört zu den echten Daten, nicht zum synthetischen Klon")
    # results.csv und JOURNAL.md byte-genau sichern und am Ende wiederherstellen: cfu.train hängt dort an,
    # der Testlauf soll aber keine Spur hinterlassen (Regel 3 – Resultate nie umschreiben, auch nicht das Format).
    import shutil
    protected = [ROOT / "experiments" / "results.csv", ROOT / "experiments" / "JOURNAL.md"]
    backup = {f: f.read_bytes() for f in protected if f.exists()}
    run_dir = ROOT / "experiments" / "runs" / "pytest_run_smoke"
    try:
        cmd = [sys.executable, "-m", "cfu.train", "--config", "E08_small_cnn", "--smoke", "--name", "pytest_run",
               "--set", "data.input_size=64", "--set", "train.num_workers=0", "--set", "train.batch_size=8"]
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert (run_dir / "summary.json").exists() and (run_dir / "val_predictions.csv").exists()
        r = subprocess.run([sys.executable, "-m", "cfu.evaluate", "--run", "pytest_run_smoke"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        for f in protected:
            if f in backup:
                f.write_bytes(backup[f])
            elif f.exists():
                f.unlink()
