"""Experiment-Configs.

Eine Experiment-Config (configs/experiments/<NAME>.yaml) beschreibt ein Experiment vollständig:
Was wird trainiert (data/model/train), warum (hypothesis), wer (author), worauf es aufbaut (based_on).
Die Werte werden über configs/base.yaml gelegt (deep merge) – so steht in jeder Experiment-Datei
nur, was sich vom Standard unterscheidet, und trotzdem ist jeder Lauf vollständig reproduzierbar
(der Trainer speichert die aufgelöste Config in experiments/runs/<NAME>/config.yaml).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from cfu import repo_root

BASE_CONFIG = "configs/base.yaml"
EXPERIMENT_DIR = "configs/experiments"


def deep_merge(base: dict, override: dict) -> dict:
    """Rekursives Zusammenführen: Werte aus `override` ersetzen die aus `base`."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path, with_base: bool = True) -> dict:
    """Lädt eine Experiment-Config und legt sie über base.yaml.

    `based_on` (Name eines anderen Experiments) wird vorher eingemischt, damit Varianten
    (z.B. E02_res512 basiert auf E00_baseline) nur ihre Abweichung angeben müssen.
    """
    path = Path(path)
    if not path.exists() and (repo_root() / EXPERIMENT_DIR / f"{path}.yaml").exists():
        path = repo_root() / EXPERIMENT_DIR / f"{path}.yaml"
    cfg = load_yaml(path)
    merged = load_yaml(repo_root() / BASE_CONFIG) if with_base else {}
    parent = cfg.get("based_on")
    if parent:
        parent_cfg = load_config(repo_root() / EXPERIMENT_DIR / f"{parent}.yaml", with_base=False)
        merged = deep_merge(merged, parent_cfg)
    merged = deep_merge(merged, cfg)
    merged["name"] = cfg.get("name", path.stem)
    # Metadaten gehören zum einzelnen Experiment und werden nicht vom Eltern-Experiment geerbt
    for key in ("hypothesis", "description", "author", "created"):
        merged[key] = cfg.get(key)
    merged["based_on"] = parent
    merged["config_path"] = str(path)
    return merged


def set_by_dotted(cfg: dict, dotted: str, value: Any) -> None:
    """cfg['data']['input_size'] = 512  via  set_by_dotted(cfg, 'data.input_size', 512)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_value(text: str) -> Any:
    """'512' -> 512, 'true' -> True, '1e-4' -> 0.0001, 'a,b' -> ['a','b'], sonst String."""
    return yaml.safe_load(text) if "," not in text else [parse_value(t.strip()) for t in text.split(",")]


def dump_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
