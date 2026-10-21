"""Datenpfade – pro Gruppenmitglied unterschiedlich, deshalb nicht im Repo.

Reihenfolge der Auflösung (erste Quelle gewinnt):
  1. Umgebungsvariable, z.B. CFU_AGAR_ROOT
  2. configs/paths.local.yaml (siehe configs/paths.example.yaml)
  3. Standard: data/raw/... bzw. data/prepared im Repo (für Symlinks oder kleine Tests)
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

from cfu import repo_root

_KEYS = {
    "agar_root": ("CFU_AGAR_ROOT", "data/raw/AGAR_dataset"),
    "makrai_root": ("CFU_MAKRAI_ROOT", "data/raw/makrai_prep"),
    "prepared_root": ("CFU_PREPARED_ROOT", "data/prepared"),
    "checkpoint_root": ("CFU_CHECKPOINT_ROOT", "experiments/runs"),
}


def _local_yaml() -> dict:
    p = repo_root() / "configs" / "paths.local.yaml"
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_path(key: str) -> Path:
    """Liefert den konfigurierten Pfad für `key` (agar_root, makrai_root, prepared_root, checkpoint_root)."""
    if key not in _KEYS:
        raise KeyError(f"Unbekannter Pfad-Schlüssel: {key}. Erlaubt: {list(_KEYS)}")
    env, default = _KEYS[key]
    if os.environ.get(env):
        return Path(os.environ[env]).expanduser()
    local = _local_yaml()
    if local.get(key):
        return Path(str(local[key])).expanduser()
    return repo_root() / default


def describe() -> str:
    lines = []
    for k in _KEYS:
        p = get_path(k)
        lines.append(f"{k:17s} {p}  {'(vorhanden)' if p.exists() else '(FEHLT)'}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
