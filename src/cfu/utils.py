"""Kleine Helfer: Seeds, Gerät, Git-Commit, Zeit."""
from __future__ import annotations

import os
import random
import subprocess
import time
from pathlib import Path
from datetime import datetime

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seeds für Python, NumPy und (falls vorhanden) PyTorch – Prinzip Reproduzierbarkeit (Woche 4)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    """Geräteunabhängiger Code (Folien Woche 4): GPU, Apple MPS oder CPU."""
    import torch

    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        return torch.device(torch.accelerator.current_accelerator().type)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def git_commit(short: bool = True) -> str:
    """Aktueller Git-Commit (für summary.json / results.csv), '' wenn kein Git."""
    try:
        # Fix 09.12.2026: vorher fehlte «HEAD» bei --short → git brach ab, git_commit war in allen Läufen leer.
        root = Path(__file__).resolve().parents[2]
        cmd = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
        out = subprocess.check_output(cmd, cwd=root, stderr=subprocess.DEVNULL)
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=root, stderr=subprocess.DEVNULL) != 0
        return out.decode().strip() + ("+dirty" if dirty else "")
    except Exception:
        return ""


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def minutes(self) -> float:
        return (time.time() - self.t0) / 60


from contextlib import contextmanager


@contextmanager
def file_lock(path):
    """Exklusive Sperre (fcntl auf Unix, msvcrt auf Windows) – parallele Läufe schreiben
    results.csv und JOURNAL.md sonst gleichzeitig und überschreiben sich gegenseitig."""
    from pathlib import Path as _P

    p = _P(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+b") as fh:
        if os.name == "nt":
            import msvcrt
            fh.seek(0, 2)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh, fcntl.LOCK_UN)
