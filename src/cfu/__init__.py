"""cfu – Koloniezählung (CFU) auf Agarplatten mit PyTorch.

Deep-Learning-Projekt HS 2026, FHNW BSc Business AI.

Module:
    cfu.paths       Datenpfade (configs/paths.local.yaml oder Umgebungsvariablen)
    cfu.config      Experiment-Configs (YAML) laden und zusammenführen
    cfu.data        Index, Duplikat-Erkennung, Splits, Dataset, Augmentation, Statistik
    cfu.models      ResNet-Regression, eigenes kleines CNN
    cfu.engine      train_one_epoch / evaluate (Template aus den Folien Woche 4)
    cfu.train       Trainings-CLI:  python -m cfu.train --config configs/experiments/E00_baseline.yaml
    cfu.evaluate    Auswertung auf Val / Test / externen Daten (Test nur mit --final)
    cfu.tracking    Run-Ordner, results.csv, optional Weights & Biases
    cfu.analysis    Fehleranalyse (nach Dichte, Spezies, Hintergrund; schlechteste Bilder)
    cfu.explain     Grad-CAM (Bonus Explainability)
"""

__version__ = "0.1.0"

REPO_ROOT_MARKER = "pyproject.toml"


def repo_root():
    """Gibt den Repo-Root zurück (Ordner mit pyproject.toml), egal von wo aufgerufen."""
    from pathlib import Path

    here = Path(__file__).resolve()
    for p in [here] + list(here.parents):
        if (p / REPO_ROOT_MARKER).exists():
            return p
    return Path.cwd()
