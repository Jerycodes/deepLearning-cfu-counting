"""Dichtekarten-Ziel für die Koloniezählung (Welle 2, «eigenes Modell»).

Idee (wie beim Crowd-Counting, z.B. CSRNet): Statt EINER Zahl pro Bild lernt das Netz eine Karte, die angibt,
WO wie viele Kolonien liegen. Jede annotierte Kolonie (Mittelpunkt ihres AGAR-Kästchens) wird ein Punkt,
die Punkte werden mit einer Gauss-Glocke verschmiert. Die Summe der Karte ist die Koloniezahl.

Warum: Die Fehleranalyse von E00 zeigt, dass das Regressionsmodell verschmolzene Kolonien als einen «Klumpen»
zählt (z.B. Bild 15009: 47 Kolonien, 15 Klumpen, Vorhersage 16). Die Dichtekarte sagt dem Netz pro Ort
«hier sind 3 Kolonien, nicht 1» – eine viel genauere Rückmeldung als eine einzige Zahl pro Bild.

Prinzipien bleiben gleich: Augmentation nur im Training und label-erhaltend. Flips/Drehungen werden hier
GEMEINSAM auf Bild und Karte angewendet (sonst passen Kolonien und Punkte nicht mehr zusammen).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from cfu import repo_root

DENSITY_SCALE = 10.0    # Karte ×10: Pixelwerte ~O(1) (eine Kolonie: Spitze ~1.6 bei sigma 1), gut für MSE
OUTPUT_STRIDE = 8       # Karte hat 1/8 der Eingabegrösse (384 px -> 48×48)


def load_colony_points(boxes_file: str | Path | None = None) -> dict[str, np.ndarray]:
    """image_id -> Array [n,2] mit Kolonie-Mittelpunkten (Original-Pixel); Defekte zählen nicht."""
    path = Path(boxes_file) if boxes_file else repo_root() / "data" / "index" / "agar_boxes.csv.gz"
    b = pd.read_csv(path, dtype={"image_id": str})
    b = b[b["is_colony"].astype(bool)]
    cx = b["x"].to_numpy(np.float32) + b["w"].to_numpy(np.float32) / 2
    cy = b["y"].to_numpy(np.float32) + b["h"].to_numpy(np.float32) / 2
    pts = pd.DataFrame({"image_id": b["image_id"].to_numpy(), "cx": cx, "cy": cy})
    return {k: g[["cx", "cy"]].to_numpy() for k, g in pts.groupby("image_id")}


def gaussian_kernel(sigma: float) -> torch.Tensor:
    r = max(1, int(round(3 * sigma)))
    ax = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = torch.outer(g, g)
    return (k / k.sum())[None, None]


def render_density(points_uv: np.ndarray, grid: int, count: float, kernel: torch.Tensor) -> torch.Tensor:
    """Punkte (normiert 0..1) -> Dichtekarte [1,grid,grid] mit Summe = count × DENSITY_SCALE."""
    m = torch.zeros(1, 1, grid, grid)
    if len(points_uv):
        ij = np.clip((points_uv * grid).astype(int), 0, grid - 1)
        for u, v in ij:
            m[0, 0, v, u] += 1.0
        m = F.conv2d(m, kernel, padding=kernel.shape[-1] // 2)
    s = float(m.sum())
    if count > 0 and s > 0:
        m = m * (count / s)      # Randverluste der Glocke ausgleichen: Summe = Label exakt
    return m[0] * DENSITY_SCALE


class DensityDataset(Dataset):
    """Ein Element: (Bild [3,S,S], Dichtekarte [1,S/8,S/8], Zeilenindex)."""

    def __init__(self, table: pd.DataFrame, cfg: dict, train: bool, mean=None, std=None, points=None):
        from cfu.data.dataset import build_transforms

        self.table = table.reset_index(drop=True)
        data = cfg["data"]
        self.size = int(data["input_size"])
        self.grid = self.size // OUTPUT_STRIDE
        aug = data.get("augment_params", {}) or {}
        self.geo = {k: bool(train and data.get("augment", True) and aug.get(k, True)) for k in ("hflip", "vflip", "rot90")}
        # Bild-Transform OHNE Geometrie (die machen wir gemeinsam mit der Karte), Farbjitter bleibt
        c = copy.deepcopy(cfg)
        c["data"].setdefault("augment_params", {})
        c["data"]["augment_params"].update({"hflip": False, "vflip": False, "rot90": False, "rotate_deg": 0})
        self.transform = build_transforms(c, train, mean, std)
        self.points = points if points is not None else load_colony_points(data.get("boxes_file"))
        self.kernel = gaussian_kernel(float(data.get("density_sigma", 1.0)))

    def __len__(self):
        return len(self.table)

    def _points_uv(self, i: int, img: Image.Image) -> np.ndarray:
        row = self.table.iloc[i]
        pts = self.points.get(str(row["image_id"]))
        if pts is None or len(pts) == 0:
            return np.zeros((0, 2), np.float32)
        sx, sy = img.width / float(row["width"]), img.height / float(row["height"])
        s = max(img.width, img.height)                    # PadToSquare: Bild mittig im Quadrat
        u = (pts[:, 0] * sx + (s - img.width) / 2) / s
        v = (pts[:, 1] * sy + (s - img.height) / 2) / s
        return np.stack([u, v], 1)

    def __getitem__(self, i):
        img = Image.open(self.table.at[i, "path"]).convert("RGB")
        uv = self._points_uv(i, img)
        x = self.transform(img)
        d = render_density(uv, self.grid, float(self.table.at[i, "n_colonies"]), self.kernel)
        if self.geo["hflip"] and torch.rand(1) < 0.5:
            x, d = x.flip(-1), d.flip(-1)
        if self.geo["vflip"] and torch.rand(1) < 0.5:
            x, d = x.flip(-2), d.flip(-2)
        if self.geo["rot90"]:
            k = int(torch.randint(0, 4, (1,)))
            if k:
                x, d = torch.rot90(x, k, (-2, -1)), torch.rot90(d, k, (-2, -1))
        return x, d, i


class DensityLoss(torch.nn.Module):
    """Pixelweiser MSE auf der Karte + L1-Term auf der Gesamtzahl (in Kolonien).

    Der MSE lehrt das WO (lokal), der Zählterm das WIE VIELE (global). Ohne Zählterm lernte das Netz im Test
    sehr langsam (die Karte blieb lange fast leer); mit Gewicht 1 war es auf synthetischen Daten so gut wie
    die Regression. Gewicht als Faktor: train.count_weight (Standard 1.0).
    """

    def __init__(self, count_weight: float = 1.0):
        super().__init__()
        self.count_weight = count_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred, target = pred.float(), target.float()
        mse = F.mse_loss(pred, target)
        cnt = (pred.sum((1, 2, 3)) - target.sum((1, 2, 3))).abs().mean() / DENSITY_SCALE
        return mse + self.count_weight * cnt


def density_to_counts(maps: np.ndarray) -> np.ndarray:
    return maps.reshape(len(maps), -1).sum(1) / DENSITY_SCALE
