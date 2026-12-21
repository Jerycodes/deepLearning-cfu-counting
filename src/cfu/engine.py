"""Trainings- und Auswertungsschleife – nach dem Template aus den Folien (Woche 4, «Ein Trainingsschritt in fünf Zeilen»).

    1 optimizer.zero_grad()   2 pred = model(x)   3 loss = loss_fn(pred, y)   4 loss.backward()   5 optimizer.step()

Alles andere ist Buchhaltung: Loss aufsummieren, Vorhersagen für Metriken einsammeln.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def build_loss(name: str, count_weight: float = 1.0) -> nn.Module:
    name = (name or "l1").lower()
    if name in ("l1", "mae"):
        return nn.L1Loss()
    if name in ("mse", "l2"):
        return nn.MSELoss()
    if name == "density":  # Dichtekarten-Modell: Pixel-MSE + Zählterm (cfu.data.density)
        from cfu.data.density import DensityLoss
        return DensityLoss(count_weight)
    if name in ("huber", "smooth_l1"):
        return nn.HuberLoss(delta=1.0)
    raise ValueError(f"Unbekannte Loss-Funktion: {name}")


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler=None, max_batches: int | None = None) -> float:
    model.train()  # Dropout aktiv, BatchNorm im Trainingsmodus
    total, n = 0.0, 0
    for b, (x, y, _) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                pred = model(x)
                loss = loss_fn(pred, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device, loss_fn=None, max_batches: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Vorhersagen ohne Lernen (Val/Test). Gibt (y_true_transformiert, y_pred_transformiert, Zeilenindizes, Loss) zurück."""
    model.eval()  # Dropout aus, BatchNorm mit gelernten Werten
    ys, ps, idx = [], [], []
    total, n = 0.0, 0
    for b, (x, y, i) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        pred = model(x)
        if loss_fn is not None:
            total += loss_fn(pred, y).item() * x.size(0)
            n += x.size(0)
        ys.append(y.cpu().numpy())
        ps.append(pred.float().cpu().numpy())
        idx.append(i.numpy())
    if not ys:
        return np.array([]), np.array([]), np.array([]), float("nan")
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(idx), (total / n if n else float("nan"))
