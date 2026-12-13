"""Grad-CAM für die Regression (Bonus: Explainability, Bewertungsraster Punkt 11).

Idee: Welche Bildbereiche treiben die vorhergesagte Zahl nach oben? Gradient der Ausgabe bezüglich der
Feature-Maps des letzten Faltungsblocks, kanalweise gemittelt und als Gewichte auf die Feature-Maps gelegt.
Bei einem gut zählenden Netz sollte die Karte auf den Kolonien liegen – nicht auf dem Schalenrand,
dem Aufdruck oder dem Hintergrund.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.layer = target_layer or model.last_conv_layer()
        self.acts = None
        self.grads = None
        self.handle = self.layer.register_forward_hook(self._fwd)

    def _fwd(self, m, i, o):
        self.acts = o

    def close(self):
        self.handle.remove()
        self.acts = None

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """x: [1,3,S,S] -> (Heatmap [S,S] in 0..1, vorhergesagter Wert (transformiert))."""
        if x.shape[0] != 1:
            raise ValueError("Grad-CAM erwartet genau ein Bild.")
        # Kein Modul-Backward-Hook: kompatibel mit Inplace-ReLU. Auch ein
        # eingefrorener Backbone benötigt einen differenzierbaren Input.
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            out = self.model(x)
            gradients = torch.autograd.grad(out.sum(), self.acts)[0]
            w = gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((w * self.acts).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            result = cam.detach().cpu().numpy(), float(out.sum().detach().item())
        self.acts = None
        return result


def overlay(img_tensor: torch.Tensor, cam: np.ndarray, mean, std):
    """Normalisiertes Bild + Heatmap -> RGB-Array fürs Plotten."""
    import matplotlib.cm as cm

    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * np.array(std) + np.array(mean), 0, 1)
    heat = cm.jet(cam)[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)


def integrated_gradients(model, x: torch.Tensor, baseline: torch.Tensor, steps: int = 32):
    """Trapezregel für Attributionen der skalaren Ausgabe; zusätzlich Completeness-Rest.

    Der Rest ist numerisch, kein Qualitätsnachweis einer kausalen Erklärung.
    Bei Regression wird die Modellausgabe (z.B. log1p-Zahl), nicht eine Klasse erklärt.
    """
    if steps < 1 or x.shape != baseline.shape or x.shape[0] != 1:
        raise ValueError("Gleiche Einzelbildformen und mindestens ein Integrationsschritt erforderlich.")
    model.eval()
    x, baseline = x.detach(), baseline.detach()
    total = torch.zeros_like(x)
    with torch.enable_grad():
        for i in range(steps + 1):
            point = (baseline + (i / steps) * (x - baseline)).requires_grad_(True)
            value = model(point).sum()
            gradient = torch.autograd.grad(value, point)[0]
            total += gradient.detach() * (0.5 if i in (0, steps) else 1.0)
    attribution = (x - baseline) * total / steps
    with torch.no_grad():
        difference = float((model(x).sum() - model(baseline).sum()).item())
    residual = float(attribution.sum().item()) - difference
    return attribution.detach(), {"output_difference": difference, "attribution_sum": float(attribution.sum()),
                                   "completeness_residual": residual, "steps": steps}


def occlusion_map(model, x: torch.Tensor, patch: int = 96, stride: int = 48,
                  fill: float | torch.Tensor = 0.0, batch_size: int = 4):
    """Überlappende Masken: f(Original) - f(maskiert), vorzeichenbehaftet.

    fill=0 im normalisierten Raum entspricht der Trainings-Mittelfarbe.
    Ein positiver Wert bedeutet: Maskieren senkt die Ausgabe.
    """
    h, w = x.shape[-2:]
    if x.shape[0] != 1 or not 0 < stride <= patch <= min(h, w) or batch_size < 1:
        raise ValueError("Ein Einzelbild, 0 < stride <= patch <= Bildgrösse und positive Batchgrösse erforderlich.")
    model.eval()
    def starts(size):
        values = list(range(0, size - patch + 1, stride))
        if values[-1] != size - patch:
            values.append(size - patch)
        return values
    positions = [(y, z) for y in starts(h) for z in starts(w)]
    heat = torch.zeros((h, w), device=x.device)
    coverage = torch.zeros_like(heat)
    records = []
    with torch.no_grad():
        original = model(x).reshape(1, -1).sum(1).item()
        for first in range(0, len(positions), batch_size):
            group = positions[first:first + batch_size]
            masked = x.repeat(len(group), 1, 1, 1)
            for i, (y, z) in enumerate(group):
                masked[i, :, y:y + patch, z:z + patch] = fill
            values = model(masked).reshape(len(group), -1).sum(1)
            for (y, z), value in zip(group, values):
                delta = original - float(value.item())
                heat[y:y + patch, z:z + patch] += delta
                coverage[y:y + patch, z:z + patch] += 1
                records.append({"y": y, "x": z, "original_output": original,
                                "masked_output": float(value.item()), "delta": delta})
    assert (coverage > 0).all()
    return (heat / coverage).cpu().numpy(), records
