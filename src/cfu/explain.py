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
