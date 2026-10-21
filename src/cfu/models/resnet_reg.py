"""Baseline: vortrainiertes ResNet (ImageNet) mit Regressionskopf (Folien Woche 4, «Vortrainierte Netze laden»).

Varianten aus den Folien:
    A  Kopf trainieren   -> freeze_backbone: true   (schnell, gut bei wenig Daten)
    B  Alles feintunen   -> freeze_backbone: false  (kleine Lernrate, z.B. 1e-4 bis 3e-4)
Der Kopf gibt EINE Zahl aus (Regression): log1p(Koloniezahl) oder die Zahl direkt (config data.target).
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


_WEIGHTS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
}


class ResNetRegressor(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze_backbone: bool = False,
                 dropout: float = 0.2, head_hidden: int = 0):
        super().__init__()
        ctor, weights = _WEIGHTS[arch]
        self.backbone = ctor(weights=weights if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        layers: list[nn.Module] = [nn.Dropout(dropout)]
        if head_hidden:
            layers += [nn.Linear(in_features, head_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden, 1)]
        else:
            layers.append(nn.Linear(in_features, 1))
        self.head = nn.Sequential(*layers)
        self.freeze_backbone = freeze_backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.head(feats).squeeze(1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            # eingefrorener Backbone: BatchNorm-Statistiken nicht weiter anpassen
            self.backbone.eval()
        return self

    def last_conv_layer(self) -> nn.Module:
        """Für Grad-CAM: letzter Faltungsblock."""
        return self.backbone.layer4[-1]
