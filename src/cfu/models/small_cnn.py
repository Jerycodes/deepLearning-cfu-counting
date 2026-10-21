"""Eigenes Modell (Bewertungsraster Punkt 7): kleines CNN aus Standard-Bausteinen der Folien.

Aufbau (VGG-artig, Woche 4 «Block-basierte NNs»):
    [Conv3x3 -> BatchNorm -> ReLU] x2 -> MaxPool(2)     pro Stufe, Kanäle 32 -> 64 -> 128 -> 256 -> 256
    Global Average Pooling (Woche 4: keine lernbaren Parameter, unabhängig von der Eingabegrösse)
    Dropout -> Linear(256, 1)

Begründung: Kolonien sind kleine, lokale Muster – wenige Stufen mit 3x3-Filtern reichen, um sie zu erkennen;
GAP summiert die «Kolonie-Evidenz» über das ganze Bild, was zur Zählaufgabe passt. ~2.4 Mio. Parameter,
also ~5x kleiner als ResNet18 (11.7 Mio.), kein Vortraining.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256, 256), dropout: float = 0.3):
        super().__init__()
        blocks = []
        cin = 3
        for c in channels:
            blocks.append(conv_block(cin, c))
            cin = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(cin, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x))).squeeze(1)

    def last_conv_layer(self) -> nn.Module:
        return self.features[-1]
