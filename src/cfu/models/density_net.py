"""Dichtekarten-Netz: vortrainiertes ResNet als Encoder + kleiner Decoder (eigenes Design, Raster Punkt 7).

Aufbau (Ausgabe 1/8 der Eingabe, z.B. 384 px -> 48×48 Karte):
    ResNet bis layer3 (Stride 16, «was ist das?»)  --hochskalieren ×2-->  + layer2 (Stride 8, «wo genau?»)
    -> 2 × (3×3-Conv, BN, ReLU) -> 1×1-Conv (linear)
Ausgabe bewusst ohne ReLU: ein ReLU am Ende kann zu Beginn «absterben» (alle Werte ≤ 0 -> Gradient 0 ->
Karte bleibt für immer leer). Negative Werte sind erlaubt; die Zahl wird erst am Ende auf ≥ 0 begrenzt.
layer4 (Stride 32) lassen wir weg: bei 384 px wäre eine Zelle 32 px gross – grösser als eine Kolonie.
Die Skip-Verbindung von layer2 bringt feine Ortsinformation zurück (Idee aus U-Net/FPN).
Koloniezahl = Summe der Karte / DENSITY_SCALE.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from cfu.models.resnet_reg import _WEIGHTS


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class DensityNet(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True, width: int = 128):
        super().__init__()
        ctor, weights = _WEIGHTS[arch]
        r = ctor(weights=weights if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3 = r.layer2, r.layer3
        def out_ch(layer):  # BasicBlock (ResNet18/34): conv2, Bottleneck (ResNet50): conv3
            blk = layer[-1]
            return (blk.conv3 if hasattr(blk, "conv3") else blk.conv2).out_channels
        c2, c3 = out_ch(r.layer2), out_ch(r.layer3)
        self.lat3 = nn.Conv2d(c3, width, 1)
        self.lat2 = nn.Conv2d(c2, width, 1)
        self.decoder = nn.Sequential(_block(width, width), _block(width, width // 2))
        self.out = nn.Conv2d(width // 2, 1, 1)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.stem(x))            # Stride 8
        f3 = self.layer3(f2)                      # Stride 16
        y = F.interpolate(self.lat3(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(f2)
        return self.out(self.decoder(y))  # [B,1,S/8,S/8]

    def last_conv_layer(self) -> nn.Module:
        return self.decoder[-1]
