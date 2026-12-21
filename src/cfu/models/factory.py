from __future__ import annotations

from torch import nn

from cfu.models.density_net import DensityNet
from cfu.models.resnet_reg import ResNetRegressor
from cfu.models.small_cnn import SmallCNN


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    arch = m.get("arch", "resnet18")
    if arch.endswith("_density"):  # z.B. resnet18_density: Dichtekarten-Netz (data.target: density)
        return DensityNet(arch=arch.removesuffix("_density"), pretrained=bool(m.get("pretrained", True)),
                          width=int(m.get("decoder_width", 128)))
    if arch.startswith("resnet"):
        return ResNetRegressor(arch=arch, pretrained=bool(m.get("pretrained", True)),
                               freeze_backbone=bool(m.get("freeze_backbone", False)),
                               dropout=float(m.get("dropout", 0.2)), head_hidden=int(m.get("head_hidden", 0)))
    if arch == "small_cnn":
        return SmallCNN(channels=tuple(m.get("channels", (32, 64, 128, 256, 256))), dropout=float(m.get("dropout", 0.3)))
    raise ValueError(f"Unbekannte Architektur: {arch}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_summary(model: nn.Module) -> str:
    total, trainable = count_parameters(model)
    return f"{model.__class__.__name__}: {total / 1e6:.2f} Mio. Parameter, davon trainierbar {trainable / 1e6:.2f} Mio."
