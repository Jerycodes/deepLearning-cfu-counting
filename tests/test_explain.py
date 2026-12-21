"""Regressionsschutz für Grad-CAM mit Inplace-ReLU und eingefrorenen Modellen."""
import numpy as np
import torch
from torch import nn
from cfu.explain import GradCAM


def test_gradcam_frozen_inplace_model_under_no_grad():
    model = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False), nn.ReLU(inplace=True),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
    with torch.no_grad():
        model[0].weight.fill_(1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    image = torch.zeros(1, 1, 8, 8)
    image[0, 0, 2, 3] = 2
    cam = GradCAM(model, model[1])
    try:
        with torch.no_grad():
            heat, prediction = cam(image)
        assert heat.shape == (8, 8)
        assert np.isfinite(heat).all()
        assert np.unravel_index(heat.argmax(), heat.shape) == (2, 3)
        assert abs(prediction - 2/64) < 1e-6
        assert all(parameter.grad is None for parameter in model.parameters())
    finally:
        cam.close()
