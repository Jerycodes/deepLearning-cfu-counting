"""Numerische Erklärungen an einem exakt bekannten linearen Modell prüfen."""
import numpy as np
import pytest
import torch
from torch import nn
from cfu.explain import integrated_gradients, occlusion_map


class Sum(nn.Module):
    def forward(self, x):
        return x.flatten(1).sum(1)


def test_integrated_gradients_linear_completeness_and_signed_contributions():
    x = torch.tensor([[[[2., -1.], [3., 0.]]]])
    attribution, info = integrated_gradients(Sum(), x, torch.zeros_like(x), steps=4)
    torch.testing.assert_close(attribution, x)
    assert abs(info['completeness_residual']) < 1e-6
    assert info['output_difference'] == 4


def test_occlusion_known_effect_includes_border_and_batch_remainder():
    x = torch.ones(1, 1, 5, 5)
    heat, records = occlusion_map(Sum(), x, patch=2, stride=2, batch_size=4)
    np.testing.assert_allclose(heat, 4)
    assert len(records) == 9
    assert records[-1]['y'] == records[-1]['x'] == 3
    with pytest.raises(ValueError):
        occlusion_map(Sum(), x, patch=2, stride=3)


def test_occlusion_channel_specific_normalized_black_fill():
    x = torch.ones(1, 3, 4, 4)
    fill = torch.tensor([0., -1., -2.]).reshape(3, 1, 1)
    heat, _ = occlusion_map(Sum(), x, patch=2, stride=2, fill=fill)
    np.testing.assert_allclose(heat, 24)
