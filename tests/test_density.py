"""Dichtekarten-Ziel (cfu.data.density): Summe = Label, Geometrie passt zum Bild."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu.data.density import DENSITY_SCALE, density_to_counts, gaussian_kernel, render_density  # noqa: E402
from cfu.models.density_net import DensityNet  # noqa: E402


def test_render_sum_equals_label():
    k = gaussian_kernel(1.0)
    pts = np.array([[0.01, 0.01], [0.5, 0.5], [0.99, 0.2]])   # auch Punkte am Rand
    d = render_density(pts, 48, 3.0, k)
    assert d.shape == (1, 48, 48)
    assert abs(float(d.sum()) / DENSITY_SCALE - 3.0) < 1e-4
    assert float(render_density(np.zeros((0, 2)), 48, 0.0, k).sum()) == 0.0


def test_point_lands_in_right_cell():
    d = render_density(np.array([[0.25, 0.75]]), 48, 1.0, gaussian_kernel(1.0))[0]
    v, u = np.unravel_index(int(d.argmax()), d.shape)
    assert (u, v) == (12, 36)   # u = x (Spalte), v = y (Zeile)


@pytest.mark.parametrize("arch", ["resnet18", "resnet50"])
def test_density_net_shape(arch):
    m = DensityNet(arch, pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.randn(2, 3, 96, 96))
    assert y.shape == (2, 1, 12, 12)
    assert density_to_counts(y.numpy()).shape == (2,)


def test_true_counts_external_density():
    """Externe Daten (Makrai) haben keine AGAR-Boxen: Die Zielkarte wäre leer, die wahre Zahl muss aus der Tabelle kommen."""
    import pandas as pd
    from cfu.evaluate import true_counts

    tab = pd.DataFrame({"n_colonies": [5, 0, 12]})
    empty_maps = np.zeros((3, 1, 48, 48), np.float32)
    assert true_counts(tab, empty_maps, "density").tolist() == [5.0, 0.0, 12.0]
    log_targets = np.log1p(np.array([5.0, 0.0, 12.0]))
    assert np.allclose(true_counts(tab, log_targets, "log1p"), [5.0, 0.0, 12.0])
