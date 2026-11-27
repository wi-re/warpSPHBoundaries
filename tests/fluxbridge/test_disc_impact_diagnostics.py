import math
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inscribed_square_clearance(dtype, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/bench"))
    from fluxbridge_disc_delta_impact import regular_polygon_clearance

    vertices = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=dtype)
    edges = torch.stack((vertices, vertices.roll(-1, 0)), dim=1)
    points = torch.tensor([[.6, .6], [-.25, -.25], [.5, -.5], [1.25, 0]], dtype=dtype)
    assert torch.linalg.vector_norm(points[0]) < 1  # Between the edge and the circular arc.
    expected = torch.tensor([.2 / math.sqrt(2), -.5 / math.sqrt(2), 0., .25], dtype=dtype)
    torch.testing.assert_close(regular_polygon_clearance(points, edges), expected)
