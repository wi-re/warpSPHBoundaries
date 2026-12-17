"""Normalized solid tensile gradient on the triangle and tank floor (inverse metres)."""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from test_registered_geometry import maple


@wp.kernel(enable_backward=False)
def _read(rows: fb.InteractionRows, kernel: int, out: wp.array(dtype=vec2)):
    i = wp.tid()
    total = vec2()
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            total += fb.kernel_tensile_gradient(rows, i, hit, kernel)
    out[i] = total


@pytest.mark.parametrize("kind,kernel,label", [
    ("triangles", KernelFunctions.Wendland4, "vector "),
    ("polygons", KernelFunctions.Wendland2, "floor "),
    ("polygons", KernelFunctions.Wendland4, "floor_c4 "),
])
def test_wall_power_gradient(tensor, maple, kind, kernel, label):
    path = Path(__file__).resolve().parents[1] / "maple/72_triangle_tensile_shift.mpl"
    ref = subprocess.run([maple, "-q", str(path)], capture_output=True, text=True, check=True)
    assert "PASS powered" in ref.stdout and not ref.stderr
    is_floor = kind == "polygons"
    data = tensor([[float(v) for v in line.split()[1:]]
                   for line in ref.stdout.splitlines() if line.startswith(label)])
    assert data.shape == (25 if is_floor else 20, 4)
    query, expected = data[:, :2].contiguous(), data[:, 2:]
    h = query.new_full((len(query),), 1/16)
    pts = tensor([[[-.5, 0], [0, -.125], [0, .125]]])
    domain = DomainDescription(tensor([-1, -1]), tensor([1, 1]),
                               torch.tensor([True, True], device=query.device), 2)
    if is_floor:
        pts = tensor([[[1/64, 0], [-1/64, 0]]])
    unsupported = KernelFunctions.Wendland6 if is_floor else KernelFunctions.Wendland2
    for vertices in ((pts,) if is_floor else (pts, pts.flip(1))):
        bodies = [SimpleNamespace(discretization=fb.Discretization(kind, vertices))]
        fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), kernel, domain)
        with pytest.raises(NotImplementedError, match=f"with {unsupported.name}"):
            fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), unsupported, domain)
        groups = fb.ElementGroups(bodies, device=str(query.device))
        groups.update(torch.eye(3, device=query.device, dtype=query.dtype).unsqueeze(0))
        adj = fb.build_adjacency(groups[kind], query, h, domain)
        actual = torch.zeros_like(query)
        fb.evaluate({kind: adj}, query, h, domain, operation={kind: _read},
                    status=adj.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual, dtype=vec2),))
        assert wp.to_torch(adj.status).item() == 0
        tolerance = 5e-5 if query.dtype == torch.float32 else 5e-12
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=0)
