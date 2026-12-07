"""Normalized solid tensile gradient on the periodic triangle (inverse metres)."""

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


def test_triangle_power_gradient(tensor, maple):
    path = Path(__file__).resolve().parents[1] / "maple/72_triangle_tensile_shift.mpl"
    ref = subprocess.run([maple, "-q", str(path)], capture_output=True, text=True, check=True)
    assert "PASS powered" in ref.stdout and not ref.stderr
    data = tensor([[float(v) for v in line.split()[1:]]
                   for line in ref.stdout.splitlines() if line.startswith("vector ")])
    assert data.shape == (12, 4)
    query, expected = data[:, :2].contiguous(), data[:, 2:]
    h = query.new_full((len(query),), 1/16)
    pts = tensor([[[-.5, 0], [0, -.125], [0, .125]]])
    domain = DomainDescription(tensor([-1, -1]), tensor([1, 1]),
                               torch.tensor([True, True], device=query.device), 2)
    for vertices in (pts, pts.flip(1)):
        bodies = [SimpleNamespace(discretization=fb.Discretization("triangles", vertices))]
        kernel = KernelFunctions.Wendland4
        fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), kernel, domain)
        with pytest.raises(NotImplementedError, match="with Wendland2"):
            fb.require_terms(bodies, (fb.Term.kernel_tensile_gradient,), KernelFunctions.Wendland2, domain)
        groups = fb.ElementGroups(bodies, device=str(query.device))
        groups.update(torch.eye(3, device=query.device, dtype=query.dtype).unsqueeze(0))
        adj = fb.build_adjacency(groups["triangles"], query, h, domain)
        actual = torch.zeros_like(query)
        fb.evaluate({"triangles": adj}, query, h, domain, operation={"triangles": _read},
                    status=adj.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual, dtype=vec2),))
        assert wp.to_torch(adj.status).item() == 0
        tolerance = 5e-5 if query.dtype == torch.float32 else 5e-12
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=0)
