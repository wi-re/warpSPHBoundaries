"""Disc contributions to the raw wall shift in the registered cylinder wake."""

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
def _wall_shift_terms(rows: fb.InteractionRows, kernel: int, ordinary: wp.array(dtype=vec2),
                      tensile: wp.array(dtype=vec2)):
    i = wp.tid()
    g, t = vec2(), vec2()
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            g += fb.kernel_gradient(rows, i, hit, kernel)
            t += fb.kernel_tensile_gradient(rows, i, hit, kernel)
    ordinary[i] = g
    tensile[i] = t


@pytest.mark.parametrize("orientation", [1, -1])
def test_disc_wake_tensile_gradient(tensor, maple, orientation):
    path = Path(__file__).resolve().parents[1] / "maple/73_disc_tensile_shift.mpl"
    ref = subprocess.run([maple, "-q", str(path)], capture_output=True, text=True, check=True)
    assert "PASS disc tensile shift" in ref.stdout and not ref.stderr
    rows = [dict(item.split("=") for item in line.split()[1:])
            for line in ref.stdout.splitlines() if line.startswith("C4 gap/dx=")]
    gaps = [float(row["gap/dx"]) for row in rows]
    assert gaps == [-.5, 0, .5, 1, 2, 3]
    gaps += [-4, 4]
    tensile = tensor([float(row["T_radial"]) for row in rows] + [0, 0])
    ordinary = tensor([float(row["G_radial"]) for row in rows] + [0, 0])
    direction = tensor([[1, 0], [0, -1], [-1, 0], [0, 1]] * 2)
    query = direction * (.25 + tensor(gaps)[:, None]/64)
    h = query.new_full((len(query),), 1/16)
    body = fb.Discretization("discs", tensor([[[0, 0]]]), tensor([orientation * .25]))
    bodies = [SimpleNamespace(discretization=body)]
    groups = fb.ElementGroups(bodies, device=str(query.device))
    groups.update(torch.eye(3, device=query.device, dtype=query.dtype).unsqueeze(0))
    periodic = orientation == 1
    domain = DomainDescription(tensor([-1, -1]), tensor([1, 1]),
                               torch.tensor([periodic, periodic], device=query.device), 2)
    term = (fb.Term.kernel_tensile_gradient,)
    kernel = KernelFunctions.Wendland4
    fb.require_terms(bodies, term, kernel, domain)
    with pytest.raises(NotImplementedError, match="with Wendland2"):
        fb.require_terms(bodies, term, KernelFunctions.Wendland2, domain)
    fb.require_term_domains(groups, term, h)
    with pytest.raises(NotImplementedError, match="outside the evaluated domain"):
        fb.require_term_domains(groups, term, 3*h)
    adj = fb.build_adjacency(groups["discs"], query, h, domain)
    g, t = torch.zeros_like(query), torch.zeros_like(query)
    fb.evaluate({"discs": adj}, query, h, domain, operation={"discs": _wall_shift_terms},
                status=adj.status, inputs=(kernel.value,),
                outputs=(wp.from_torch(g, dtype=vec2), wp.from_torch(t, dtype=vec2)))
    assert wp.to_torch(adj.status).item() == 0
    tolerance = 5e-6 if query.dtype == torch.float32 else 1e-11
    torch.testing.assert_close(t, orientation*tensile[:, None]*direction, rtol=tolerance, atol=0)
    torch.testing.assert_close(g, orientation*ordinary[:, None]*direction,
                               rtol=2e-3 if query.dtype == torch.float32 else 5e-11, atol=0)
