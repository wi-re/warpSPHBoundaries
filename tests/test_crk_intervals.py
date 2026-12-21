"""Check the live interval outputs on the registered closed gas column."""

from pathlib import Path
import subprocess

import pytest
import torch
import warp as wp
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries import fluxbridge as fb

from test_registered_geometry import _maple_literal, maple

pytestmark = pytest.mark.registered_case


@wp.kernel(enable_backward=False)
def _measure(rows: fb.InteractionRows1D, results: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    for k in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, k)
        if hit.active:
            h = rows.supports[i]
            moments = fb.interval_moments(rows, hit, h)
            occupancy, norm = fb.interval_support_integrals(rows, hit, h)
            results[i, 0] = moments.I0
            results[i, 1] = moments.I1
            results[i, 2] = moments.I2
            results[i, 3] = moments.D0
            results[i, 4] = moments.D1
            results[i, 5] = moments.D2
            results[i, 6] = moments.U
            results[i, 7] = occupancy
            results[i, 8] = norm
            results[i, 9] = fb.interval_occupancy(rows, hit, h)


def test_crk_closed_box_integrals(tensor, maple):
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase as case
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="intervals"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(tensor([0]).device), precision=scalar_t.__name__,
                                           supportMode="KernelMeanSymmetric"))
    state = case.buildSystem(ctx).state
    domain = ctx.config.domain
    boundary = buildBoundaryAdjacency(state, domain)
    values = state.positions.new_zeros((state.positions.shape[0], 10))
    boundary.evaluate({"intervals": _measure}, state.positions, state.supports, domain,
                      outputs=(wp.from_torch(values),))
    assert boundary.status.item() == 0
    points = wp.to_torch(boundary.groups["intervals"].world_points).reshape(2, 2).tolist()
    # Check the actual physical faces before using their rounded coordinates in Maple.
    assert points[0] == pytest.approx([-0.42, -0.5], abs=torch.finfo(values.dtype).eps, rel=0)
    assert points[1] == pytest.approx([0.42, 0.5], abs=torch.finfo(values.dtype).eps, rel=0)
    root = Path(__file__).resolve().parents[1]
    commands = ['read "maple/crk_interval_terms.mpl":']
    rows = list(range(4)) + list(range(len(values) - 4, len(values)))
    for i in rows:
        a, b = sorted(points[int(i >= 4)])
        args = [a, b, state.positions[i, 0].item(), state.supports[i].item()]
        commands.append("R := directIntegrals(" + ",".join(map(_maple_literal, args)) + "):")
        commands.append(r'printf("ROW %s\n", StringTools:-Join([seq(sprintf("%.25e",evalf[35](v)),'
                        r'v in [op(R[1]),op(R[2]),R[3]])]," ")):')
    result = subprocess.run([maple, "-q"], input="\n".join(commands) + "\nquit:\n", cwd=root,
                            text=True, capture_output=True, check=True, timeout=120)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    reference = [[float(v) for v in line.split()[1:]] for line in result.stdout.splitlines()
                 if line.startswith("ROW ")]
    assert len(reference) == len(rows)
    eps = torch.finfo(values.dtype).eps
    for i, ref in zip(rows, reference, strict=True):
        assert len(ref) == 7 and all(v != 0 for v in ref)
        assert values[i].tolist() == pytest.approx([*ref, ref[0], ref[6], ref[0]], rel=64 * eps, abs=0)
    assert values[4:-4].count_nonzero().item() == 0
