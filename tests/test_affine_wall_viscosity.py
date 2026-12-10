"""Independent planar references for the read-only affine viscosity caller."""
from pathlib import Path
import subprocess

import pytest
import torch

from test_registered_geometry import _maple_literal, maple


@pytest.mark.parametrize("wall", ["triangles", "polygons"])
@pytest.mark.parametrize("slip", ["noSlip", "freeSlip"])
def test_affine_viscosity_on_tank_floor(tensor, wall, slip, maple, monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from check_mirrored_hydrostatic_tank import fixed_tank_walls, tank_case, tank_system
    from warpSPH.configurations.compute import neighborSearchOptions
    from warpSPH.configurations.region import BCType
    from warpSPH.modules.deltaSPH.elementWall import (
        affineViscosityWallAcceleration, requireAffineViscosityWall,
    )
    from warpSPH.modules.reconstruction.gradient import computeVelocityJacobian
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency
    from warpSPH.rigidBody.loads import BodyLoadChannel, newStageLoads, reduceStageLoads
    from warpSPH.runner.runner import prepareContext
    from warpSPHCore import SupportScheme, buildVerletList
    from warpSPHCore.kernels.host_properties import sphKernel_xi
    from warpSPHBoundaries import fluxbridge as fb

    like = tensor(0)
    case, spec = tank_case(tmp_path)
    ctx = prepareContext(case, spec.merged(
        device=str(like.device), precision=str(like.dtype).split(".")[-1],
        plot=False, video=False, kernel="Wendland4", params={"semiPeriodic": False, "hydrostaticInit": False},
    ))
    system = tank_system(ctx, split_rectangles=True)
    case.initialConditions(ctx, system)
    state = system.state
    lo, hi = ctx.scratch["interiorDomain"].min, ctx.scratch["interiorDomain"].max
    if wall == "polygons":
        depth = ctx.param("band") * ctx.config.dx
        down = lo.new_tensor([0., -depth])
        right = torch.stack((hi[0], lo[1]))
        vertices = torch.stack((lo + down, right + down, right, lo))
        floor = fb.Discretization("polygons", torch.stack((vertices, vertices.roll(-1, 0)), dim=1))
        state = fixed_tank_walls(state, [floor])
    for body in state.rigidBodies:
        body.kind = BCType[slip]

    x, y = state.positions.unbind(1)
    gap = y - lo[1]
    shear = 1.5
    if slip == "noSlip":
        state.velocities = torch.stack((shear * gap, torch.zeros_like(x)), dim=1)
        derivative = tensor([shear, 0.])
    else:
        state.velocities = torch.stack((1. + shear * x, -shear * gap), dim=1)
        derivative = tensor([0., -shear])

    slip_rows = requireAffineViscosityWall(state, ctx.config, ctx.schemeConfig)
    adjacency = buildVerletList(
        state, ctx.config.domain, supportMode=SupportScheme.SuperSymmetric,
        **neighborSearchOptions(ctx.config),
    )
    gradient = computeVelocityJacobian(
        state, ctx.config, supportScheme=SupportScheme.SuperSymmetric, adjacency=adjacency,
    )
    boundary = buildBoundaryAdjacency(state, ctx.config.domain)
    loads = newStageLoads(state)
    acceleration = affineViscosityWallAcceleration(
        boundary, state, ctx.config, ctx.schemeConfig, gradient, slip_rows, loads,
    )
    reduceStageLoads(loads, state, boundary)
    # Distinct exterior gaps centred on the registered floor, with all
    # other wall faces outside their kernel supports.
    rows = torch.stack([
        ((x - ctx.config.dx / 2).abs() + (gap - j * ctx.config.dx).abs()).argmin()
        for j in (.5, 1.5, 2.5, 3.5)
    ])
    assert ((gap[rows] > 0) & (gap[rows] < state.supports[rows])).all()
    data = torch.stack((gap[rows], state.supports[rows]), dim=1).tolist()
    source = rf"""
Digits := 50:
W := (1-q)^6*(1+6*q+35/3*q^2):
Wr := diff(W,q):
for row in {_maple_literal(data)} do
    d,h := op(row):
    s := d/h:
    zmax := sqrt(1-s^2):
    qz := sqrt(s^2+z^2):
    L0 := -18*s/(Pi*h^2) * int(subs(q=qz, Wr/q), z=0..zmax):
    L1 := 18/(Pi*h) * int(subs(q=qz, s^2*Wr/q-W), z=0..zmax):
    printf("MOMENTS %.25e %.25e\n",evalf(L0),evalf(L1)):
end do:
quit:
"""
    result = subprocess.run([maple, "-q"], input=source, text=True,
                            capture_output=True, check=True, timeout=120)
    moments = tensor([[float(word) for word in line.split()[1:]] for line in result.stdout.splitlines()
                      if line.startswith("MOMENTS ")])
    assert moments.shape == (len(rows), 2), result.stdout + result.stderr
    fluid, diffusion = ctx.schemeConfig.fluid, ctx.schemeConfig.diffusionParams
    scale = fluid.restDensity * diffusion.inviscidAlpha * fluid.fixedSoundSpeed / (
        8 * sphKernel_xi(ctx.config.kernel.value, 2))
    factor = scale * state.supports[rows] / state.densities[rows]
    expected = (factor * moments[:, 1])[:, None] * derivative
    assert (expected.norm(dim=1) > .005).sum() >= 3
    tolerance = 4e-5 if like.dtype == torch.float32 else 2e-11
    torch.testing.assert_close(acceleration[rows], expected, atol=tolerance, rtol=tolerance)
    fluid_forces = state.masses[:, None] * acceleration
    reaction = loads.bodies[:, BodyLoadChannel.viscous, :2].sum(0)
    torch.testing.assert_close(reaction, -fluid_forces.sum(0),
                               atol=tolerance * fluid_forces.norm(dim=1).sum().item(), rtol=0)
    # Extra constant slip changes the query velocity while preserving the
    # Jacobian and the continuation of the constrained component.
    offset = tensor([.125, 0.] if slip == "noSlip" else [0., .125])
    state.velocities = state.velocities + offset
    shifted = affineViscosityWallAcceleration(
        boundary, state, ctx.config, ctx.schemeConfig, gradient, slip_rows)
    torch.testing.assert_close(shifted[rows], expected - (factor * moments[:, 0])[:, None] * offset,
                               atol=tolerance, rtol=tolerance)
    print(wall, slip, "max force error (m/s²)", (acceleration[rows] - expected).abs().max().item())
