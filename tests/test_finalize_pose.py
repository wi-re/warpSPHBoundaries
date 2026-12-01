"""Shifting and no-penetration in δ⁺-SPH finalization see walls at the accepted pose.

`movingObstacle` runs through warpSPH's runner as registered: a spinning
sampled body under the default `impulse` no-penetration correction. The test
observes the two finalization calls without changing them. At each call,
every body's wall and ghost rows must be the rigid placement at the accepted
pose and velocity, evaluated here in closed form from the body description:
positions `R(θ) r + c`, normal offsets wall − ghost and velocities
`v + ω J (x − c)`. The no-penetration correction computed with finalize's
reused adjacency must equal the same operator with an adjacency built at
those positions.
"""

from dataclasses import replace
from importlib import import_module
import math

import pytest
import torch

STEPS = 10


def _placement(state):
    """Closed-form wall rows, ghost rows, offsets and velocities of each sampled body, float64."""
    result = []
    for row, body in enumerate(state.rigidBodies):
        if body.discretization is not None:
            continue
        x, y, theta = (float(value) for value in state.bodyPoses[row])
        vx, vy, omega = (float(value) for value in state.bodyVelocities[row])
        c, s = math.cos(theta), math.sin(theta)
        rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
        centre = torch.tensor([x, y], dtype=torch.float64)
        wall = body.particlePositions.double().cpu() @ rotation.T + centre
        ghost = body.ghostParticlePositions.double().cpu() @ rotation.T + centre
        lever = wall - centre
        velocity = torch.tensor([vx, vy], dtype=torch.float64) + omega * torch.stack((-lever[:, 1], lever[:, 0]), 1)
        result.append((body.particleIndices.cpu(), body.ghostParticleIndices.cpu(), wall, ghost, velocity,
                       abs(omega) * float(lever.norm(dim=1).max())))
    return result


def _checkPlacement(state, eps, where):
    scale = float(state.positions.abs().max())
    positions = state.positions.double().cpu()
    offsets = state.ghostOffsets.double().cpu()
    velocities = state.velocities.double().cpu()
    for wallRows, ghostRows, wall, ghost, velocity, speed in _placement(state):
        tolerance = 8 * eps * scale
        assert (positions[wallRows] - wall).abs().max() <= tolerance, where
        assert (positions[ghostRows] - ghost).abs().max() <= tolerance, where
        assert (offsets[wallRows] - (wall - ghost)).abs().max() <= 2 * tolerance, where
        assert (offsets[ghostRows] - (ghost - wall)).abs().max() <= 2 * tolerance, where
        velocityTolerance = 8 * eps * (velocity.abs().max() + speed * scale)
        assert (velocities[wallRows] - velocity).abs().max() <= velocityTolerance, where
        assert (velocities[ghostRows] - velocity).abs().max() <= velocityTolerance, where


def test_finalize_corrections_see_walls_at_the_accepted_pose(tensor, monkeypatch):
    from warpSPH.cases import importCase
    from warpSPH.configurations.compute import neighborSearchOptions
    from warpSPH.modules.mdbc import computeMdbcNoPenShift
    from warpSPH.runner import run
    from warpSPHCore import SupportScheme, buildVerletList

    like = tensor(0)
    eps = torch.finfo(like.dtype).eps
    system = import_module("warpSPH.systems.weaklyCompressible")
    shift, noPen = system.shiftTransport, system.noPenShift
    seen = {"shift": 0, "noPen": 0, "active": 0}

    def observedShift(owner, dt, config, schemeConfig):
        _checkPlacement(owner.state, eps, "shifting")
        seen["shift"] += 1
        return shift(owner, dt, config, schemeConfig)

    def observedNoPen(owner, config, schemeConfig):
        _checkPlacement(owner.state, eps, "no-penetration")
        result = noPen(owner, config, schemeConfig)
        fresh = buildVerletList(owner.state, config.domain, verletScale=1.0, supportMode=SupportScheme.SuperSymmetric,
                                priorNeighborhood=None, verbose=False, **neighborSearchOptions(config))
        reference = computeMdbcNoPenShift(owner.state, config, schemeConfig, fresh)
        assert torch.equal(result != 0, reference != 0), "The reused list misses a moved wall"
        tolerance = 64 * eps * float(reference.abs().max())
        assert float((result - reference).abs().max()) <= tolerance
        seen["noPen"] += 1
        seen["active"] += int((result != 0).any(dim=1).sum())
        return result

    monkeypatch.setattr(system, "shiftTransport", observedShift)
    monkeypatch.setattr(system, "noPenShift", observedNoPen)
    case = importCase("movingObstacle")
    configured = {}

    def initialConditions(ctx, system_):
        case.initialConditions(ctx, system_)
        configured.update(mode=ctx.schemeConfig.mdbcNoPenShiftMode)

    result = run(replace(case, initialConditions=initialConditions), device=str(like.device),
                 precision=str(like.dtype).rsplit(".", 1)[-1], nSteps=STEPS, cudaGraph=False, plot=False,
                 video=False, store=False, show=False, progress=True, quiet=True)
    assert not result.diverged
    assert configured["mode"] == "impulse", "The registered case corrects once per step in finalize"
    assert seen["shift"] == STEPS and seen["noPen"] == STEPS
    assert seen["active"] > 0, "No fluid row was corrected"
