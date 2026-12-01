"""Measured pressure loads on sampled rigid bodies in registered delta-SPH cases.

The cases run through warpSPH's runner as registered. The test observes the
state and stage loads the delta-SPH step returns at the last accepted step and
compares the pressure force on every wall sample, and each body's force and
torque about its centre, with Maple's exact sum of the fluid-side pair forces
(`maple/36_pressure_loads.mpl`) on the same representable inputs.
"""

from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from test_registered_geometry import maple  # noqa: F401

STEPS = 30
PRESSURE = 0


def _run(case_name, tensor, monkeypatch):
    """The returned stage state and loads of the last step's evaluations."""
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration, run

    like = tensor(0)
    case = importCase(case_name)
    params = {}
    if case_name == "obstaclePair":
        params = dict(RunConfiguration(case=case.name, variant="circleBox").resolve(case).params)
    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    original = delta._deltaSPH_rhs
    calls, stages, setup = [0], [], {}

    def rhs(system, dt, config, schemeConfig, *args, **kwargs):
        result = original(system, dt, config, schemeConfig, *args, **kwargs)
        calls[0] += 1
        if calls[0] > 2 * (STEPS - 1):
            state, loads = result[2], result[5]
            copy = lambda value: value.detach().cpu().clone()
            stages.append(dict(
                state={name: copy(getattr(state, name)) for name in (
                    "positions", "supports", "masses", "densities", "pressures", "surfaceIndicators",
                    "kinds", "bodyIDs", "bodyPoses")},
                bodyIDs=[body.bodyID for body in state.rigidBodies],
                wallRows=copy(loads.wallRows), wallBodies=copy(loads.wallBodies),
                wallForces=copy(loads.wallForces), bodies=copy(loads.bodies)))
            setup.update(kernel=config.kernel.name, term=schemeConfig.pressureForceTerm.name,
                         domain=config.domain, density=float(schemeConfig.fluid.restDensity))
        return result

    monkeypatch.setattr(delta, "_deltaSPH_rhs", rhs)
    result = run(case, device=str(like.device), precision=str(like.dtype).rsplit(".", 1)[-1],
                 nSteps=STEPS, cudaGraph=False, plot=False, video=False, store=False,
                 show=False, progress=True, quiet=True, params=params)
    assert not result.diverged and len(stages) == 2
    return stages, setup


def _pairs(state, walls, periods):
    """Wall–fluid candidates within 1.05 supports, generously filtered in float64."""
    x = state["positions"].double().numpy()
    h = state["supports"].double().numpy()
    fluid = np.flatnonzero(state["kinds"].numpy() == 0)
    pairs = []
    for i, row in enumerate(walls):
        d = x[row] - x[fluid]
        for axis, period in enumerate(periods):
            if period:
                d[:, axis] -= period * np.round(d[:, axis] / period)
        reach = 1.05 * np.maximum(h[row], h[fluid])
        near = np.flatnonzero((d ** 2).sum(1) < reach ** 2)
        pairs.extend((i, int(j)) for j in near)
    used = sorted({j for _, j in pairs})
    index = {j: k for k, j in enumerate(used)}
    return [(i, index[j]) for i, j in pairs], [int(fluid[j]) for j in used]


def _reference(maple, stage, setup):
    state = stage["state"]
    domain = setup["domain"]
    lengths = (domain.max - domain.min).double().cpu().tolist()
    periods = [length if bool(flag) else 0.0 for length, flag in zip(lengths, domain.periodic.tolist())]
    # Wall samples by the state's own body membership, not the load's mapping.
    rosterRow = {bodyID: row for row, bodyID in enumerate(stage["bodyIDs"])}
    kinds, ids = state["kinds"].numpy(), state["bodyIDs"].numpy()
    walls = [int(row) for row in np.flatnonzero(kinds == 1) if int(ids[row]) in rosterRow]
    pairs, fluids = _pairs(state, walls, periods)
    exact = lambda value: str(Fraction(float(value)))
    literal = lambda rows: "[" + ",".join("[" + ",".join(map(str, row)) + "]" for row in rows) + "]"
    x, h, m, rho, P, surface = (state[name] for name in (
        "positions", "supports", "masses", "densities", "pressures", "surfaceIndicators"))
    wallRows = [[rosterRow[int(ids[b])], exact(x[b, 0]), exact(x[b, 1]), exact(h[b]), exact(m[b]),
                 exact(rho[b]), exact(P[b])] for b in walls]
    fluidRows = [[exact(x[f, 0]), exact(x[f, 1]), exact(h[f]), exact(m[f]), exact(rho[f]), exact(P[f]),
                  int(surface[f])] for f in fluids]
    centres = [[exact(pose[0]), exact(pose[1])] for pose in state["bodyPoses"]]
    root = Path(__file__).resolve().parents[1] / "maple"
    source = (f'read "{root / "36_pressure_loads.mpl"}":\n'
              f'checkLoads("{setup["kernel"]}",[{",".join(map(exact, periods))}],{literal(wallRows)},'
              f'{literal(fluidRows)},{literal([(i + 1, j + 1) for i, j in pairs])},{literal(centres)}):\nquit:\n')
    output = subprocess.run([maple, "-q"], input=source, text=True, capture_output=True,
                            check=True, timeout=1800)
    assert not output.stderr, output.stderr
    assert output.stdout.endswith("loads-complete\n"), output.stdout[-2000:]
    wall = torch.full((len(walls), 3), float("nan"), dtype=torch.float64)
    body = torch.full((len(centres), 5), float("nan"), dtype=torch.float64)
    for line in output.stdout.splitlines():
        fields = line.split(",")
        if fields[0] == "wall":
            wall[int(fields[1])] = torch.tensor(list(map(float, fields[2:])), dtype=torch.float64)
        elif fields[0] == "body":
            body[int(fields[1])] = torch.tensor(list(map(float, fields[2:])), dtype=torch.float64)
    assert torch.isfinite(wall).all() and torch.isfinite(body).all()
    return walls, [rosterRow[int(ids[b])] for b in walls], wall, body


@pytest.mark.parametrize("case_name", ["movingObstacle", "obstaclePair"])
def test_pressure_loads_match_the_exact_pair_forces(tensor, maple, monkeypatch, case_name):
    stages, setup = _run(case_name, tensor, monkeypatch)
    assert setup["term"] == "Antuono", "The reference evaluates the Antuono pair pressure"
    eps = torch.finfo(tensor(0).dtype).eps
    for stage in stages:
        walls, owners, wall, body = _reference(maple, stage, setup)
        # The load holds exactly the state's sampled wall rows, with their bodies.
        order = torch.argsort(stage["wallRows"])
        assert stage["wallRows"][order].tolist() == walls
        assert stage["wallBodies"][order].tolist() == owners
        forces = stage["wallForces"][order].double()
        assert (forces[:, 1:] == 0).all(), "Only the pressure channel is measured"

        # Displacements lose eps |x| to absolute coordinates, about |x|/h
        # relative to a pair inside the support.
        state = stage["state"]
        scale = 1 + float(state["positions"].abs().max() / state["supports"].min())
        tolerance = 16 * eps * scale * wall[:, 2]
        error = (forces[:, PRESSURE] - wall[:, :2]).abs().amax(dim=1)
        bad = torch.nonzero(error > tolerance).flatten()
        assert not len(bad), [(walls[i], forces[i, PRESSURE].tolist(), wall[i].tolist()) for i in bad[:5]]
        assert (wall[:, 2] > 0).sum() > len(walls) // 4, "Too few wall samples see the fluid"

        loads = stage["bodies"].double()
        assert (loads[:, 1:] == 0).all(), "Viscous and gravity channels carry no load here"
        forceTolerance = 16 * eps * scale * body[:, 3]
        torqueTolerance = 16 * eps * scale * body[:, 4]
        assert ((loads[:, PRESSURE, :2] - body[:, :2]).abs().amax(dim=1) <= forceTolerance).all(), (
            loads[:, PRESSURE], body)
        assert ((loads[:, PRESSURE, 2] - body[:, 2]).abs() <= torqueTolerance).all(), (loads[:, PRESSURE], body)
        # The net force is resolved well above rounding on every body.
        net = body[:, :2].abs().amax(dim=1)
        assert (net > 100 * forceTolerance).all(), (net, forceTolerance)
