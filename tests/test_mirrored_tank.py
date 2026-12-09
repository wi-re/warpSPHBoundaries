"""Resolved pressure and continuity on the open hydrostatic tank's first floor row."""
from dataclasses import replace
from pathlib import Path
import subprocess

import pytest
import torch

from test_registered_geometry import _maple_literal, maple

pytestmark = pytest.mark.registered_case


def test_mirrored_tank_floor_load_and_rate(tensor, maple, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_mirrored_hydrostatic_tank import tank_case, tank_system
    from warpSPH.runner import run

    case, spec = tank_case(tmp_path)
    records = []

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        bed = ctx.scratch["interiorDomain"].min[1]
        xy = system.state.positions
        row = ((xy[:, 0].abs() < ctx.config.dx) & (xy[:, 1] - bed < ctx.config.dx)).nonzero()[0, 0]
        step = ctx.stepFunction

        def observed(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            update, _, state, _, rate, acceleration, *_ = result
            records.append(torch.stack((
                state.positions[row, 1] - bed, state.supports[row], state.pressures[row],
                state.densities[row], state.velocities[row, 1], acceleration[row, 1], rate[row],
                update.dvdt[row, 1],
            )).tolist())
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=observed)

    like = tensor(0)
    result = run(replace(case, buildSystem=tank_system, initialConditions=initialize),
                 spec.merged(device=str(like.device), precision=str(like.dtype).split(".")[-1],
                             nSteps=2, tLimit=None, plot=False, video=False, progress=False,
                             kernel="Wendland4", params={"semiPeriodic": False},
                             schemeOverrides={"mdbcNoPenShiftMode": "off",
                                              "pressureForceTerm": "nonConservative", "elementMirrorPressure": True}))
    assert not result.diverged and result.nSteps == 2
    assert all(p > 0 and 0 < d < h for d, h, p, *_ in records)
    # The normal integral is minus the kernel's line integral across the floor.
    # Maple integrates the independent C4 radial polynomial on the support chord.
    source = rf"""
Digits := 50:
poly := expand((1-q)^6*(1+6*q+35/3*q^2)):
for row in {_maple_literal(records)} do
    d,h,p,rho,v := op(1..5,row):
    c := sqrt(1-(d/h)^2):
    g := -18/(Pi*h)*int(subs(q=sqrt((d/h)^2+z^2),poly),z=0..c):
    printf("PAIR %.25e %.25e\n",evalf(-2*p*g/rho),evalf(2*rho*v*g)):
end do:
quit:
"""
    proc = subprocess.run([maple, "-q"], input=source, text=True, capture_output=True, check=True, timeout=120)
    expected = tensor([[float(x) for x in line.split()[1:]] for line in proc.stdout.splitlines()
                       if line.startswith("PAIR ")])
    actual = tensor([r[5:7] for r in records])
    assert expected.shape == actual.shape, proc.stdout + proc.stderr
    assert expected[:, 0].min() > 9.81 and expected[:, 1].abs().max() > 1e-5
    tol = 3e-5 if like.dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    print("Initial floor-row net vertical acceleration (m/s²)", records[0][-1])
