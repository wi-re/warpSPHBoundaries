"""Compare the pressure pairs on the split-wall, free-surface hydrostatic tank."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.rigidBody.loads import BodyLoadChannel
from warpSPH.runner import CaseSpec, run
from warpSPHPlotting.export import export_particles_vtp, write_time_series_pvd

from run_square_pressure_pair import product_pressure_pair
from check_mirrored_hydrostatic_tank import observe, tank_case, tank_system


def experiment(source, out, mode, mirrored_continuity):
    if mode not in ('mirror', 'product'):
        raise ValueError(f'Unsupported tank pressure pair: {mode}')
    out.mkdir(parents=True, exist_ok=True)
    case, _ = tank_case(out, shifting=True)
    spec = CaseSpec.load(source).merged(exportRoot=str(out), progress=False)
    initial = {}
    samples = []
    accepted = 0
    latest = None
    weight = None
    channel = BodyLoadChannel.pressure

    def initialize(ctx, system):
        nonlocal weight
        case.initialConditions(ctx, system)
        state = system.state
        weight = float(state.masses.double().sum()) * ctx.param('gravityMagnitude')
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            nonlocal latest
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            loads = result[-1]
            latest = loads.bodies[:, channel, 1]
            if not initial:
                a, state = result[0].dvdt, result[2]
                box = ctx.scratch['interiorDomain']
                half = .5 * config.dx
                corner = box.min + half
                row = state.positions[:, 1] == corner[1]
                mid = row & (state.positions[:, 0].abs() < config.dx)
                initial.update(weight=weight, rms_a=float(a.norm(dim=1).square().mean().sqrt()),
                               peak_a=float(a.norm(dim=1).max()), floor_ay=float(a[mid, 1].mean()),
                               corner_a=a[(state.positions == corner).all(1)].tolist(),
                               top_ay=float(a[state.positions[:, 1] == state.positions[:, 1].max(), 1].mean()),
                               initial_sha256={k: sha256(getattr(state, k).cpu().contiguous().numpy().tobytes()).hexdigest()
                                               for k in ('positions','velocities','supports','densities','masses')})
                assert bool(loads.measured[0, channel])
                initial['floor_support'] = -float(latest[0])
                initial['wall_support'] = -float(latest.sum())
                (out/'first.json').write_text(json.dumps(initial, indent=2))
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

    def record(ctx, system):
        state = system.state
        box = ctx.scratch['interiorDomain']
        t = ctx.readTime(system)
        path = out/'particles'/f'frame_{len(samples):05}.vtp'
        export_particles_vtp(path, state, dict(uid=state.UIDs, velocity=state.velocities),
                             domain=ctx.config.domain, metadata=dict(time=t, dx=ctx.config.dx,
                             lower=box.min.tolist(), upper=box.max.tolist()))
        samples.append((t, path))

    def diagnostics(ctx, system):
        nonlocal accepted
        row = observe(ctx, system, ceiling=True)
        if latest is not None:
            row.update(floor_support=-float(latest[0]), wall_support=-float(latest.sum()))
        if accepted % 100 == 0:
            record(ctx, system)
        accepted += 1
        return row

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm', vMin=0., vMax=.8)],
                                figsize=(11, 6))
    driver = replace(case, buildSystem=partial(tank_system, split_rectangles=True),
                     initialConditions=initialize, diagnostics=diagnostics, setupPlot=plot, updatePlot=update)
    pairing = nullcontext() if mode == 'mirror' else product_pressure_pair(not mirrored_continuity)
    with pairing as counts:
        result = run(driver, spec)
    if samples[-1][0] != result.trajectory[-1]['t']:
        record(result.ctx, result.state)
    write_time_series_pvd(out/'particles'/'tank.pvd', samples)
    report = dict(first=initial, steps=result.nSteps, last=result.trajectory[-1], diverged=result.diverged,
                  stop=result.stopReason, video=result.videoPath, drift=counts)
    (out/'trajectory.json').write_text(json.dumps(result.trajectory))
    (out/'summary.json').write_text(json.dumps(report, indent=2))
    print(mode, result.nSteps, report['last'], result.stopReason, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='Case spec from the full split-rectangle hydrostatic tank')
    parser.add_argument('output', type=Path)
    parser.add_argument('mode', choices=('mirror', 'product'))
    parser.add_argument('--mirror-continuity', action='store_true')
    args = parser.parse_args()
    experiment(args.spec, args.output.resolve(), args.mode, args.mirror_continuity)
