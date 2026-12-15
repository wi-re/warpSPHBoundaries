"""Compare current sampled and analytic walls on SPHERIC Test 10 lateral water impact."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warpSPHCases.tank import fixed_tank_walls
from check_mirrored_hydrostatic_tank import tank_geometry
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import buildRegionSystem, fluidRegion, shapeSdf
from warpSPH.cases.freeSurface.sloshingTank import _probePressure, sloshingTankCase
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.media import encodeFrames


def build_analytic(ctx):
    fill = ctx.param('fillDepth')
    tank = shapeSdf('box', args=[[0.5 * ctx.spec.L, 0.5 * fill]], offset=[0., 0.5 * fill])
    system = buildRegionSystem(ctx, [fluidRegion(ctx, tank)])
    walls = tank_geometry(ctx, True, width=ctx.spec.L, height=ctx.param('tankHeight'))
    system.state = fixed_tank_walls(system.state, walls)
    return system


def diagnostics(ctx, system):
    state = system.state
    fluid = state.kinds == 0
    positions = state.positions[fluid]
    masses = state.masses[fluid]
    densities = state.densities[fluid]
    square_speed = state.velocities[fluid].square().sum(dim=-1)
    domain = ctx.scratch['interiorDomain']
    clearance = torch.minimum(positions - domain.min, domain.max - positions).amin(dim=-1)
    speed, energy, volume, minimum, outside = torch.stack((
        square_speed.max().sqrt(), 0.5 * (masses * square_speed).sum(),
        (masses / densities).sum(), clearance.min(),
        (clearance < -0.5 * ctx.config.dx).sum().to(densities.dtype),
    )).cpu().tolist()
    pressure = weaklyCompressibleEOS(state, ctx.schemeConfig)
    pressure *= ctx.param('rho0Physical') / ctx.schemeConfig.fluid.restDensity
    probe = _probePressure(ctx, state, pressure)
    return dict(maxVelocity=speed, kineticEnergy=energy, volume=volume,
                minClearance=minimum, nPenetrating=int(outside),
                sensorPressureProbe=0. if probe is None else probe, sensorWet=probe is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('--scheme', choices=('deltaSPH', 'DualSPHysics'), default=sloshingTankCase.scheme)
    parser.add_argument('--until', type=float, default=7.)
    parser.add_argument('--nx', type=int, default=200)
    parser.add_argument('--roll-data', type=Path)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'
    setup = {}

    def initialize(ctx, system):
        sloshingTankCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == 0
        setup.update(
            walls=args.walls, dx_m=ctx.config.dx, fluid_particles=int(fluid.sum()),
            sound_speed_m_s=float(ctx.schemeConfig.fluid.fixedSoundSpeed),
            initial_fluid={
                name: sha256(getattr(state, name)[fluid].detach().cpu().numpy().tobytes()).hexdigest()
                for name in ('positions', 'velocities', 'masses', 'densities', 'supports')
            },
        )
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')

    speed = Field('velocities', f'{args.walls.capitalize()} walls · Speed (m/s)',
                  colorMap='viridis', mapping='L2Norm', vMin=0.)
    setup_plot, update_plot = particlePlot([speed], figsize=(20, 12))
    case = replace(
        sloshingTankCase, buildSystem=build_analytic if analytic else sloshingTankCase.buildSystem,
        initialConditions=initialize, diagnostics=diagnostics,
        setupPlot=setup_plot, updatePlot=update_plot,
    )
    overrides = dict(elementMirrorPressure=analytic)
    if args.scheme == 'deltaSPH':
        overrides['pressureForceTerm'] = 'nonConservative'
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        scheme=args.scheme, device='cuda:0', precision='float32', nx=args.nx, tLimit=args.until,
        plot=not args.no_video, video=False, show=False, plotBackend='vispy',
        plotInterval=150, exportRoot=str(output), progress=True, store=False,
        params=dict(wallBC='noSlip', shifting=True, shiftScheme='deltaSPH',
                    shiftProjection='surfaceNormal', markerSize=4,
                    **({'rollDataFile': str(args.roll_data.resolve())} if args.roll_data else {})),
        schemeOverrides=overrides,
    )
    spec.save(output / 'caseSpec.json')
    result = run(case, spec)
    rows = result.trajectory
    fields = ('t', 'step', 'sensorPressureProbe', 'sensorWet', 'maxVelocity',
              'kineticEnergy', 'volume', 'minClearance', 'nPenetrating')
    np.savez_compressed(output / 'series.npz', **{name: [row[name] for row in rows] for name in fields})
    summary = dict(**setup, end_time_s=rows[-1]['t'], steps=result.nSteps, diverged=result.diverged,
                   stop_reason=result.stopReason)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if not args.no_video and not encodeFrames(result.ctx.imagePath, str(output), gif=False):
        raise RuntimeError('The runner did not encode a velocity video')
    return int(result.diverged)


if __name__ == '__main__':
    sys.exit(main())
