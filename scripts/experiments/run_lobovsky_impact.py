"""Measure the 300 mm Lobovský dam-break impact with the current δ-SPH walls."""

import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_mirrored_hydrostatic_tank import tank_system
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.runner import CaseSpec, run


TANK_WIDTH = 1.61
TANK_HEIGHT = 0.60
FILL_HEIGHT = 0.30
RESERVOIR_WIDTH = 0.60
GAUGE_HEIGHTS = (0.003, 0.015, 0.030, 0.080)
GAUGE_RADIUS = 0.0021


def configure(ctx):
    dambreakCase.configureScheme(ctx)
    # Phase the regular lattice so the nominal tank and reservoir faces lie
    # between rows. The published geometry and probe positions stay fixed.
    ctx.config.domain.min += ctx.config.dx / 2
    ctx.config.domain.max += ctx.config.dx / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('--nx', type=int, default=120, help='Particle spacings over the tank height')
    parser.add_argument('--until', type=float, default=0.70)
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'

    setup = {}

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == 0
        interval = ctx.scratch['interiorDomain']
        setup.update(
            walls=args.walls,
            dx_m=float(ctx.config.dx),
            fluid_particles=int(fluid.sum()),
            tank_min_m=interval.min.tolist(),
            tank_max_m=interval.max.tolist(),
            fluid_min_m=state.positions[fluid].amin(0).tolist(),
            fluid_max_m=state.positions[fluid].amax(0).tolist(),
            gauge_heights_m=GAUGE_HEIGHTS,
            gauge_radius_m=GAUGE_RADIUS,
            wall_impulse=ctx.schemeConfig.mdbcNoPenShiftMode,
            shifting=ctx.schemeConfig.shiftProperties.active,
            sound_speed_m_s=float(ctx.schemeConfig.fluid.fixedSoundSpeed),
            initial_fluid={
                key: sha256(getattr(state, key)[fluid].detach().cpu().numpy().tobytes()).hexdigest()
                for key in ('positions', 'velocities', 'densities', 'masses', 'supports')
            },
        )
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')

    case = replace(
        dambreakCase, configureScheme=configure, initialConditions=initialize,
        buildSystem=partial(tank_system, split_rectangles=True) if analytic else dambreakCase.buildSystem,
    )
    # Keep the current dam-break wall model and use Lobovský's sensor geometry
    # with warpSPH's existing per-step pressure diagnostic. The 2D tank uses
    # instantaneous gate removal and the current closed rectangular wall layout.
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        device='cuda:0', precision='float32', cudaGraph=False,
        L=TANK_HEIGHT, nx=args.nx, kernel='Wendland4', tLimit=args.until,
        plot=False, video=False, show=False, store=False, progress=args.progress,
        exportRoot=str(output),
        params=dict(W=TANK_WIDTH, fillRatio=FILL_HEIGHT / TANK_HEIGHT,
                    fluidWidth=RESERVOIR_WIDTH / TANK_WIDTH, alignBoundaryLattice=False,
                    semiPeriodic=False, fullyPeriodic=False, wallPeriodic=False,
                    obstacleActive=False, hydrostaticInit=True, machTarget=0.1,
                    wallBC='noSlip', shifting=True,
                    pressureProbeHeights=list(GAUGE_HEIGHTS), pressureProbeDiscRadius=GAUGE_RADIUS),
        schemeOverrides=dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative'),
    )
    spec.save(output / 'caseSpec.json')
    result = run(case, spec)
    rows = result.trajectory
    (output / 'trajectory.json').write_text(json.dumps(rows) + '\n')
    samples = [row for row in rows if row['step'] >= 0]
    for row in samples:
        for gauge in range(len(GAUGE_HEIGHTS)):
            if f'pProbe{gauge}Star' not in row:
                raise RuntimeError(f"Missing pressure for gauge {gauge + 1} at step {row['step']}")
    summary = dict(**setup, steps=result.nSteps, end_time_s=rows[-1]['t'],
                   diverged=result.diverged, stop_reason=result.stopReason,
                   pressure_samples=len(samples),
                   max_penetrating=max(row.get('nPenetrating', 0) for row in rows))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    return int(result.diverged)


if __name__ == '__main__':
    sys.exit(main())
