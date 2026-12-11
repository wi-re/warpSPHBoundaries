"""Use the registered dam-break solver for Cantero-Chinchilla et al. S1E2U."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_mirrored_hydrostatic_tank import filled_strip, fixed_tank_walls, rectangular_wall
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import boundaryRegion, buildRegionSystem, fluidRegion, shapeSdf
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.configurations.region import BCType
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.media import encodeFrames
from warpSPHBoundaries import fluxbridge as fb
from warpSPHPlotting.export import export_particles_vtp

LENGTH, HEIGHT, GATE = 15.0, 1.0, 9.275


def read_experiment(path):
    """Read the authors' Setup1/Exp2 workbook in its original station coordinates."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        labels, columns, *rows = list(book.active.values)
    finally:
        book.close()
    profiles = {}
    for index in range(0, len(labels), 3):
        if columns[index:index + 3] != ('x (m)', 'zs (m)', 'zb (m)'):
            raise ValueError('Expected streamwise, surface and bed coordinates in metres')
        time = float(labels[index].split()[2])
        profiles[time] = sorted(row[index:index + 3] for row in rows
                                if all(isinstance(x, (float, int)) for x in row[index:index + 3]))
    return profiles


def attach_analytic_walls(ctx, state, bed):
    # Tile the measured piecewise-linear bed as contiguous triangular strips.
    # The two end walls sit on the bed without an overlapping solid volume.
    points = state.positions.new_tensor(bed)
    thickness = ctx.param('band') * ctx.config.dx
    side = points.new_tensor((thickness, 0.0))
    down = points.new_tensor((0.0, -thickness))
    points = torch.cat((points[:1] - side, points, points[-1:] + side))
    beneath = points + down

    def strip(a, b, c, d):
        return filled_strip(a, b, c, d, 1)

    faces, exposed = torch.vmap(strip)(points[:-1], points[1:], beneath[:-1], beneath[1:])
    bed_wall = fb.Discretization('triangles', faces.reshape(-1, 3, 2), exposed_edges=exposed.flatten())
    walls = [bed_wall]
    for end, outward in ((points[1], -side), (points[-2], side)):
        top = torch.stack((end[0], end.new_tensor(HEIGHT / 2)))
        walls.append(rectangular_wall(end, top, outward, 1))
    return fixed_tank_walls(state, walls, wall_kind=BCType.noSlip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('reference', type=Path, help='Authors’ unsteady Setup 1 Experiment 2 data.xlsx')
    parser.add_argument('--nx', type=int, default=50, help='Spacings per metre of flume height')
    parser.add_argument('--until', type=float, default=15.0)
    parser.add_argument('--cuda-graph', action='store_true', help='Use the runner’s CUDA graph execution')
    parser.add_argument('--snapshot-at', type=float, action='append', default=[], metavar='TIME',
                        help='Also record the first accepted state at or after this time in seconds')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'
    profiles = read_experiment(args.reference)
    surface = median(z for _, z, _ in profiles[0.0])
    bed = [(x, zb) for x, _, zb in profiles[2.0]]
    # Extend the first and last measured bed segments to the end walls.
    for x, (a, b), index in ((0.0, bed[:2], 0), (LENGTH, bed[-2:], len(bed) + 1)):
        bed.insert(index, (x, a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])))
    bed_xy = [(x - LENGTH / 2, z - HEIGHT / 2) for x, z in bed]
    snapshots = []
    snapshot_times = iter(sorted(time for time in set(profiles).union(args.snapshot_at) if 0 <= time <= args.until))
    next_snapshot = next(snapshot_times, None)

    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        ctx.config.domain.min += ctx.config.dx / 2
        ctx.config.domain.max += ctx.config.dx / 2
        # Keep the configured wall band below the lowest measured bed point.
        # Whole spacings preserve the phase of the existing fluid lattice.
        bed_below_datum = max(0., -min(z for _, z in bed))
        ctx.config.domain.min[1] -= ceil(bed_below_datum / ctx.config.dx) * ctx.config.dx

    def build(ctx):
        roof = HEIGHT / 2 + 2 * ctx.spec.n_h * ctx.config.dx
        # The polygon primitive is positive inside the wetted cross-section.
        walls = shapeSdf('polygon', args=[[*bed_xy, (LENGTH / 2, roof), (-LENGTH / 2, roof)]])
        pool = shapeSdf('box', args=[[GATE / 2, (surface + .05) / 2]],
                        offset=[(GATE - LENGTH) / 2, (surface - .05 - HEIGHT) / 2])
        regions = [fluidRegion(ctx, pool)]
        if not analytic:
            regions.append(boundaryRegion(ctx, walls, kind=BCType.noSlip))
        system = buildRegionSystem(ctx, regions, solidSdfs=(walls,) if analytic else ())
        if analytic:
            system.state = attach_analytic_walls(ctx, system.state, bed_xy)
        return system

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        fluid = state.kinds == 0
        setup.update(walls=args.walls, dx_m=ctx.config.dx, n_fluid=int(fluid.sum()),
                     c0=ctx.schemeConfig.fluid.fixedSoundSpeed,
                     initial_fluid={field: sha256(getattr(state, field)[fluid].cpu().numpy().tobytes()).hexdigest()
                                    for field in ('positions', 'velocities', 'masses', 'supports', 'densities')})

    def observe(ctx, system):
        nonlocal next_snapshot
        if next_snapshot is not None and ctx.readTime(system) >= next_snapshot:
            state = system.state
            time = ctx.readTime(system)
            path = output / f'profile-{next_snapshot:g}s.vtp'
            export_particles_vtp(path, state, dict(kind=state.kinds, density=state.densities,
                                                  mass=state.masses, velocity=state.velocities),
                                 metadata=dict(time=time))
            snapshots.append(dict(target_s=next_snapshot, actual_s=time, file=path.name))
            next_snapshot = next(snapshot_times, None)
        return {}

    setup = {}
    speed = Field('velocities', f'{args.walls.capitalize()} walls · Speed (m/s)', mapping='L2Norm', vMin=0.)
    plot, update = particlePlot([speed], figsize=(24, 6))
    case = replace(dambreakCase, configureScheme=configure, buildSystem=build, initialConditions=initialize,
                   diagnostics=observe, setupPlot=plot, updatePlot=update)
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        device='cuda:0', precision='float32', L=HEIGHT, nx=args.nx, kernel='Wendland4',
        integrationScheme='symplecticEuler', tLimit=args.until, cudaGraph=args.cuda_graph,
        plot=True, show=False, video=False, plotBackend='vispy', plotInterval=max(1, 3*args.nx),
        store=False, quiet=True, progress=True, exportRoot=str(output),
        params=dict(W=LENGTH, fillRatio=surface / HEIGHT, fluidWidth=GATE / LENGTH,
                    alignBoundaryLattice=False, semiPeriodic=False, fullyPeriodic=False, wallPeriodic=False,
                    obstacleActive=False, hydrostaticInit=True, machTarget=.1, wallBC='noSlip',
                    shifting=True, markerSize=3),
        schemeOverrides=dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative'),
    )
    spec.save(output / 'caseSpec.json')
    (output / 'reference.json').write_text(json.dumps(dict(profiles=profiles, bed=bed, surface_m=surface)) + '\n')
    result = run(case, spec)
    setup.update(end_s=result.trajectory[-1]['t'], steps=result.nSteps, diverged=result.diverged,
                 stop_reason=result.stopReason, snapshots=snapshots)
    (output / 'summary.json').write_text(json.dumps(setup, indent=2) + '\n')
    if not encodeFrames(result.ctx.imagePath, str(output), gif=False):
        raise RuntimeError('No velocity video was encoded')


if __name__ == '__main__':
    main()
