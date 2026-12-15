"""Run warpSPH on the initial particles exported by the stock benchmark."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

from warpSPHCases.dualsphysics import stock_options

import numpy as np
import torch


def number(log, name):
    return float(re.search(rf'^{name}=([-+.eE\d]+)', log, re.MULTILINE)[1])


def native_ghosts(path, wall_rows):
    """Read the wall-to-ghost displacement recorded by JSph::ConfigBoundNormals."""
    vtk = path.read_bytes()
    points = re.search(rb'\nPOINTS (\d+) float\n', vtk)
    ids = re.search(rb'\nSCALARS Idp int\nLOOKUP_TABLE default\n', vtk)
    normals = re.search(rb'\nNormal 3 (\d+) float\n', vtk)
    count = int(points[1])
    assert int(normals[1]) == count == len(wall_rows)
    site = np.frombuffer(vtk, dtype='>f4', count=3 * count, offset=points.end()).reshape(-1, 3)[:, [0, 2]]
    idp = np.frombuffer(vtk, dtype='>i4', count=count, offset=ids.end())
    offset = np.frombuffer(vtk, dtype='>f4', count=3 * count, offset=normals.end()).reshape(-1, 3)[:, [0, 2]]
    order = np.argsort(idp)
    original = np.searchsorted(idp[order], wall_rows[:, 2])
    rows = order[original]
    np.testing.assert_array_equal(idp[rows], wall_rows[:, 2])
    np.testing.assert_array_equal(site[rows], wall_rows[:, :2].astype(np.float32))
    return offset[rows].astype(np.float64)


def recorded_timesteps(path, records):
    with path.open() as stream:
        steps = np.loadtxt((line[len('ACCEPTED_DT,'):] for line in stream if line.startswith('ACCEPTED_DT,')),
                           delimiter=',', ndmin=2)
    starts, increments = steps[:, 1:3].T
    np.testing.assert_array_equal(steps[:, 0], np.arange(len(steps)))
    np.testing.assert_array_equal(starts[1:], starts[:-1] + increments[:-1])
    if starts[0] != 0 or not np.isfinite(steps).all() or not np.all(increments > 0):
        raise ValueError(f'Invalid native timestep record in {path}')
    times = np.r_[starts, starts[-1] + increments[-1]]
    frames = np.cumsum([int(row['Steps'].replace(',', '')) for row in records])
    if frames[-1] != len(increments):
        raise ValueError(f'{path} has {len(increments)} accepted steps, expected {frames[-1]}')
    np.testing.assert_allclose(times[frames], [float(r['TimeStep [s]']) for r in records], atol=1e-12, rtol=0)
    # The runner also asks for the next step after accepting its final state.
    return times, np.r_[increments, min(steps[-1, 3:5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path, help='Case directory from a stock DualSPHysics run')
    parser.add_argument('output', type=Path)
    parser.add_argument('scheme', choices=('deltaSPH', 'DualSPHysics'))
    parser.add_argument('--source', type=Path, help='Use warpSPH from this src directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--until', type=float)
    parser.add_argument('--native-step-log', type=Path, help='Use accepted steps recorded by observe_accepted_dt.patch')
    parser.add_argument('--execution', choices=('eager', 'graph', 'auto'), default='eager')
    args = parser.parse_args()
    if args.source:
        sys.meta_path[:] = [finder for finder in sys.meta_path
                            if type(finder).__module__ != '_warpSPH_editable']
        sys.path.insert(0, str(args.source.resolve()))

    import warpSPH
    from warpSPH.cases.common.weaklyCompressible import shapeSdf
    from warpSPH.configurations.region import BCType, ParticleRegion, RegionType
    from warpSPH.enumTypes import EquationOfState, PressureForceScheme, ViscosityTerm
    from warpSPH.geometry import ParticleSet
    from warpSPH.initializers import initializeWeaklyCompressibleSimulation
    from warpSPH.modules.timestep import defaultTimestep
    from warpSPH.rigidBody import attachRigidBodies
    from warpSPH.runner import Case, CaseSpec, run
    from warpSPHCore import DomainDescription, ParticleType, get_torch_precision

    if args.source and not Path(warpSPH.__file__).is_relative_to(args.source.resolve()):
        raise RuntimeError(f'Unexpected warpSPH source {warpSPH.__file__}')
    native = args.native.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = json.loads((native / 'spec.json').read_text())
    log = (native / 'run/Run.out').read_text()
    case_name = re.search(r'^CaseName="([^"]+)"', log, re.MULTILINE)[1]
    xml = ET.parse(native / f'{case_name}.xml').getroot()
    boundary = stock_options(xml) if args.scheme == 'DualSPHysics' else None
    constants = {key: float(xml.find(f'execution/constants/{key}').get('value'))
                 for key in ('massfluid', 'massbound', 'h', 'b', 'gamma', 'rhop0')}
    name = spec['case']
    dp = spec['spacing_m']
    until = spec['duration_s'] if args.until is None else args.until
    periodic = name == 'periodic'
    weir = name in ('triangular', 'cantero')
    rho0 = constants['rhop0']
    support = 2 * constants['h']
    dt = number(log, 'DtIni')
    c0 = (constants['b'] * constants['gamma'] / rho0)**.5
    nu = .0185 if name == 'couette' else spec.get('kinematic_viscosity_m2_s', 0.)
    shift = bool(spec.get('shifting', 0))
    initial = native / 'run/data/PartCsv_0000.csv'
    data = np.loadtxt(initial, delimiter=';', skiprows=1, usecols=(0, 2, 3, 4, 6, 7, 8))
    fluid = data[data[:, 6] == 3]
    fluid = fluid[np.argsort(fluid[:, 2])]
    if periodic:
        # GenCase computes the periodic width from the exported lattice. Use
        # the actual translations that move periodic copies in the native run.
        periods = []
        for axis, component in (('X', 0), ('Z', 2)):
            translation = re.search(rf'^Periodic{axis}inc=\(([^)]+)\)', log, re.MULTILINE)[1]
            periods.append(abs(float(translation.split(',')[component])))
        low = tuple((spec['length_m'] - width)/2 for width in periods)
        high = tuple(origin + width for origin, width in zip(low, periods))
    else:
        bounds = re.search(r'^MapRealPos\(final\)=\(([^)]+)\)-\(([^)]+)\)', log, re.MULTILINE)
        low, high = (tuple(float(triple.split(',')[i]) for i in (0, 2)) for triple in bounds.groups())
        if weir and spec['outlet']:
            # Leave room for the discharged liquid, as in the standing Warp case.
            low = (low[0], min(low[1], -.5 * 9.81 * until**2 - spec['height']))
            high = (max(high[0], spec['length'] + 2 * (2 * 9.81 * spec['depth'])**.5 * until), high[1])

    def configure(ctx):
        def cast(values):
            return torch.tensor(values, device=ctx.device, dtype=ctx.dtype)

        ctx.config.domain = DomainDescription(cast(low), cast(high),
            torch.tensor((periodic, periodic), dtype=torch.bool, device=ctx.device), 2)
        ctx.config.dx = dp
        scheme = ctx.schemeConfig
        scheme.fluid.restDensity = rho0
        scheme.fluid.fixedSoundSpeed = c0
        if boundary is None:
            scheme.fluid.eosType = EquationOfState.stiffTait
            scheme.pressureForceTerm = PressureForceScheme.nonConservative
            scheme.mdbcNoPenShiftMode = 'off' if weir or periodic else 'finalize'
            scheme.diffusionParams.inviscid = nu == 0.
            scheme.diffusionParams.inviscidAlpha = .01 if weir else 0.
            scheme.diffusionParams.approachOnly = True
            scheme.diffusionParams.viscidNu = nu
            scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        else:
            boundary.configure(scheme)
        scheme.fluid.polytropicExponent = constants['gamma']
        scheme.surfaceDetectionConfig.active = weir
        scheme.shiftProperties.active = shift
        scheme.gravityConfig.active = weir

    def build(ctx):
        def cast(values):
            return torch.tensor(values, device=ctx.device, dtype=ctx.dtype)

        def particles(rows, mass):
            positions = cast(rows[:, :2])
            return ParticleSet(positions, positions.new_full((len(rows),), support),
                               positions.new_full((len(rows),), mass / rho0), cast(rows[:, 5]))

        # Imported particles already carry their region classification.
        regions = [ParticleRegion(None, RegionType.Fluid, particles(fluid, constants['massfluid']),
                                 initialConditions={'velocities': cast(fluid[:, 3:5]),
                                                    'densities': cast(fluid[:, 5])})]
        if not periodic:
            walls = data[data[:, 6] != 3]
            if name == 'couette':
                definitions = [(shapeSdf('circle', .2), BCType.noSlip, walls[walls[:, 6] == 1]),
                               (shapeSdf('circle', .5, invert=True), BCType.noSlip, walls[walls[:, 6] == 0])]
            elif name == 'green':
                definitions = [(shapeSdf('box', args=[[.5, .5]], invert=True), BCType.freeSlip, walls)]
            else:
                bed = [tuple(point) for point in spec['bed']]
                length, height = spec['length'], spec['height']
                band = 4 * dp
                vertices = [(0., height), *bed, (length, -band), (-band, -band), (-band, height)] \
                    if spec['outlet'] else [*bed, (length, height + 2 * support), (0., height + 2 * support)]
                definitions = [(shapeSdf('polygon', args=[vertices]), BCType.noSlip, walls)]
            regions.extend(ParticleRegion(sdf, RegionType.Boundary, particles(rows, constants['massbound']),
                                          kind=BCType[boundary.velocity] if boundary else kind)
                           for sdf, kind, rows in definitions)
        ctx.config.regions = ctx.schemeConfig.regions = regions
        system = initializeWeaklyCompressibleSimulation(regions, ctx.config, ctx.schemeConfig,
            ctx.SimulationSystem, ctx.SimulationState, verbose=False)
        read_normals = boundary.density != 'dualsphysicsDBC' if boundary else (not weir or spec.get('mdbc'))
        if not periodic and read_normals:
            offsets = native_ghosts(native / 'run/CfgInit_NormalsGhost.vtk',
                                    np.concatenate([rows for _, _, rows in definitions]))
            state = system.state
            walls = torch.nonzero(state.kinds == ParticleType.Boundary.value).flatten()
            if boundary is None:
                has_native_offset = (offsets != 0).any(axis=1)
                walls = walls[torch.tensor(has_native_offset, device=ctx.device)]
                offsets = offsets[has_native_offset]
            # Stock zero normals identify walls that skip ghost reconstruction.
            ctx.scratch['native_ghost_matches'] = len(offsets)
            offsets = cast(offsets)
            ghosts = state.ghostIndices[walls]
            state.positions[ghosts] = state.positions[walls] + offsets
            state.ghostOffsets[ghosts] = offsets
            state.ghostOffsets[walls] = -offsets
        return system

    def initialize(ctx, system):
        if name == 'couette':
            system.state = attachRigidBodies(system.state, ctx.config.regions)
            system.state.bodyVelocities[0, 2] = 1.
        state = system.state
        mask = state.kinds == ParticleType.Fluid.value
        for field, values in [('positions', fluid[:, :2]), ('velocities', fluid[:, 3:5]), ('densities', fluid[:, 5])]:
            np.testing.assert_array_equal(getattr(state, field)[mask].detach().cpu().numpy(),
                                          values.astype(str(ctx.dtype).removeprefix('torch.')))
        if not periodic:
            walls = torch.nonzero(state.kinds == ParticleType.Boundary.value).flatten()
            positions = state.positions[walls].detach().cpu().numpy()
            ghosts = state.positions[state.ghostIndices[walls]].detach().cpu().numpy()
            np.savez(output / 'initial-wall-geometry.npz', positions=positions, ghosts=ghosts)
        setup = dict(source=str(Path(warpSPH.__file__).resolve()), native=str(native),
                     initial_csv_sha256=sha256(initial.read_bytes()).hexdigest(),
                     scheme=ctx.spec.scheme, surface_detection=ctx.schemeConfig.surfaceDetectionConfig.active,
                     density_diffusion=ctx.schemeConfig.diffusionParams.densityDiffusionTerm.name,
                     time_centred_continuity=ctx.schemeConfig.timeCentredContinuity, shifting=shift,
                     sound_speed_m_s=c0, support_m=support, initial_dt_s=dt, rest_density_kg_m3=rho0,
                     stock_ghost_matches=ctx.scratch.get('native_ghost_matches', 0),
                     fluid_count=len(fluid), kinds=torch.unique(state.kinds, return_counts=True)[1].tolist())
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')

    interval = spec['output_interval_s']
    final_step = None
    timestep = defaultTimestep if weir else None
    if weir and args.native_step_log is None:
        targets = iter(sorted({*(i * interval for i in range(int(until / interval) + 1)), until}))
    else:
        with (native / 'run/RunPARTs.csv').open() as stream:
            records = [row for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]
        saved = [float(row['TimeStep [s]']) for row in records]
        if args.until is None and saved[-1] >= until:
            # Stop on the same accepted step even if the native solver overshot
            # the requested end time by one fixed step.
            final_step = sum(int(row['Steps'].replace(',', '')) for row in records)
            until = saved[-1]
        if args.native_step_log is not None:
            if get_torch_precision() != torch.float64:
                raise ValueError('Native adaptive step replay requires FP64')
            times, increments = recorded_timesteps(args.native_step_log, records)
            dt = float(increments[0])

            def timestep(ctx, system):
                time = ctx.readTime(system)
                step = int(np.searchsorted(times, time - 1e-12))
                if step >= len(times) or abs(times[step]-time) > 1e-12:
                    raise ValueError(f'Accepted time {time} is absent from the native timestep record')
                return float(increments[step])
        targets = iter(saved)
    target = next(targets)
    sampled_time = None

    def sample(system, time):
        nonlocal sampled_time
        if sampled_time == time:
            return
        state = system.state
        mask = state.kinds == ParticleType.Fluid.value
        fields = torch.column_stack((state.positions[mask], state.velocities[mask],
                                     state.densities[mask], state.UIDs[mask])).detach().cpu().numpy()
        path = output / f'part-{time:015.9f}.npz'
        pending = path.with_suffix('.pending.npz')
        surface = state.surfaceIndicators
        extra = {} if surface is None else {'surface': surface[mask].bool().detach().cpu().numpy()}
        np.savez_compressed(pending, fields=fields, time=time, **extra)
        pending.replace(path)
        sampled_time = time

    def observe(ctx, system):
        nonlocal target
        time = ctx.readTime(system)
        if target is not None and time >= target - 1e-10:
            sample(system, time)
            while target is not None and target <= time + 1e-10:
                target = next(targets, None)
        return {}

    case = Case(name=name, scheme=args.scheme, buildSystem=build, configureScheme=configure,
                initialConditions=initialize, diagnostics=observe, timestep=timestep)
    case_spec = CaseSpec(caseName=name, scheme=args.scheme, nx=round(spec.get('length_m', 1.) / dp),
                         L=spec.get('length_m', 1.), n_h=support / dp, periodic=periodic,
                         integrationScheme='symplecticEuler', nSteps=final_step, tLimit=until, dt=dt, adaptiveDt=weir,
                         cflFactor=.2, stallDtSteps=1000, stallProgress=1e-4, minDt=1e-8,
                         device=args.device, precision=str(get_torch_precision()).removeprefix('torch.'),
                         execution=args.execution,
                         exportRoot=str(output), progress=False, quiet=True)
    case_spec.save(output / 'caseSpec.json')
    start = perf_counter()
    result = run(case, case_spec)
    end = result.trajectory[-1]['t']
    sample(result.state, end)
    (output / 'summary.json').write_text(json.dumps(dict(end_s=end, steps=result.nSteps,
        diverged=result.diverged, stop_reason=result.stopReason, wall_seconds=perf_counter() - start,
        graph_allocated='stepGraph' in result.ctx.scratch), indent=2) + '\n')


if __name__ == '__main__':
    main()
