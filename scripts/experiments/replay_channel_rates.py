"""Compare two production predictor RHS evaluations on one sampled channel state."""

import csv
from dataclasses import replace
import json
import sys

import numpy as np
import torch


def _read_probe(log, directory):
    lines = log.read_text().splitlines()
    def records(prefix):
        rows = [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]
        if not rows:
            raise ValueError(f'{log} contains no {prefix.rstrip(",")} records')
        return np.loadtxt(rows, delimiter=',')

    def by_id(a):
        if not np.isfinite(a).all() or len(np.unique(a[:, 0])) != len(a):
            raise ValueError('Duplicate IDs or nonfinite data in the DualSPHysics probe')
        return a[np.argsort(a[:, 0])]

    pairs = records('STATE_PAIR,')
    f, b = (by_id(pairs[pairs[:, 1] == k]) for k in (0, 1))
    np.testing.assert_array_equal(f[:, 0], b[:, 0])
    np.testing.assert_array_equal(f[:, 2:9], b[:, 2:9])
    assert np.unique(f[:, 2]).size == 1
    with (directory / 'RunPARTs.csv').open() as stream:
        frames = {float(r['TimeStep [s]']): int(r['Part']) for r in csv.DictReader(stream, delimiter=';')
                  if r['Part'].isdigit()}
    part = min(frames, key=lambda t: abs(t - f[0, 2]))
    np.testing.assert_allclose(part, f[0, 2], atol=1e-12, rtol=0)

    def fluid_frame(part_number):
        with (directory / 'data' / f'PartCsv_{part_number:04}.csv').open() as stream:
            rows = csv.DictReader(stream, delimiter=';')
            return by_id(np.array([[float(r[k]) for k in ('Idp', 'Pos.x [m]', 'Pos.z [m]', 'Vel.x [m/s]',
                                                           'Vel.z [m/s]', 'Rho [kg/m^3]')]
                                   for r in rows if int(r['Type']) == 3]))

    initial = fluid_frame(0)
    saved = fluid_frame(frames[part])
    np.testing.assert_array_equal(initial[:, 0], f[:, 0])
    np.testing.assert_array_equal(saved[:, 0], f[:, 0])
    np.testing.assert_allclose(saved[:, 1:3], f[:, 3:5], rtol=0, atol=1.2e-7)
    # The stock CSV uses eight significant decimal digits; the stage dump round-trips FP32.
    np.testing.assert_allclose(saved[:, 3:], f[:, 5:8], rtol=1e-7, atol=0)
    fits = by_id(records('WALL_FIT,')) if any(line.startswith('WALL_FIT,') for line in lines) else None
    steps = records('STEP_STATE,') if any(line.startswith('STEP_STATE,') for line in lines) else None
    return f, b, by_id(records('STATE_WALL,')), initial, fits, steps


def replay_rates(output, system, ctx, setup, log, directory):
    from warpSPH.modules.deltaSPH.densityDiffusion import computeDensityDiffusion
    from warpSPH.modules.eos import weaklyCompressibleEOS
    from warpSPH.modules.mdbc.english2025 import computeMdbcDensityEnglish2025
    from warpSPH.modules.pressure import computePressureForceSurfaceAware
    from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs

    f, b, walls, initial, fits, steps = _read_probe(log, directory)
    opts = dict(line.strip().split('=', 1) for line in (directory / 'Run.out').read_text().splitlines() if '=' in line)
    expected_kernel = {'Wendland2': '"Wendland"', 'CubicSpline': '"CubicSpline"'}[ctx.config.kernel.name]
    for k, v in [('Kernel', expected_kernel), ('Shifting', '"None"'), ('No Penetration', 'False'),
                 ('Boundary', '"mDBC"'), ('SlipMode', '"No-slip"'), ('Viscosity', '"Laminar"'),
                 ('StepAlgorithm', '"Symplectic"'), ('DensityDiffusion', '"Molteni and Colagrossi 2009"')]:
        np.testing.assert_equal(opts[k], v)
    state = system.state
    center = np.array([setup['period'], setup['gap']]) / 2
    dx = setup['dx']
    np.testing.assert_allclose([float(opts[k]) for k in ('Dp', 'KernelSize', 'Cs0', 'FixedDt')],
                               [dx, setup['support'], setup['c0'], float(ctx.config.dt)], rtol=2e-7)
    np.testing.assert_allclose([float(opts[k]) for k in ('RhopZero', 'Gamma', 'DensityDiffusionValue')],
                               [setup['rest_density'], ctx.schemeConfig.fluid.polytropicExponent,
                                ctx.schemeConfig.diffusionParams.densityDelta], rtol=2e-7)

    def host(v):
        return v.detach().cpu().numpy()

    def site_indices(kind, sites):
        rows = np.flatnonzero(host(state.kinds) == kind)
        points = host(state.positions)[rows].astype(float) + center
        cells = np.rint(points / dx - .5).astype(int)
        lookup = {tuple(c): i for c, i in zip(cells, rows)}
        assert len(lookup) == len(rows)
        mapped = np.array([lookup[tuple(c)] for c in np.rint(sites / dx - .5).astype(int)])
        assert len(np.unique(mapped)) == len(mapped)
        np.testing.assert_allclose(host(state.positions)[mapped] + center, sites, atol=2e-7, rtol=0)
        return torch.as_tensor(mapped, device=state.positions.device)

    fluid = site_indices(0, initial[:, 1:3])
    wall = site_indices(1, walls[:, 1:3])
    assert len(fluid) == setup['fluid_count'] == int((state.kinds == 0).sum())
    physical_wall = np.flatnonzero(host(state.kinds) == 1)
    extra = np.setdiff1d(physical_wall, host(wall))
    zmin, zmax = f[:, 4].min(), f[:, 4].max()
    extra_z = host(state.positions)[extra, 1] + center[1]
    assert np.all(np.maximum(zmin - extra_z, extra_z - zmax) > setup['support'])

    state.positions[fluid] = state.positions.new_tensor(f[:, 3:5] - center)
    state.velocities[fluid] = state.velocities.new_tensor(f[:, 5:7])
    state.densities[fluid] = state.densities.new_tensor(f[:, 7])
    system.t = state.positions.new_tensor(f[0, 2])
    system.adjacency = None
    if steps is not None:
        from replay_channel_step import compare_step
        compare_step(output, system.initializeNewState(), ctx, fluid, f, steps, center, setup['period'])
    observed = {}

    def capture(frame, event, result):
        if event != 'return' or result is None:
            return
        if frame.f_code is computeDensityDiffusion.__code__:
            observed['diffusion_scaling'] = frame.f_locals['drhodt_scaling']
        elif fits is not None and frame.f_code is computeMdbcDensityEnglish2025.__code__:
            rows, _, fitted = frame.f_locals['matrixFit']
            observed['fitted_ghosts'] = rows[fitted]
        elif frame.f_code is _deltaSPH_rhs.__code__:
            for key in ('drhodt_diss', 'dvdt_diss', 'dvdt_pressure', 'densityPerturbation'):
                observed[key] = frame.f_locals[key]

    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        update, adj, stage, *_ = ctx.stepFunction(system, ctx.config.dt / 2, ctx.config, ctx.schemeConfig, stageIndex=0)
    finally:
        sys.setprofile(previous)
    velocity = host(stage.velocities[fluid])
    density = host(stage.densities[fluid])
    np.testing.assert_array_equal(velocity, f[:, 5:7].astype('f4'))
    np.testing.assert_array_equal(density, f[:, 7].astype('f4'))
    pos = host(stage.positions[fluid])
    np.testing.assert_array_equal(pos, (f[:, 3:5] - center).astype('f4'))
    np.testing.assert_allclose(host(stage.masses[fluid]), float(opts['MassFluid']), rtol=2e-7)
    np.testing.assert_allclose(host(stage.supports[fluid]), float(opts['KernelSize']), rtol=2e-7)

    def pressure_acceleration(st, scheme=None):
        return host(computePressureForceSurfaceAware(st, ctx.config, scheme or ctx.schemeConfig, adj)[fluid, 1])

    reference_z = f[:, 11] + b[:, 11]
    warp_z = host(observed['dvdt_pressure'][fluid, 1])
    np.testing.assert_array_equal(warp_z, pressure_acceleration(stage))

    # Keep the force operator, positions and densities fixed. Substitute only pressure inputs.
    def with_pressures(use_fluid, use_wall, scheme=None):
        pressure = stage.pressures.clone()
        if use_fluid:
            pressure[fluid] = pressure.new_tensor(f[:, 8])
        if use_wall:
            pressure[wall] = pressure.new_tensor(walls[:, 6])
        return pressure_acceleration(replace(stage, pressures=pressure), scheme)

    kin = host(update.drhodt_kin[fluid])
    total = host(update.drhodt[fluid])
    dual_kin = f[:, 9] + b[:, 9]
    dual_diff = f[:, 10] + b[:, 10]
    scaling = host(observed['diffusion_scaling'][fluid])
    np.testing.assert_array_equal(scaling, np.full_like(scaling, scaling[0]))
    warp_length = float(scaling[0]) / (ctx.schemeConfig.diffusionParams.densityDelta * setup['c0'])
    dual_length = float(opts['KernelH'].split()[0])
    diffusion = host(observed['drhodt_diss'][fluid])
    # Diffusion is linear in its length prefactor. Hold the measured pair sum fixed.
    matched_length_diffusion = diffusion.astype(float) * (dual_length / warp_length)
    columns = dict(id=f[:, 0].astype(int), x_m=f[:, 3], z_m=f[:, 4], rho_kg_m3=density,
                   dual_continuity=dual_kin, warp_continuity=kin,
                   dual_diffusion_fluid=f[:, 10], dual_diffusion_wall=b[:, 10],
                   dual_diffusion=dual_diff, warp_diffusion=diffusion, warp_diffusion_dual_length=matched_length_diffusion,
                   dual_density_rate=dual_kin+dual_diff, warp_density_rate=total,
                   dual_fluid_pressure=f[:, 8], warp_fluid_pressure=host(stage.pressures[fluid]),
                   dual_pressure_az=reference_z, warp_pressure_az=warp_z,
                   dual_fluid_pressure_control=with_pressures(True, False),
                   dual_wall_pressure_control=with_pressures(False, True),
                   all_dual_pressure_control=with_pressures(True, True))

    def write_csv(name, cols):
        with (output / name).open('w') as stream:
            w = csv.writer(stream)
            w.writerow(cols)
            w.writerows(zip(*cols.values(), strict=True))

    if ctx.scheme.name == 'DualSPHysics':
        # The channel requests the pressure sum. Measure the reference preset's
        # inherited pressure choice on the identical recorded pressure fields.
        preset = type(ctx.schemeConfig)()
        columns['preset_pressure_az_shared'] = with_pressures(
            True, True, replace(ctx.schemeConfig, pressureForceTerm=preset.pressureForceTerm))
        from warpSPH.modules.deltaSPH.densityDiffusion import computeScalarFieldDiffusion
        from warpSPHCore import OperationDirection
        term = ctx.schemeConfig.diffusionParams.densityDiffusionTerm
        # Supply the measured mDBC densities to distinguish the diffusion operator
        # from the wall reconstruction that normally supplies its inputs.
        shared_density = stage.densities.clone()
        shared_density[wall] = shared_density.new_tensor(walls[:, 5])
        shared = replace(stage, densities=shared_density)
        def contribution(direction):
            raw = computeScalarFieldDiffusion(shared, ctx.config, adj, term, operationMode=direction)
            return scaling * host(raw[fluid])
        columns['warp_ddt1_fluid_shared'] = contribution(OperationDirection.FluidToFluid)
        columns['warp_ddt1_wall_shared'] = contribution(OperationDirection.BoundaryToFluid)
        columns['warp_ddt1_total_shared'] = contribution(OperationDirection.AllToFluid)

    wall_fields = dict(id=walls[:, 0].astype(int), z_m=walls[:, 2], dual_pressure=walls[:, 6],
                       warp_pressure=host(stage.pressures[wall]), dual_mode=walls[:, 7].astype(int))
    wall_controls = []
    if fits is not None:
        # The fit probe emits a record only for the 2D matrix branch. Check coverage
        # before comparing its centered fit with the native wall fields.
        np.testing.assert_array_equal(fits[:, 0], walls[:, 0])
        np.testing.assert_array_equal(fits[:, 1], f[0, 2])
        np.testing.assert_array_equal(fits[:, 4].astype('f4'), walls[:, 5].astype('f4'))
        ghosts = torch.where(stage.kinds == 2)[0]
        ghost_of_wall = dict(zip(host(stage.ghostIndices[ghosts]), host(ghosts), strict=True))
        assert len(ghost_of_wall) == len(ghosts)
        matched_ghosts = [ghost_of_wall[i] for i in host(wall)]
        assert np.isin(matched_ghosts, host(observed['fitted_ghosts'])).all()
        ghost_positions = host(stage.positions[matched_ghosts]) + center
        ghost_error = ghost_positions - fits[:, 2:4]
        ghost_error[:, 0] -= setup['period'] * np.rint(ghost_error[:, 0] / setup['period'])
        offsets = observed['densityPerturbation']
        wall_fields.update(dual_stored_density=walls[:, 5].astype('f4'),
                           warp_stored_density=host(stage.densities[wall]),
                           warp_density_offset=host(offsets[wall]), dual_centered_fit_offset=fits[:, 5],
                           dual_fit_condition=fits[:, 6], ghost_position_difference_m=np.linalg.norm(ghost_error, axis=1))

        # Only the resulting wall pressures enter these force replays. All fluid
        # pressures, volume weights and particle positions stay at their stage values.
        dual_densities = stage.densities.clone()
        dual_densities[wall] = dual_densities.new_tensor(walls[:, 5])
        dual_offsets = offsets.clone()
        dual_offsets[wall] = dual_offsets.new_tensor(fits[:, 5])
        for label, densities, perturbation in [('warp_stored', stage.densities, None),
                                               ('dual_stored', dual_densities, None),
                                               ('dual_centered_fit', dual_densities, dual_offsets)]:
            eos = weaklyCompressibleEOS(replace(stage, densities=densities), ctx.schemeConfig,
                                        densityPerturbation=perturbation)
            field = stage.pressures.clone()
            field[wall] = eos[wall]
            wall_fields[label + '_eos_pressure'] = host(field[wall])
            key = label + '_wall_pressure_control'
            columns[key] = pressure_acceleration(replace(stage, pressures=field))
            wall_controls.append(key)
    viscosity_comparisons = []
    if (f.shape[1], walls.shape[1]) != (12, 8):
        if (f.shape[1], walls.shape[1]) != (14, 10):
            raise ValueError('Incomplete DualSPHysics viscosity observation')
        from warpSPHCore import OperationDirection
        from warpSPH.configurations.region import BCType
        from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
        from warpSPH.modules.mdbc.viscosityVelocity import computeViscosityBoundaryVelocities

        np.testing.assert_allclose(float(opts['Visco']), ctx.schemeConfig.diffusionParams.viscidNu)
        np.testing.assert_equal(float(opts['ViscoBoundFactor']), 1.)
        np.testing.assert_equal(setup['viscosity_term'], 'morris1997')
        reference = computeViscosityBoundaryVelocities(stage, ctx.config, ctx.schemeConfig,
            adjacency=adj, wallKinds=(BCType.noSlip,), time=system.t)
        np.testing.assert_array_equal(host(reference[fluid]), velocity)
        prepared = replace(stage, velocities=reference)

        def viscous_acceleration(st, direction):
            return host(computeVelocityDiffusion(st, ctx.config, ctx.schemeConfig, adj,
                operationMode=direction, boundaryVelocitiesPrepared=True)[fluid])

        total_visc = host(observed['dvdt_diss'][fluid])
        np.testing.assert_array_equal(total_visc, viscous_acceleration(prepared, OperationDirection.AllToAll))
        fluid_visc = viscous_acceleration(prepared, OperationDirection.FluidToFluid)
        wall_visc = viscous_acceleration(prepared, OperationDirection.BoundaryToFluid)
        # Substitute only the wall velocity supplied to viscosity; keep all pair weights fixed.
        shared_velocity = reference.clone()
        shared_velocity[wall] = reference.new_tensor(walls[:, 8:10])
        control = viscous_acceleration(replace(stage, velocities=shared_velocity), OperationDirection.BoundaryToFluid)
        columns['vz_m_s'] = velocity[:, 1]
        wall_fields['warp_density_for_viscosity'] = host(stage.densities[wall])
        wall_fields['dual_density_for_viscosity'] = walls[:, 5]
        dual_fluid_visc = f[:, 12:14].astype('f4').astype(float)
        dual_wall_visc = b[:, 12:14].astype('f4').astype(float)
        for k, axis in enumerate(('x', 'z')):
            wall_fields['dual_viscous_v' + axis] = walls[:, 8 + k]
            wall_fields['warp_viscous_v' + axis] = host(reference[wall, k])
            field = 'viscous_a' + axis
            for suffix, dual, warp in [('', dual_fluid_visc[:, k] + dual_wall_visc[:, k], total_visc[:, k]),
                                       ('_fluid', dual_fluid_visc[:, k], fluid_visc[:, k]),
                                       ('_wall', dual_wall_visc[:, k], wall_visc[:, k])]:
                name = field + suffix
                columns['dual_' + name] = dual
                columns['warp_' + name] = warp
                viscosity_comparisons.append(('dual_' + name, 'warp_' + name))
            columns[field + '_shared_wall_velocity'] = control[:, k]
            viscosity_comparisons.append(('dual_' + field + '_wall', field + '_shared_wall_velocity'))

    write_csv('walls.csv', wall_fields)
    write_csv('particles.csv', columns)
    comparisons = [('dual_continuity', 'warp_continuity'), ('dual_diffusion', 'warp_diffusion'),
                   ('dual_diffusion_fluid', 'warp_diffusion'),
                   ('dual_diffusion_fluid', 'warp_diffusion_dual_length'), ('dual_density_rate', 'warp_density_rate'),
                   *(('dual_pressure_az', key) for key in ('warp_pressure_az', 'dual_fluid_pressure_control',
                      'dual_wall_pressure_control', 'all_dual_pressure_control'))]
    comparisons.extend(('dual_pressure_az', key) for key in wall_controls)
    if 'preset_pressure_az_shared' in columns:
        comparisons.append(('dual_pressure_az', 'preset_pressure_az_shared'))
    comparisons.extend(viscosity_comparisons)
    if 'warp_ddt1_total_shared' in columns:
        comparisons.extend([('dual_diffusion_fluid', 'warp_ddt1_fluid_shared'),
                            ('dual_diffusion_wall', 'warp_ddt1_wall_shared'),
                            ('dual_diffusion', 'warp_ddt1_total_shared')])
    distance = np.minimum(f[:, 4], setup['gap'] - f[:, 4])
    with (output / 'paired-rms.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['region', 'count', 'reference', 'comparison', 'reference_rms', 'comparison_rms',
                         'rms_difference', 'max_abs_difference', 'id_at_max'])
        for region, mask in [('all', np.ones(len(f), dtype=bool)), ('wall', distance <= setup['support']),
                             ('interior', distance > setup['support'])]:
            for a, c in comparisons:
                ref = columns[a][mask].astype(float)
                value = columns[c][mask].astype(float)
                err = value - ref
                rms = [np.sqrt(np.mean(v*v)) for v in (ref, value, err)]
                worst = np.argmax(abs(err))
                writer.writerow([region, len(ref), a, c, *rms, abs(err[worst]), int(f[mask, 0][worst])])
    (output / 'inputs.json').write_text(json.dumps(dict(time_s=f[0, 2], fluid=len(f), common_walls=len(wall),
        extra_walls_outside_support=len(extra), fluid_position_max_error_m=float(abs(pos + center - f[:, 3:5]).max()),
        wall_position_max_error_m=float(abs(host(stage.positions[wall]) + center - walls[:, 1:3]).max()),
        dual_diffusion_length_m=dual_length, warp_diffusion_length_m=warp_length,
        fluid_velocity_and_density_bitwise_equal=True), indent=2)+'\n')
