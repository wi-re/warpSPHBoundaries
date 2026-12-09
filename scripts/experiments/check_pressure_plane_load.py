"""Compare reconstructed surface traction with independent loads on three existing SPH cases."""
import argparse
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import torch
import warp as wp
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.wallBounded.cylinderWake import cylinderWakeCase
from warpSPH.cases.wallBounded.drivenSquare import oscillationAcceleration
from warpSPH.io.hdf5 import loadState
from warpSPH.rigidBody.transformation import getTransformationMatrix
from warpSPH.rigidBody.loads import BodyLoadChannel
from warpSPH.runner import CaseSpec, run
from warpSPH.systems.weaklyCompressible import WeaklyCompressibleState
from warpSPHCore import DomainDescription, KernelFunctions
from warpSPHCore.math import periodic_difference

from pressure_plane_load import cross, disc, straight_faces
from check_mirrored_hydrostatic_tank import tank_case, tank_system
from check_square_box_pressure import build

CHANNEL = BodyLoadChannel.pressure
ROOT = Path(__file__).resolve().parents[2] / 'results'


def cylinder_checkpoints(device, source=None):
    wp.init()
    case = source if source is not None else ROOT / 'cylinder-morris/parked-re100'
    spec = json.loads((case / 'launch.json').read_text())
    results = []
    for path in sorted(case.glob('*/trajectory/state_*.h5')):
        with h5py.File(path) as f:
            stage = f['stages/stage_1']
            state = loadState(stage['aux/1_state'], device, WeaklyCompressibleState)
            domain = state.positions.new_tensor([f.attrs['L'], f.attrs['Ly']]) / 2
            cfg = SimpleNamespace(domain=DomainDescription(-domain, domain, torch.ones_like(domain, dtype=torch.bool), 2),
                                  kernel=KernelFunctions[spec['simulation']['kernel']])
            centre = state.positions.new_tensor(spec['params']['obstacleOffset'])
            radius = float(f.attrs['obstacleSize'])
            count = math.ceil(2*math.pi*radius / float(f.attrs['dx']))
            scale = .5 * float(f.attrs['rho0'] * f.attrs['U_target']**2) * 2*radius
            record = dict(t=float(stage['wakeLoadTime'][()]), pair=(stage['wakeBodyLoads'][0, CHANNEL, :2]/scale).tolist())
            if not stage['wakeMeasured'][0, CHANNEL]:
                raise ValueError('Missing stage pressure reaction')
            for factor in (1, 2):
                force, failed = disc(centre, radius, count*factor, state, cfg, state.pressures)
                record[f'trace{factor}'] = (force/scale).tolist()
                record[f'invalid{factor}'] = int(failed)
            slope = state.positions.new_tensor([.7, -.3])
            local = periodic_difference(state.positions, centre, cfg.domain.periodic, 2*domain)
            affine_pressure = 2 + local @ slope
            force, failed = disc(centre, radius, count, state, cfg, affine_pressure)
            record['affine_force_error'] = float((force + math.pi*radius**2*slope).norm())
            record['affine_invalid'] = int(failed)
            results.append(record)
    if not results:
        raise ValueError('No cylinder stage checkpoints')
    return sorted(results, key=lambda r: r['t'])


def rejected_fit(status, state, config, time, stage, *, tank_waterline=False):
    from warpSPH.modules.liu import determinantThresholdFor, interpolateLiuLiu
    from warpSPHCore import OperationDirection, ParticleType

    count, first = status
    # Independently revisit the first rejected point using a freshly built grid.
    _, _, neighbours, matrix, rhs, valid = interpolateLiuLiu(
        first[:2].reshape(1, 2), state, state.pressures, config,
        direction=OperationDirection.FluidToFluid, syncFree=True)
    h = state.supports.max()
    scale = torch.stack((torch.ones_like(h), h, h))
    # Slopes are in support-radius units. Gradient equations are multiplied by h.
    dimensionless = matrix[0].double() * scale[:, None] / scale[None, :]
    record = dict(t=float(time), stage=int(stage) if stage is not None else None,
                  rejected_contacts=int(count), first=first.tolist(),
                  fresh_grid=dict(neighbours=int(neighbours[0]), det=float(torch.linalg.det(matrix)[0]),
                                  valid=bool(valid[0])),
                  scaled_condition_number=float(torch.linalg.cond(dimensionless)))
    if torch.linalg.matrix_rank(dimensionless) == 3:
        record['unrestricted_pressure'] = float(torch.linalg.solve(dimensionless, rhs[0].double()*scale)[0])
    if tank_waterline:
        # Save the actual fluid stencil after the stop, including adjacent particles for context.
        domain = config.domain
        delta = periodic_difference(state.positions, first[:2], domain.periodic, domain.max - domain.min)
        radius = delta.norm(dim=1)
        near = (state.kinds == ParticleType.Fluid.value) & (radius < 1.6 * h)
        record['stencil'] = dict(offsets=delta[near].tolist(), speed=state.velocities[near].norm(dim=1).tolist(),
                                 in_support=(radius[near] < state.supports[near]).tolist(),
                                 dx=float(config.dx), radius=float(h))
        if 'unrestricted_pressure' in record:
            # At fixed positions the fitted intercept is linear in the sampled pressures.
            # Probe its weights to distinguish sensitivity of pressure from sensitivity of the full plane.
            samples = (near & (radius < state.supports)).nonzero().flatten()
            unit = torch.zeros_like(state.pressures)
            weights = []
            for sample in samples:
                unit[sample] = 1.
                _, _, _, _, column, _ = interpolateLiuLiu(
                    first[:2].reshape(1, 2), state, unit, config,
                    direction=OperationDirection.FluidToFluid, syncFree=True)
                weights.append(torch.linalg.solve(dimensionless, column[0].double() * scale)[0])
                unit[sample] = 0.
            weights = torch.stack(weights)
            record['pressure_sensitivity'] = dict(weights=weights.tolist(), pressures=state.pressures[samples].tolist(),
                                                  max_error_gain=float(weights.abs().sum()))
        # Slide the query along the same vertical wall, keeping the stopped fluid state fixed.
        offsets = first.new_tensor([-2., -1., -.5, 0., .5, 1.])
        points = first[:2] + torch.stack((torch.zeros_like(offsets), offsets * config.dx), dim=1)
        _, _, counts, matrices, _, accepted = interpolateLiuLiu(
            points, state, state.pressures, config, direction=OperationDirection.FluidToFluid, syncFree=True)
        record['wall_profile'] = dict(dy_dx=offsets.tolist(), neighbours=counts.tolist(),
                                      determinant=torch.linalg.det(matrices).tolist(), accepted=accepted.tolist(),
                                      threshold=determinantThresholdFor(config.kernel))
    return record


def audit_wall_local_pressure(ctx, result, *, side_walls):
    """Compare local pressure forces on the first tank RHS without changing its update."""
    from warpSPH.modules.density.gradRhoL import computeGradRhoL
    from warpSPH.modules.pressure import computePressureForceSurfaceAware
    from warpSPH.modules.pressure.elementWall import pressureWallAcceleration

    update, adjacency, state, boundary, _, mirrored = result[:6]
    config, scheme = ctx.config, ctx.schemeConfig
    contact_scheme = replace(scheme, elementMirrorPressure=False)
    interior = ctx.scratch['interiorDomain']
    x, y = state.positions.unbind(dim=1)
    floor_gap = y - interior.min[1]
    lake_level = (ctx.param('fillRatio') - .5) * ctx.spec.L
    h, dx = state.supports, config.dx
    floor = floor_gap < h
    surface = lake_level - y < h
    regions = {'flat_floor_first_row': floor_gap < dx}
    near_wall = floor
    if side_walls:
        side_gap = torch.minimum(x - interior.min[0], interior.max[0] - x)
        side = side_gap < h
        near_wall = floor | side
        regions = {'flat_floor_first_row': (floor_gap < dx) & ~side,
                   'straight_side_first_row': (side_gap < dx) & ~floor & ~surface,
                   'bottom_corners': floor & side,
                   'waterline': surface & side}
    regions['free_surface_away_from_walls'] = surface & ~near_wall
    regions['interior_away_from_walls_and_surface'] = ~surface & ~near_wall

    fluid = computePressureForceSurfaceAware(state, config, scheme, adjacency)
    other = update.dvdt - (fluid + mirrored)
    hydro_slope = state.positions.new_zeros(state.positions.shape)
    hydro_slope[:, 1] = -scheme.fluid.restDensity * ctx.param('gravityMagnitude')
    reference = other - hydro_slope / state.densities[:, None]
    record = dict(dx=dx, rho0=scheme.fluid.restDensity)
    for name in ('constant', 'hydrostatic'):
        sampled = state
        particle_force, wall_force, remainder = fluid, mirrored, other
        known_slope = hydro_slope
        if name == 'constant':
            sampled = replace(state, pressures=torch.full_like(state.pressures, float(state.pressures.max())))
            particle_force = computePressureForceSurfaceAware(sampled, config, scheme, adjacency)
            wall_force = pressureWallAcceleration(boundary, sampled, config, scheme, None)
            remainder = torch.zeros_like(other)
            known_slope = torch.zeros_like(hydro_slope)
        slope = computeGradRhoL(sampled, config, scheme, adjacency, None, field=sampled.pressures)
        contact = pressureWallAcceleration(boundary, sampled, config, contact_scheme, slope)
        exact_contact = pressureWallAcceleration(boundary, sampled, config, contact_scheme, known_slope)
        baseline = particle_force + wall_force
        local_force = torch.where(near_wall[:, None], -slope / state.densities[:, None], baseline)
        variants = {'mirror': baseline, 'wall_only_taylor': particle_force + contact,
                    'wall_only_prescribed_slope': particle_force + exact_contact,
                    'wall_local_gradient_force': local_force}
        record[name] = {}
        for label, mask in regions.items():
            region = dict(particles=int(mask.sum()))
            if region['particles'] == 0:
                continue
            for variant, force in variants.items():
                net = (force + remainder)[mask]
                region[variant] = dict(mean=net.mean(0).tolist(),
                                       rms=float(net.square().sum(1).mean().sqrt()),
                                       peak=float(net.norm(dim=1).max()))
            record[name][label] = region
        record[name]['wall_only_outside_max_delta'] = float(
            (variants['wall_only_taylor'] - baseline)[~near_wall].abs().max())
        record[name]['local_gradient_outside_max_delta'] = float(
            (local_force - baseline)[~near_wall].abs().max())
    record['expected_hydrostatic_peak_from_initial_profile'] = float(reference.norm(dim=1).max())
    return record


def evolve(name, out, mode, duration, device, video, source=None, *, wake_startup=False,
           first_pressure_audit=False):
    if mode not in ('mirror', 'contact', 'mls_contact'):
        raise ValueError(f'Unsupported pressure model: {mode}')
    if first_pressure_audit and (name not in ('tank', 'floor') or mode != 'mirror'):
        raise ValueError('The frozen pressure audit requires the mirrored tank or floor case')
    square = name in ('square', 'spin')
    wake = name == 'wake'
    sources = {'floor': 'hydrostatic-pressure-pair/mirror',
               'square': 'square-box-pressure/5s/analytic-1.05',
               'spin': 'square-box-pressure/5s/analytic-1.05',
               'tank': 'hydrostatic-pressure-pair/mirror',
               'wake': 'cylinder-morris/parked-re100'}
    if source is None:
        source = ROOT / sources[name]
    spec = CaseSpec.load(next(source.glob('*/caseSpec.json'))).merged(
        device=device, plot=video, video=video, show=False, progress=False, tLimit=duration,
        nSteps=None, exportRoot=str(out))
    spec = spec.merged(schemeOverrides={**spec.schemeOverrides, 'elementMirrorPressure': mode != 'contact',
                                       'pressureForceTerm': 'nonConservative'})
    if first_pressure_audit:
        spec = spec.merged(nSteps=1, tLimit=None, plot=False, video=False, store=False,
                           params={'shifting': False},
                           schemeOverrides={**spec.schemeOverrides, 'mdbcNoPenShiftMode': 'off'})
    if wake and not wake_startup:
        checkpoint = next(source.glob('*/trajectory/state_120000.h5'))
        with h5py.File(checkpoint) as f:
            start = float(f.attrs['time'])
        spec = spec.merged(resumeFrom=str(checkpoint.resolve()), tLimit=start+duration, store=False)
    elif wake:
        spec = spec.merged(resumeFrom=None, store=False)
    if name == 'floor':
        spec = spec.merged(params={'semiPeriodic': True})
    if name == 'square':
        spec.params.update(oscillationPeriod=.25, oscillationAmplitude=.015625)
    case, _ = tank_case(out, shifting=True)
    if wake:
        case = cylinderWakeCase
        build_system = case.buildSystem
    else:
        build_system = partial(build, analytic=True) if square else partial(tank_system, split_rectangles=name != 'floor')
    rows = []
    latest = None
    accepted = -1
    weight = 0.

    last_stage = None
    affine_contact_check = {}

    def initialize(ctx, system):
        nonlocal weight
        case.initialConditions(ctx, system)
        st = system.state
        if square:
            st.densities.mul_(1.05)
            st.masses.mul_(1.05)
            if name == 'spin':
                st.bodyVelocities[-1, 2] = math.pi / 2
            else:
                # Start the centred square at rest at one end of its oscillation.
                body = replace(st.rigidBodies[-1], prescribedAcceleration=oscillationAcceleration(ctx))
                system.state = replace(st, rigidBodies=(*st.rigidBodies[:-1], body))
        if name in ('tank', 'floor'):
            weight = float(st.masses.sum()) * ctx.param('gravityMagnitude')
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            nonlocal latest, last_stage
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            if first_pressure_audit and latest is None and not rows:
                audit = audit_wall_local_pressure(ctx, result, side_walls=name == 'tank')
                (out/'first-pressure.json').write_text(json.dumps(finite(audit), indent=2, allow_nan=False))
            if mode == 'mls_contact':
                last_stage = (result[5].fit_status, result[2], config, torch.as_tensor(system.t).clone(), stageIndex)
                if not affine_contact_check:
                    from mls_contact import check_affine_contact
                    affine_contact_check.update(check_affine_contact(result, config, schemeConfig, name))
            if accepted % 20 == 0:
                state, loads = result[2], result[-1]
                balance = (loads.bodies[:, CHANNEL, :2].sum(dim=0, dtype=torch.float64)
                           + (state.masses[:, None]*result[5]).sum(dim=0, dtype=torch.float64)).tolist()
                latest = (torch.as_tensor(system.t).clone(), state, loads, balance)
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

    def diagnostics(ctx, system):
        nonlocal accepted, latest
        accepted += 1
        if latest is None:
            return {}
        time, st, loads, balance = latest
        latest = None
        if wake:
            centre = st.positions.new_tensor(ctx.param('obstacleOffset'))
            radius = ctx.param('obstacleSize')
            count = math.ceil(2*math.pi*radius/ctx.config.dx)
            scale = ctx.schemeConfig.fluid.restDensity * radius * ctx.param('U_target')**2
            force, failed = disc(centre, radius, count, st, ctx.config, st.pressures)
            domain = ctx.config.domain
            relative = periodic_difference(st.positions, centre, domain.periodic, domain.max-domain.min)
            r = relative.norm(dim=1)
            # Two lateral strips away from the cylinder, centreline wake, and streamwise return.
            diameters = relative.abs() / (2 * radius)
            bulk = (diameters[:, 0] <= 8) & (diameters[:, 1] >= 4) & (diameters[:, 1] <= 8)
            velocities = st.velocities[bulk]
            speed = velocities.norm(dim=1)
            bulk_speed = None
            if len(speed):
                bulk_speed = dict(count=len(speed), quantiles=torch.quantile(
                    speed, speed.new_tensor([.05, .5, .95])).tolist(), max=float(speed.max()),
                    transverse_rms=float(velocities[:, 1].square().mean().sqrt()))
            rows.append(dict(t=float(time), trace=(force/scale).tolist(), invalid=int(failed),
                             bulk_speed=bulk_speed,
                             pair=(loads.bodies[0,CHANNEL,:2]/scale).tolist()
                                  if loads.measured[0,CHANNEL] else None, balance=balance,
                             viscous=(loads.bodies[0,BodyLoadChannel.viscous,:2]/scale).tolist()
                                     if loads.measured[0,BodyLoadChannel.viscous] else None,
                             gap_dx=float((r.min()-radius)/ctx.config.dx), inside=int((r<radius).sum())))
            return {}
        if square:
            lo, hi = ctx.scratch['squareBounds']
            corners = torch.stack((lo, torch.stack((hi[0], lo[1])), hi, torch.stack((lo[0], hi[1]))))
            transform = getTransformationMatrix(st.bodyPoses[-1])
            rotation, translation = transform[:2, :2], transform[:2, 2]
            starts = corners @ rotation.T + translation
            ends = starts.roll(-1, 0)
            centre = starts.mean(0)
            index = -1
        else:
            lo, hi = ctx.scratch['interiorDomain'].min, ctx.scratch['interiorDomain'].max
            xlo = ctx.config.domain.min[0] if name == 'floor' else lo[0]
            xhi = ctx.config.domain.max[0] if name == 'floor' else hi[0]
            starts = torch.stack((xhi, lo[1]))[None, :]
            ends = torch.stack((xlo, lo[1]))[None, :]
            centre = (starts + ends).mean(0)/2
            index = 0
        count = round(float((ends[0]-starts[0]).norm())/ctx.config.dx)
        present = bool(loads.measured[index, CHANNEL])
        row = dict(t=float(time), pair=loads.bodies[index, CHANNEL].tolist() if present else None,
                   speed_rms=float(st.velocities.square().sum(1).mean().sqrt()), balance=balance)
        for factor in (1, 2):
            faces, failed = straight_faces(starts, ends, centre, count*factor, st, ctx.config, st.pressures)
            row[f'trace{factor}'] = faces.sum(0).tolist()
            row[f'invalid{factor}'] = failed.tolist()
            if factor == 1:
                row['faces'] = faces.tolist()
        if not rows:
            g = st.positions.new_tensor([0. if name == 'floor' else .7, -.3])
            p = 2 + (st.positions-centre) @ g
            faces, failed = straight_faces(starts, ends, centre, count, st, ctx.config, p)
            # Endpoint form of the exact affine line integrals in maple/pressure_plane_load.mpl.
            a, b = starts - centre, ends - centre
            pa, pb = 2 + a @ g, 2 + b @ g
            edge = ends - starts
            area = torch.stack((edge[:, 1], -edge[:, 0]), dim=1)
            lever_integral = ((2*pa + pb)[:, None]*a + (pa + 2*pb)[:, None]*b)/6
            expected_force = -.5*(pa + pb)[:, None]*area
            expected_torque = -cross(lever_integral, area)
            expected = torch.cat((expected_force, expected_torque[:, None]), dim=1)
            row['affine_check'] = dict(loads=faces.tolist(), reference=expected.tolist(), invalid=failed.tolist(),
                                       starts=starts.tolist(), ends=ends.tolist(), centre=centre.tolist(),
                                       gradient=g.tolist(), centre_pressure=2.)
        if square:
            vel = st.bodyVelocities[-1]
            local = (st.positions - translation) @ rotation
            row.update(centre=centre.tolist(), angle=float(st.bodyPoses[-1, 2]), velocity=vel.tolist(),
                       pressure_power=sum(a*b for a,b in zip(row['trace1'],vel.tolist())),
                       inside=int(((local > lo) & (local < hi)).all(1).sum()))
        else:
            row.update(weight=weight)
            if name == 'tank':
                # Observe the two sides up to the zero-pressure height of the initial column.
                # This integration limit is used only by the hydrostatic diagnostic.
                level = lo.new_tensor((ctx.param('fillRatio') - .5) * ctx.spec.L)
                left_top, right_top = torch.stack((lo[0], level)), torch.stack((hi[0], level))
                right_bed = torch.stack((hi[0], lo[1]))
                start, end = torch.stack((lo, right_top)), torch.stack((left_top, right_bed))
                panels = math.ceil(float(level - lo[1]) / ctx.config.dx)
                sides, failed = straight_faces(start, end, centre, panels, st, ctx.config, st.pressures)
                row.update(side_force_x=sides[:, 0].tolist(), side_invalid=failed.tolist(),
                           wetted_height=float(level - lo[1]))
        rows.append(row)
        return {}

    driver = replace(case, buildSystem=build_system,
                     initialConditions=initialize, diagnostics=diagnostics)
    if video:
        if wake:
            spec = spec.merged(plotInterval=60)
        speed_plot = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm',
                                         vMin=0., vMax=1.5 if wake else .5)],
                                  figsize=(14, 8) if wake else (8, 8))
        driver = replace(driver, setupPlot=speed_plot[0], updatePlot=speed_plot[1])
    try:
        if wake:
            # Match the archived Re=100 run's disc shift during the restart.
            from unittest.mock import patch
            from warpSPH.systems import weaklyCompressible
            from integrated_shift import complete_particle_shift
            with complete_particle_shift(weaklyCompressible, include_tensile_wall=True), patch(
                'warpSPH.modules.shifting.elementWall.elementWallShift', lambda boundary,state,domain,shift: shift
            ):
                result = run(driver, spec)
        else:
            result = run(driver, spec)
    except (ValueError, RuntimeError):
        if last_stage is None or not int(last_stage[0][0]):
            raise
        failure = rejected_fit(*last_stage, tank_waterline=name == 'tank')
        return dict(rows=rows, mode=mode, steps=max(0, accepted), final_time=failure['t'],
                    stop='Wall contact pressure fit rejected', failure=failure, affine_contact_check=affine_contact_check, diverged=None, video=None)
    return dict(rows=rows, mode=mode, steps=result.nSteps, final_time=result.trajectory[-1]['t'],
                stop=result.stopReason, diverged=result.diverged, video=result.videoPath, affine_contact_check=affine_contact_check)


# Unavailable fits are explicit JSON nulls, with the per-face failure count alongside.
def finite(value):
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('tank','floor','square','spin','cylinder','wake'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('mirror', 'contact'), default='mirror')
    parser.add_argument('--duration', type=float, default=.5)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--source', type=Path, help='Directory containing the original case export and checkpoints')
    parser.add_argument('--wake-startup', action='store_true', help='Start the cylinder case at its configured initial conditions')
    parser.add_argument('--first-pressure-audit', action='store_true',
                        help='Compare wall-local pressure variants on the initial tank or floor state')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if args.wake_startup and args.case != 'wake':
        parser.error('--wake-startup applies to the evolving cylinder wake')
    args.output.mkdir(exist_ok=True, parents=True)
    data = (cylinder_checkpoints(args.device, args.source) if args.case == 'cylinder' else
            evolve(args.case, args.output, args.mode, args.duration, args.device, args.video, args.source,
                   wake_startup=args.wake_startup, first_pressure_audit=args.first_pressure_audit))
    (args.output/'loads.json').write_text(json.dumps(finite(data), indent=2, allow_nan=False))
