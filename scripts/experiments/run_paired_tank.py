"""Evolve stationary-wall pressure/continuity pairs on the no-shift hydrostatic tank."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from run_pcbi_tank import experiment_solver


@contextmanager
def paired_operators(solver, mode, output, *, measure_loads=False):
    """Pair the stage pressure force with the density rate used by the integrator.

    For a stationary wall, a rate rho_i (v_i · b_i) has conjugate acceleration
    -p_i b_i/rho_i. Their contributions to m_i (v_i · a_i) and
    m_i p_i drho_i/rho_i² cancel for each particle. Reflecting normal velocity
    across a face doubles the relative normal speed, giving b_i = 2 G_i for
    the mirrored pair, where G_i is the integral of grad_i W over the solid.
    The gradient-fit experiments instead transpose the full discrete pressure
    operator, including its neighbouring fluid rows, at each stage.
    """
    if measure_loads and mode != "mirror":
        raise ValueError("Load measurement requires the mirrored pressure law")
    with ExitStack() as hooks:
        from warpSPH.enumTypes import PressureForceScheme
        from warpSPH.modules.momentum import inconsistent
        from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
        from warpSPHCore import GradientScheme, WarpOperation, warpOperation

        assemble = solver.assembleUpdate
        fluid_continuity = inconsistent.computeMomentum
        midpoint_rate = None
        midpoint_positions = None
        stage_calls = drift_calls = 0
        sampled_power = []

        def paired_update(state, pressure, forcing, gravity, viscosity, contact, continuity, diffusion):
            nonlocal midpoint_rate, midpoint_positions, stage_calls
            # Observe the isolated experimental RHS at its assembly point, as in audit_tank_pressure_work.
            stage = sys._getframe(1).f_locals
            config, scheme, adjacency = (stage[k] for k in ('config', 'schemeConfig', 'adjacency'))
            domain = config.domain
            rho, p = state.densities, state.pressures
            if mode in ('balanced-mirror', 'buffered-mirror', 'head-mirror'):
                # Linear barotrope in a constant gravitational potential. The tank
                # initializes its nominal free surface at y=0. Keep its original IC.
                c2 = scheme.fluid.fixedSoundSpeed ** 2
                rho0 = scheme.fluid.restDensity
                exponent = gravity[:, 1] * state.positions[:, 1] / c2
                ph = (rho0 * c2) * torch.expm1(exponent)
                buoyancy_density = rho - rho0 - ph / c2
                if mode == 'buffered-mirror':
                    # The split and its first derivative vanish in a whole support
                    # around the nominal free surface, preserving its ambient pressure.
                    h = state.supports
                    s = (-state.positions[:, 1] / h - 1.).clamp(0., 1.)
                    weight = s.square() * (3. - 2. * s)
                    weight_derivative = 6. * s * (1. - s) / h
                    buoyancy_density = rho - weight * (rho0 + ph / c2) + weight_derivative * ph / gravity[:, 1]
                    ph = weight * ph
                elif mode == 'head-mirror':
                    # Integrate the taper on the hydrostatic slope, so the
                    # background's derivative cannot overshoot the physical slope.
                    # For fixed support, d(head)/d(depth) = slope. The linear
                    # EOS then gives grad(p_ref) = slope * rho_ref * gravity.
                    h = state.supports
                    depth = -state.positions[:, 1]
                    u = (depth / h - 1.).clamp(0., 1.)
                    slope = u.square() * (3. - 2. * u)
                    head = h * u.pow(3) * (1. - .5 * u) + (depth - 2. * h).clamp_min(0.)
                    ph = (rho0 * c2) * torch.expm1(-gravity[:, 1] * head / c2)
                    buoyancy_density = rho - slope * (rho0 + ph / c2)
                p = p - ph
                gravity = gravity * (buoyancy_density / rho)[:, None]

            if mode in ('transpose', 'normal-fit', 'acoustic', 'all-fit', 'interior-fit', 'transpose-sum'):
                wall = stage['touches_wall']
                props = replace(stage['props'], gradientMode=GradientScheme.Naive)
                fitted_rows = wall
                if mode == 'all-fit':
                    fitted_rows = torch.ones_like(wall)
                elif mode == 'interior-fit':
                    fitted_rows = wall | (state.surfaceIndicators == 0)
                if mode in ('all-fit', 'interior-fit'):
                    pressure = torch.where(fitted_rows[:, None], -stage['gradient'] / rho[:, None], stage['original'])
                projection_normal = None
                if mode == 'normal-fit':
                    one = replace(state, pressures=torch.ones_like(p))
                    pi_wall = replace(scheme, pressureForceTerm=PressureForceScheme.i)
                    normal = pressureWallAcceleration(stage['boundary'], one, config, pi_wall, stage['pressureGradients'])
                    length = normal.norm(dim=1, keepdim=True)
                    projection_normal = normal / torch.where(length > 0, length, 1.)
                    original = stage['original']
                    pressure = original + projection_normal * ((pressure - original) * projection_normal).sum(1, keepdim=True)
                grad_sum = warpOperation(state, props, domain, torch.ones_like(p), adjacency=adjacency)
                trace = stage['wall_trace']
                moment = stage['moment'] + trace
                reconstruction = stage['renormalizationState_']
                if reconstruction is None:
                    # computeGradRhoL obtains L on demand when free-surface detection is disabled.
                    from warpSPH.modules.density.gradRhoL import computeCovariance
                    _, _, reconstruction = computeCovariance(state, config, scheme, adjacency)
                correction = reconstruction.renormalizationMatrices
                # Positive-pressure bulk rows use a sum, tensile interior and reconstructed rows a difference.
                sign = torch.where((p >= 0) | (state.surfaceIndicators == 1), 1., -1.)
                if mode == 'transpose-sum':
                    sum_scheme = replace(scheme, pressureForceTerm=PressureForceScheme.nonConservative)
                    summed = solver.computePressureForceSurfaceAware(state, config, sum_scheme, adjacency)
                    pressure = torch.where(wall[:, None], pressure, summed)
                    sign = torch.ones_like(p)
                div = replace(props, operation=WarpOperation.Divergence)

                def rate(vel):
                    # If the fitted pressure gradient is b (I + L^T T) (M+T)^+,
                    # apply the same matrix to the column velocity in virtual work.
                    fitted_vel = torch.where(fitted_rows[:, None], vel, 0.)
                    if projection_normal is not None:
                        fitted_vel = projection_normal * (vel * projection_normal).sum(1, keepdim=True)
                    original_vel = vel - fitted_vel
                    z = solver.applyPinv(fitted_vel.unsqueeze(1), moment).transpose(1, 2)
                    fitted_flux = (z + correction.transpose(1, 2).bmm(trace.bmm(z))).squeeze(2)
                    neighbor = warpOperation(state, div, domain, fitted_flux + original_vel,
                                             adjacency=adjacency, consistentDivergence=False)
                    local = ((sign[:, None] * original_vel - fitted_flux) * grad_sum).sum(1)
                    return rho * (local - neighbor)
            else:
                one = replace(state, pressures=torch.ones_like(p))
                pi_wall = replace(scheme, pressureForceTerm=PressureForceScheme.i)
                wall_gradient = -rho[:, None] * pressureWallAcceleration(
                    stage['boundary'], one, config, pi_wall, stage['pressureGradients'])
                if mode == 'wall':
                    coefficient = wall_gradient
                elif mode in ('mirror', 'mirror-acoustic', 'incoming-mirror', 'balanced-mirror', 'buffered-mirror', 'head-mirror'):
                    coefficient = 2 * wall_gradient
                else:
                    wall = stage['touches_wall']
                    props = replace(stage['props'], gradientMode=GradientScheme.Naive)
                    grad_sum = warpOperation(state, props, domain, one.pressures, adjacency=adjacency)
                    closure = torch.where(wall[:, None], -2 * grad_sum, 0.)
                    if mode == 'normal':
                        norm2 = wall_gradient.square().sum(1, keepdim=True)
                        scale = (closure * wall_gradient).sum(1, keepdim=True) / torch.where(norm2 > 0, norm2, 1.)
                        coefficient = scale * wall_gradient
                    else:
                        coefficient = closure
                sum_scheme = replace(scheme, pressureForceTerm=PressureForceScheme.nonConservative)
                symmetric = solver.computePressureForceSurfaceAware(replace(state, pressures=p), config, sum_scheme, adjacency)
                wall_acceleration = -(p / rho)[:, None] * coefficient
                pressure = symmetric + wall_acceleration
                if measure_loads:
                    # With the i-only pressure law, 2*p produces the same
                    # reflected wall force. Record its element reaction through
                    # the solver's pressure kernel and ordinary body reduction.
                    pressureWallAcceleration(stage['boundary'], replace(state, pressures=2*p),
                                             config, pi_wall, stage['pressureGradients'], stage['stageLoads'])

                def rate(vel):
                    moving = replace(state, velocities=vel)
                    return fluid_continuity(moving, config, scheme, adjacency) + rho * (vel * coefficient).sum(1)

            if mode in ('acoustic', 'mirror-acoustic', 'incoming-mirror'):
                from tank_acoustic_wall import acoustic_acceleration
                increment = acoustic_acceleration(stage['boundary'], state, config, scheme.fluid.fixedSoundSpeed,
                                                   incoming_only=mode == 'incoming-mirror')
                # The mirrored pair uses 2p* on the face.
                viscosity = viscosity + (1. if mode == 'acoustic' else 2.) * increment
            continuity = rate(state.velocities)
            if stage_calls % 128 == 1:
                kinetic = state.masses.double() * (state.velocities.double() * pressure).sum(1)
                internal = state.masses.double() * p / rho.double().square() * continuity
                sampled_power.append([float(stage['currentSystem'].t), float((kinetic + internal).sum()),
                                      float((kinetic.abs() + internal.abs()).sum())])
            stage_calls += 1
            midpoint_positions = state.positions
            midpoint_rate = rate
            update = assemble(state, pressure, forcing, gravity, viscosity, contact, continuity, diffusion)
            if measure_loads:
                loads = stage['stageLoads']
                update.wakeBodyLoads = loads.bodies
                update.wakeMeasured = loads.measured
                update.wakeLoadTime = stage['currentSystem'].t
                # Independently sum exactly the wall accelerations used by the
                # momentum update. Only this single-body experiment uses the check.
                m = state.masses[:, None]
                update.wakeFluidReaction = torch.stack((
                    -(m*wall_acceleration).sum(0, dtype=torch.float64),
                    -(m*stage['wallViscosity']).sum(0, dtype=torch.float64)))
            return update

        def drift(state, config, scheme, adjacency, boundaryAdjacency=None):
            nonlocal drift_calls
            if state.positions is not midpoint_positions:
                raise RuntimeError('Density drift must use the pairing evaluated at the same stage positions')
            drift_calls += 1
            return midpoint_rate(state.velocities)

        hooks.enter_context(patch.object(solver, 'assembleUpdate', paired_update))
        hooks.enter_context(patch.object(inconsistent, 'computeMomentum', drift))
        record = {}
        yield record
        record.update(stage_calls=stage_calls, drift_calls=drift_calls)
        (output / 'power.json').write_text(json.dumps(sampled_power))


def run_pair(output, mode, until, interval, jitter, seed, flat, noise, wave, kernel):
    with experiment_solver() as solver, ExitStack() as hooks:
        import check_periodic_hydrostatic_tank as tank
        tank_case = tank.tank_case

        def stop_at_sound(*args, **kwargs):
            case, spec = tank_case(*args, **kwargs)
            return case, spec.merged(velocityScale=44.2944691807, velocityAlarmFactor=.99, velocityAlarmStopRatio=1.)

        if noise or wave:
            from warpSPH.modules.noise.sampleDivergenceFree import sampleDivergenceFreeNoise
            initialize = tank.dambreakCase.initialConditions

            def perturbed(ctx, system):
                initialize(ctx, system)
                if wave:
                    state = system.state
                    x, y = state.positions.unbind(1)
                    k = 2. * math.pi / 4.
                    floor = state.bodyPoses[0, 1] - 1.
                    depth = -floor
                    omega = (9.81 * k * (k*depth).tanh()).sqrt()
                    scale = wave * omega / (k*depth).sinh()
                    state.velocities = scale * torch.stack(
                        (-(k*x).sin() * (k*(y-floor)).cosh(), (k*x).cos() * (k*(y-floor)).sinh()), dim=1)
                    return
                unit = sampleDivergenceFreeNoise(system.state, ctx.config.domain, ctx.config, ctx.schemeConfig,
                                                 ctx.spec.nx * 2, baseFrequency=2, seed=45906734)
                system.state.velocities = noise * unit

            hooks.enter_context(patch.object(tank, 'dambreakCase', replace(tank.dambreakCase, initialConditions=perturbed)))
        hooks.enter_context(patch.object(tank, 'tank_case', stop_at_sound))
        with paired_operators(solver, mode, output) as record:
            tank.run_tank(output, until, element_diagnostic=True, local_only=True, render=False,
                          device='cuda', precision='float32', kernel=kernel, floor_square_side=0. if flat else .25,
                          position_jitter=jitter, jitter_seed=seed, export_interval=interval)
        receipt = output / 'summary.json'
        summary = json.loads(receipt.read_text())
        summary.update(pair=mode, pressure_model=mode, initial_noise_peak_m_s=noise, wave_amplitude_m=wave, **record)
        receipt.write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('pair', choices=['wall', 'mirror', 'transpose', 'closure', 'normal', 'normal-fit', 'balanced-mirror', 'buffered-mirror', 'head-mirror', 'acoustic', 'all-fit', 'interior-fit', 'transpose-sum', 'mirror-acoustic', 'incoming-mirror'])
    parser.add_argument('--until', type=float, default=2.)
    parser.add_argument('--interval', type=float, default=.025)
    parser.add_argument('--jitter', type=float, default=.0025)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--flat', action='store_true')
    parser.add_argument('--noise', type=float, default=0., help='Initial peak divergence-free velocity (m/s)')
    parser.add_argument('--wave', type=float, default=0., help='Flat-floor standing-wave amplitude (m)')
    parser.add_argument('--kernel', choices=['Wendland4', 'Wendland2'], default='Wendland4')
    args = parser.parse_args()
    if args.wave and (not args.flat or args.noise):
        parser.error('The standing-wave reference needs a flat floor and its own initial velocity.')
    run_pair(args.output.resolve(), args.pair, args.until, args.interval, args.jitter, args.seed, args.flat, args.noise, args.wave, args.kernel)
