"""Measure pressure/continuity work in the no-shift C4 tank with a floor-mounted square.

Run in the Warp FP32 environment. All extra force evaluations are read-only
probes of a live stage. The integrator consumes the original update.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from run_pcbi_tank import experiment_solver


def compression_by_layer(solver, stage, particle_sum, wall_scheme):
    """Test the two weighted transposes on v_y = -(y - floor), with rate 1/s."""
    from warpSPH.modules.pressure.elementWall import pressureWallAcceleration

    state, config, scheme = (stage[k] for k in ('currentState', 'config', 'schemeConfig'))
    x, y = state.positions.unbind(1)
    gap = y - (state.bodyPoses[0, 1] - 1)
    velocity = torch.stack((torch.zeros_like(x), -gap), dim=1)
    moving = replace(state, velocities=velocity)
    adjacency, boundary = stage['adjacency'], stage['boundary']
    rate = (solver.computeMomentum(moving, config, scheme, adjacency)
            + solver.continuityWallRate(boundary, moving, config.domain, config.kernel))
    volume = state.masses.double() / state.densities.double()
    momentum = state.masses.double()[:, None] * velocity.double()
    result = []
    for row in range(9):
        mask = (x.abs() > 24 * config.dx) & (gap >= row * config.dx) & (gap < (row + 1) * config.dx)
        # Unit virtual pressure on one row reads its volume-weighted mean
        # (drho/dt)/rho via the kinetic pressure work over *all* particles.
        p = mask.to(state.pressures.dtype)
        fluid_sum = particle_sum(p)
        cloud = solver.warpOperation(state, stage['props'], config.domain, p, adjacency=adjacency)
        slope = solver.computeGradRhoL(state, config, scheme, adjacency, stage['renormalizationState_'], field=p)
        trace = stage['wall_trace']
        gradient = solver.applyPinv(cloud.unsqueeze(1) + slope.unsqueeze(1).bmm(trace),
                                    stage['moment'] + trace).squeeze(1)
        hybrid = torch.where(stage['touches_wall'][:, None], -gradient / state.densities[:, None], fluid_sum)
        paired = fluid_sum + pressureWallAcceleration(boundary, replace(state, pressures=p), config,
                                                       wall_scheme, slope)
        weight = volume[mask].sum()
        direct = (volume[mask] * rate[mask] / state.densities[mask]).sum() / weight
        result.append(torch.stack((direct, -(momentum * paired).sum() / weight,
                                   -(momentum * hybrid).sum() / weight)))
    return torch.stack(result).cpu()


def audit_tank(output, until, particle_ids):
    with experiment_solver() as solver:
        from check_periodic_hydrostatic_tank import run_tank
        from warpSPH.enumTypes import PressureForceScheme
        from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
        from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp

        assemble = solver.assembleUpdate
        samples = []
        step_start = None
        bins = None
        column_names = None
        stage_count = 0
        wall_pressure_scheme = None

        def measure(*args, **kwargs):
            nonlocal stage_count, step_start, column_names, bins, wall_pressure_scheme
            stage = sys._getframe(1).f_locals
            state = stage['currentState']
            config = stage['config']
            props = solver.OperationProperties(kernel=config.kernel, supportMode=solver.SupportScheme.SuperSymmetric)

            def particle_force(field, scheme):
                return computePressureSurfaceAwareWarp(
                    state, props, config.domain, pressureTerm=scheme, queryPressures=field,
                    querySurfaceMask=state.surfaceIndicators, adjacency=stage['adjacency'])

            if stage_count == 0:
                wall_pressure_scheme = replace(stage['schemeConfig'], pressureForceTerm=PressureForceScheme.i)
            # p_i alone gives the stationary-wall force conjugate to wallRate.
            # This probe has no reaction buffer and never enters the state update.
            if stage_count == 0 or stage_count % 2 == 1:
                adjoint_wall = pressureWallAcceleration(
                    stage['boundary'], state, config, wall_pressure_scheme, stage['pressureGradients'])
            if stage_count == 0:
                bins = torch.arange(-128, 129, device=state.positions.device, dtype=state.positions.dtype) * config.dx
                unit = particle_force(torch.ones_like(state.pressures), PressureForceScheme.nonConservative)
                difference = particle_force(state.pressures, PressureForceScheme.conservative)
                compression = compression_by_layer(
                    solver, stage, lambda p: particle_force(p, PressureForceScheme.nonConservative),
                    wall_pressure_scheme)
                initial = dict(position=state.positions, pressure=state.pressures, wall=stage['touches_wall'],
                               gravity=stage['dvdt_gravity'], original=stage['original'], unit_sum=unit,
                               difference=difference, actual=stage['dvdt_pressure'], adjoint_wall=adjoint_wall,
                               compression_direct_paired_hybrid=compression)
                torch.save({k: v.detach().cpu() for k, v in initial.items()}, output / 'initial.pt')

            t = float(stage['currentSystem'].t)
            if stage_count % 2 == 0:
                step_start = t
            else:
                # Symplectic Euler accepts the velocity derivative evaluated at its midpoint.
                half_dt = float(stage['dt'])
                if abs((t - step_start) - half_dt) > 2e-7:
                    raise ValueError('Expected the midpoint stage of the tank integrator')
                wall = stage['touches_wall']
                p = state.pressures.double()
                m = state.masses.double()
                v = state.velocities.double()
                pressure_weight = m * p / state.densities.double().square()
                sym = particle_force(state.pressures, PressureForceScheme.nonConservative).double()

                def power(acceleration):
                    return m * (v * acceleration).sum(dim=1)

                # m de/dt = m (p/rho²) drho/dt. The symmetric particle sum
                # cancels the fluid continuity contribution on the whole domain.
                wall_rate = stage['wallRate']
                wall_work = power(stage['dvdt_pressure'].double() - sym) * wall + pressure_weight * wall_rate
                switch_work = power(stage['original'].double() - sym) * ~wall
                pair_work = power(sym) + pressure_weight * (stage['drhodt'].double() - wall_rate)
                x, y = state.positions.unbind(1)
                floor = state.bodyPoses[0, 1] - 1
                inside = (y < floor) | ((x.abs() < .125) & (y < floor + .25))
                fluid_gradient = solver.applyPinv(stage['fluid_rhs'].unsqueeze(1), stage['moment']).squeeze(1)
                delta = (stage['gradient'][wall] - fluid_gradient[wall]).double()
                work = dict(pair=pair_work.sum(), wall=wall_work.sum(), bulk_switch=switch_work.sum(),
                            adjoint_wall=(power(adjoint_wall) + pressure_weight * wall_rate).sum(),
                            viscosity=power(stage['dvdt_diss']).sum(),
                            diffusion=(pressure_weight * stage['drhodt_diss']).sum(),
                            outside_wall=wall_work[~inside].sum(),
                            wall_gradient_diff_sq=delta.square().sum(),
                            wall_gradient_sq=stage['gradient'][wall].double().square().sum())
                track = dict(position=state.positions, velocity=state.velocities, pressure=state.pressures,
                             wall=wall, pressure_acceleration=stage['dvdt_pressure'],
                             viscosity=stage['dvdt_diss'], wall_continuity=wall_rate,
                             fluid_continuity=stage['drhodt'] - wall_rate, diffusion=stage['drhodt_diss'])
                # Bin by instantaneous x so a local source can be identified after the run.
                index = torch.bucketize(x.contiguous(), bins, right=True)
                wall_by_x = torch.zeros(len(bins) + 1, device=x.device, dtype=wall_work.dtype)
                wall_by_x.index_add_(0, index, wall_work)
                samples.append((t, 2 * half_dt, torch.stack(list(work.values())).cpu(), wall_by_x.cpu(),
                                {k: a[particle_ids].detach().cpu() for k, a in track.items()}))
                column_names = list(work)
            stage_count += 1
            return assemble(*args, **kwargs)

        with patch.object(solver, 'assembleUpdate', measure):
            run_tank(output, until, element_diagnostic=True, local_only=True, render=False, device='cuda',
                     precision='float32', floor_square_side=.25, position_jitter=.0025, jitter_seed=42,
                     kernel='Wendland4')
        times, durations, work, wall_by_x, tracked = zip(*samples)
        torch.save(dict(t=times, dt=durations, columns=column_names, work=torch.stack(work),
                        wall_by_x=torch.stack(wall_by_x), x_edges=bins.cpu(),
                        ids=particle_ids, particles={k: torch.stack([r[k] for r in tracked]) for k in tracked[0]}),
                   output / 'midpoints.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=1.045)
    parser.add_argument('--track', nargs='*', type=int, default=[],
                        help='Fluid row indices to follow in their original sampling order')
    args = parser.parse_args()
    audit_tank(args.output.resolve(), args.until, args.track)
