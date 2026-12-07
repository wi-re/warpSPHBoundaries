"""Test rho_b = rho_0 in the FP64 periodic triangle case."""

import argparse
from contextlib import ExitStack
from copy import copy
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp

from run_pcbi_tank import experiment_solver


def power_sample(result, config, scheme_config, solver):
    """Compare instantaneous powers on one analytic-wall stage with identical continuity."""
    from warpSPH.enumTypes import PressureForceScheme

    update, adjacency, state, boundary, wall_rate, wall_force, _, _ = result
    summed = copy(scheme_config)
    summed.pressureForceTerm = PressureForceScheme.nonConservative  # p_i + p_j on every row
    fluid_sum = solver.computePressureForceSurfaceAware(state, config, summed, adjacency)
    wall_sum = solver.pressureWallAcceleration(boundary, state, config, summed,
                                              torch.zeros_like(state.velocities))

    def kinetic_power(acceleration):
        return state.masses * (state.velocities * acceleration).sum(dim=1)

    factor = state.masses * state.pressures / state.densities.square()
    kinetic = kinetic_power(update.dvdt)
    internal = factor * update.drhodt
    actual = kinetic + internal
    wall = kinetic_power(wall_force) + factor * wall_rate
    always_sum = kinetic_power(fluid_sum + wall_sum) + internal
    return torch.stack((actual.sum(), wall.sum(), always_sum.sum(),
                        kinetic.abs().sum() + internal.abs().sum())).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wall', choices=('analytic', 'sampled'), required=True)
    parser.add_argument('--velocity-x', type=float, choices=(-1., 1.), default=1.)
    parser.add_argument('--pressure-form', choices=('Antuono', 'conservative', 'nonConservative'), default='Antuono',
                        help='conservative uses p_j - p_i, nonConservative uses p_i + p_j.')
    parser.add_argument('--until', type=float, default=6.)
    parser.add_argument('--frame-stride', type=int, default=10, help='Accepted steps between saved movie frames.')
    parser.add_argument('--stabilized', action='store_true',
                        help='Enable the case shifting, artificial viscosity, density diffusion and contact impulse.')
    parser.add_argument('--no-shifting', action='store_true',
                        help='Disable particle shifting alone in the stabilized case.')
    parser.add_argument('--unprojected', action='store_true',
                        help='Apply the proposed particle shift directly for the analytic-wall comparison.')
    parser.add_argument('--integrated', action='store_true',
                        help='Complete the unprojected shift with the ordinary and fifth-power solid gradients.')
    parser.add_argument('--shift-audit', action='store_true',
                        help='Record the integrated, proposed and applied shifts at the analytic wall.')
    parser.add_argument('--power-audit', action='store_true',
                        help='Evaluate the always-sum pressure law on every fifth midpoint.')
    args = parser.parse_args()
    if args.no_shifting and not args.stabilized:
        parser.error('--no-shifting compares against the --stabilized case.')
    bypass_projection = args.unprojected or args.integrated
    if bypass_projection and (args.wall != 'analytic' or not args.stabilized or args.no_shifting or args.shift_audit):
        parser.error('Changing the shift requires the stabilized analytic run without the projection audit.')
    if args.shift_audit and (args.wall != 'analytic' or not args.stabilized or args.no_shifting):
        parser.error('--shift-audit requires the analytic wall with shifting enabled.')
    if args.frame_stride < 1:
        parser.error('--frame-stride must be positive')
    if args.stabilized and args.power_audit:
        parser.error('The pressure-only power audit requires the pressure-only run.')
    if args.power_audit and args.wall != 'analytic':
        parser.error('The wall-power decomposition uses the separate analytic wall terms.')
    output = args.output.resolve()
    torch.set_default_dtype(torch.float64)
    with experiment_solver(changes=['triangle-rest-wall-density.patch'],
                           extra_modules=['warpSPH.modules.pressure.elementWall']) as solver:
        from warpSPHCore.wp_type_config import scalar_t
        import run_triangle_decay as triangle

        if scalar_t != wp.float64:
            parser.error('Set warpSPHCore_PRECISION=float64 before running this experiment.')
        rhs = solver._deltaSPH_rhs
        stages = 0
        wall_error = None
        powers = []

        def observe(system, dt, config, scheme_config, verbose=False, stageIndex=None):
            nonlocal stages, wall_error
            assert scheme_config.pressureForceTerm.name == args.pressure_form
            result = rhs(system, dt, config, scheme_config, verbose, stageIndex)
            stages += 1
            if args.wall == 'sampled':
                state = result[2]
                rows = state.rigidBodies[0].particleIndices
                assert rows.numel() > 0
                delta = state.densities[rows] - scheme_config.fluid.restDensity
                error = torch.stack((delta.abs().max(), state.pressures[rows].abs().max()))
                wall_error = error if wall_error is None else torch.maximum(wall_error, error)
            elif args.power_audit and stages % 10 == 2:
                powers.append([float(system.t), *power_sample(result, config, scheme_config, solver)])
            return result

        stop_at_alarm = partial(triangle.run, velocityAlarmStopRatio=100., velocityScale=2.6)
        raw_steps = 0

        def pass_raw_shift(boundary, state, domain, shift):
            nonlocal raw_steps
            raw_steps += 1
            return shift

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(solver, '_deltaSPH_rhs', observe))
            hooks.enter_context(patch.object(triangle, 'run', stop_at_alarm))
            if bypass_projection:
                hooks.enter_context(patch('warpSPH.modules.shifting.elementWall.elementWallShift', pass_raw_shift))
            terms = ()
            if args.integrated:
                from warpSPHBoundaries.fluxbridge import Term
                from triangle_integrated_shift import complete_particle_shift
                hooks.enter_context(complete_particle_shift(triangle))
                terms = (Term.kernel_gradient, Term.kernel_tensile_gradient)
            triangle.simulate(output, args.wall, args.until, pressure_only=not args.stabilized,
                              contact_mode='impulse' if args.stabilized else 'off',
                              disable_shifting=args.no_shifting, audit_shift=args.shift_audit,
                              additional_wall_terms=terms,
                              frame_stride=args.frame_stride,
                              velocity_x=args.velocity_x, precision='float64', pressure_force_term=args.pressure_form)

    error = None if wall_error is None else wall_error.tolist()
    receipt = dict(model='rho_b = rho0, p_b = 0', pressure_form=args.pressure_form, rhs_stages=stages,
                   max_sampled_wall_density_error_and_absolute_pressure=error)
    if bypass_projection:
        receipt['unprojected_shift_steps'] = raw_steps
        receipt['solid_support_completion'] = args.integrated
        assert raw_steps > 0
    (output / 'wall-density-audit.json').write_text(json.dumps(receipt, indent=2))
    if args.power_audit:
        live = {'Antuono': 'antuono', 'conservative': 'difference', 'nonConservative': 'sum'}[args.pressure_form]
        (output / 'stage-power.json').write_text(json.dumps(dict(
            columns=['t', live, f'{live}_wall', 'always_sum', 'absolute_term_scale'], rows=powers)))
    assert stages > 0 and (args.wall != 'sampled' or error == [0., 0.])


if __name__ == '__main__':
    main()
