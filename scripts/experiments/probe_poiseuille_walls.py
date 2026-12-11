"""Evaluate the paper wall terms on frozen states of the common channel."""

from dataclasses import replace
import json

import torch

from reference_wall_operators import FerrandFaces, evaluate_reference
from warpSPH.rigidBody.elements import buildBoundaryAdjacency


def probe_walls(output, state, config, setup):
    """Use the benchmark lattice and shared adjacency without taking a step."""
    boundary = buildBoundaryAdjacency(state, config.domain, verletScale=config.verletScale)
    y = state.positions[:, 1]
    gap = setup['gap']
    nu = setup['drive_scale_nu']
    drive = setup['body_acceleration']
    rho = setup['rest_density']
    peak = drive * gap**2 / (8 * nu)
    profile = drive * (gap / 2 + y) * (gap / 2 - y) / (2 * nu)
    zero = torch.zeros_like(y)
    # This standing-mode snapshot gives each wall a nonzero incident velocity
    # in its support. The pressure field is deliberately held fixed.
    normal_mode = .01 * peak * torch.sin(2 * torch.pi * y / gap)
    states = (('parabolic_shear', torch.stack((profile, zero), dim=1), 0., rho * drive * gap / 2),
              ('normal_velocity', torch.stack((zero, normal_mode), dim=1), 0., 0.),
              ('constant_pressure', torch.stack((zero, zero), dim=1), 1., 0.))
    walls = len(boundary.groups['triangles'])
    records = {}
    for name, velocity, pressure, stress in states:
        fluid = replace(state, velocities=velocity, pressures=torch.full_like(y, pressure))
        shear = y.new_zeros((walls, 3, 2))
        shear[:, :, 0] = stress
        faces = FerrandFaces(y.new_full((walls, 3), rho), y.new_full((walls, 3), pressure), shear)
        models = {}
        for model in ('ferrand', 'chiron'):
            term = evaluate_reference(model, fluid, config, boundary, viscosity=nu,
                                      sound_speed=setup['c0'], ferrand_faces=faces if model == 'ferrand' else None)
            samples = torch.column_stack((term.gamma, term.pressure, term.density_rate, term.viscosity))
            if not torch.isfinite(samples).all():
                raise RuntimeError(f'{model} returned nonfinite wall terms on {name}')
            models[model] = dict(samples=samples.tolist(),
                                 wall_only_streamwise_reaction=float(-(state.masses * term.viscosity[:, 0]).sum()))
        records[name] = models

    report = dict(setup=setup, y=y.tolist(),
                  columns=['fluid_support_fraction', 'pressure_ax', 'pressure_ay', 'density_rate',
                           'viscous_ax', 'viscous_ay'], cases=records)
    (output / 'frozen-wall-probes.json').write_text(json.dumps(report, allow_nan=False) + '\n')


def probe_sampled_viscosity(output, system, ctx, setup):
    """Apply the ordinary stage to the exact steady profile on the initial lattice."""
    from warpSPHCore import OperationDirection
    from warpSPH.configurations.region import BCType
    from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
    from warpSPH.modules.mdbc.viscosityVelocity import computeViscosityBoundaryVelocities

    state = system.state
    fluid = state.kinds == 0
    half_gap = 0.5 * setup['gap']
    drive = setup['body_acceleration']
    nu = setup['drive_scale_nu']

    def parabola(y):
        return drive * (half_gap - y) * (half_gap + y) / (2 * nu)

    state.velocities[fluid, 0] = parabola(state.positions[fluid, 1])
    update, adjacency, stage, *_ = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
    y = stage.positions[:, 1]
    wall = stage.kinds == 1
    keywords = dict(wallKinds=(BCType.noSlip,), time=system.t)
    args = (ctx.config, ctx.schemeConfig, adjacency)
    reference = computeViscosityBoundaryVelocities(stage, ctx.config, ctx.schemeConfig,
                                                    adjacency=adjacency, **keywords)
    fluid_ax = computeVelocityDiffusion(stage, *args, operationMode=OperationDirection.FluidToFluid,
                                        **keywords)[:, 0]
    wall_ax = computeVelocityDiffusion(stage, *args, operationMode=OperationDirection.BoundaryToFluid,
                                       **keywords)[:, 0]
    # Read-only stencil controls. Change only the velocity supplied by the
    # wall rows. The polynomial continuation tests the complete lattice moment.
    mirror = -parabola(2 * half_gap - y.abs())
    controls = {}
    for name, exact in [('exact_reflection', mirror), ('quadratic_continuation', parabola(y))]:
        velocities = stage.velocities.clone()
        velocities[wall, 0] = exact[wall]
        control = replace(stage, velocities=velocities)
        controls[name] = computeVelocityDiffusion(
            control, *args, operationMode=OperationDirection.BoundaryToFluid,
            boundaryVelocitiesPrepared=True)[:, 0]
    fields = dict(height_m=y[fluid] + half_gap, fluid_ax=fluid_ax[fluid],
                  sampled_wall_ax=wall_ax[fluid], stage_ax=update.dvdt[fluid, 0],
                  **{name + '_wall_ax': value[fluid] for name, value in controls.items()})
    rows = dict(height_m=(y[wall] + half_gap).tolist(), prepared_u=reference[wall, 0].tolist(),
                exact_reflected_u=mirror[wall].tolist())
    report = dict(setup=setup, fluid={name: values.tolist() for name, values in fields.items()},
                  wall=rows, exact_total_viscous_ax=-drive)
    (output / 'sampled-viscosity.json').write_text(json.dumps(report, allow_nan=False) + '\n')
