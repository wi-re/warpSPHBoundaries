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
