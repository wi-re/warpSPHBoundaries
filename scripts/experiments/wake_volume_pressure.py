"""Evolve the tank volume-pressure probes on the fixed Wendland C2 wake disc."""

from dataclasses import replace
from functools import partial

import torch
import warp as wp

from check_periodic_hydrostatic_tank import _affine_pressure_increment, _product_acceleration, _wall_moments
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.pressure.surfaceAware import antuonoSwitch
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore import OperationDirection, OperationProperties, SupportScheme, WarpOperation, warpOperation


def normalized(state, config, scheme, adjacency, boundary, pressure_gradient, pair, wall, *, product):
    if scheme.pressureForceTerm != PressureForceScheme.Antuono or scheme.pressureForceRenormalized:
        raise ValueError('The volume normalization probe requires the unrenormalized Antuono pressure force')
    mass = torch.zeros_like(state.pressures)
    overlap = torch.zeros_like(mass, dtype=torch.bool)
    gradient = torch.zeros_like(state.positions) if product else state.positions[:0]
    boundary.evaluate({'discs': _wall_moments}, state.positions, state.supports, config.domain,
                      inputs=(wp.from_torch(state.kinds), config.kernel.value),
                      outputs=(wp.from_torch(mass), wp.from_torch(gradient, dtype=vec2), wp.from_torch(overlap)))
    props = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                operationMode=OperationDirection.FluidToFluid)
    one = torch.ones_like(mass)
    fields = torch.stack((one, state.pressures), dim=1) if product else one
    sums = warpOperation(state, props, config.domain, fields, adjacency=adjacency)
    s = sums[:, 0] if product else sums
    beta = (1 - mass) / s
    scaled = beta[:, None] * pair
    if product:
        grad_s = warpOperation(state, replace(props, operation=WarpOperation.Gradient),
                               config.domain, one, adjacency=adjacency)
        sign = antuonoSwitch(state.pressures, state.surfaceIndicators)
        moment = sign * state.pressures * s + sums[:, 1]
        _, correction = _product_acceleration(beta, s, gradient, grad_s, moment, state.densities)
        scaled = scaled + correction
    return torch.where(overlap[:, None], scaled, pair), wall


def affine_volume(state, config, scheme, adjacency, boundary, pressure_gradient, pair, wall):
    increment = torch.zeros_like(pair)
    boundary.evaluate({'discs': _affine_pressure_increment}, state.positions, state.supports, config.domain,
                      inputs=(wp.from_torch(pressure_gradient, dtype=vec2), wp.from_torch(state.densities),
                              config.kernel.value), outputs=(wp.from_torch(increment, dtype=vec2),))
    return pair, wall + increment


VOLUME_MODELS = {
    'scale': partial(normalized, product=False),
    'product': partial(normalized, product=True),
    'affine-volume': affine_volume,
}
