"""Registered-case setup for a single stationary compact obstacle."""
import math
from contextlib import nullcontext
from types import SimpleNamespace

import torch

from ...configurations.region import RegionType
from ...regions.filter import filterRegion
from ..common.weaklyCompressible import buildRegionSystem, fluidRegion
from .periodicChannel import configureFlow


def configureFixedObstacle(ctx, *, center, half_size, box):
    import warp as wp
    from warpSPHBoundaries import Body
    from warpSPHBoundaries.fluxbridge import Geometry

    if ctx.scheme.name != 'deltaSPH' or ctx.spec.dim != 2:
        raise NotImplementedError('Compact periodic obstacles require 2D deltaSPH')
    if not ctx.spec.periodic:
        raise NotImplementedError('The compact obstacle requires a doubly periodic case')
    if ctx.param('wallRepresentation', 'fluxbridge') != 'fluxbridge':
        raise NotImplementedError('The compact obstacle case requires wallRepresentation=fluxbridge')
    if ctx.param('wallViscosityClosure') not in ('mirror', 'alphaMirror'):
        raise NotImplementedError('The compact obstacle requires a delta mirror viscosity closure')
    if ctx.param('wallPressureViscous'):
        raise NotImplementedError('The compact obstacle does not support viscous-pressure continuation')
    if ctx.spec.cudaGraph is True or ctx.spec.execution == 'graph':
        raise NotImplementedError('The compact obstacle load diagnostic requires eager execution')
    if ctx.param('wallBC') not in ('freeSlip', 'noSlip'):
        raise ValueError('The compact obstacle requires freeSlip or noSlip')
    if ctx.param('fluidViscosity') not in ('alpha', 'morris'):
        raise ValueError('The compact obstacle requires alpha or Morris fluid viscosity')
    if ctx.param('shifting') and ctx.param('shiftScheme') not in ('deltaSPH', 'michel2022'):
        raise NotImplementedError('The compact obstacle requires deltaSPH or Michel shifting, or shifting=False')
    lengths = (ctx.spec.L, ctx.scratch['W'])
    if not all(math.isfinite(x) and x > 0. for x in lengths):
        raise ValueError('The periodic cell needs positive finite periods')
    if not all(math.isfinite(c) and 0 <= c < length for c, length in zip(center, lengths)):
        raise ValueError('The obstacle centre must lie in the primary period')
    if not math.isfinite(half_size) or not 0 < 2 * half_size < min(lengths):
        raise ValueError('The compact obstacle must fit within a half-period of its centre')
    support = ctx.spec.n_h * ctx.config.dx
    if not 0 < 2 * support < min(lengths):
        raise ValueError('The kernel support must be shorter than half either period')
    if not box and not .125 <= half_size / support <= 16.:
        raise ValueError('The compact disc requires 0.125 <= radius/support <= 16')

    configureFlow(ctx, ctx.config.dx, fixed_channel=True)
    sc = ctx.schemeConfig
    dtype, device = ctx.dtype, ctx.device
    ctx.scratch['obstacleCentre'] = torch.tensor(center, dtype=dtype, device=device)
    stream = (wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)))
              if device.type == 'cuda' else nullcontext())
    with stream:
        if box:
            a = half_size
            edges = torch.tensor([[[-a,-a],[a,-a]], [[a,-a],[a,a]], [[a,a],[-a,a]], [[-a,a],[-a,-a]]],
                                 dtype=dtype, device=device)
            geometry = Geometry.polygon(wp.from_torch(edges))
        else:
            origin = torch.zeros((1,2), dtype=dtype, device=device)
            radius = torch.full((1,), half_size, dtype=dtype, device=device)
            geometry = Geometry.discs(wp.from_torch(origin), wp.from_torch(radius))
    # The obstacle is authored about its centre; the body frame places it.
    sc.fluxbridgeBodies = (Body(geometry, centre=tuple(float(c) for c in center)),)
    sc.fluxbridgeWallBC = ctx.param('wallBC')
    sc.analyticWallLoads = False
    sc._measureFluxBridgeObstacleLoad = True
    ctx.config._hasBoundaryParticles = False


def obstacleLocalCoordinates(ctx, positions, period):
    center = ctx.scratch['obstacleCentre']
    return torch.remainder(positions - center + .5 * period, period) - .5 * period


def buildObstacleFluid(ctx, fluid_sdf, cut_sdf):
    """Sample the original lattice, then cut it by the periodic obstacle SDF."""
    region = fluidRegion(ctx, fluid_sdf)
    center = ctx.scratch['obstacleCentre']
    period = ctx.config.domain.max - ctx.config.domain.min

    def periodic_cut(positions):
        local = obstacleLocalCoordinates(ctx, positions, period)
        return cut_sdf(center + local)

    filterRegion(region, (SimpleNamespace(type=RegionType.Boundary, sdf=periodic_cut),))
    return buildRegionSystem(ctx, (region,))
