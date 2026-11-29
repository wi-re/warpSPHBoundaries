"""Periodic flow past a fixed disc or grid-aligned square.

A Dirichlet buffer at the streamwise seam prescribes the freestream speed U.
The transverse seam is periodic. A smooth initial flow meets the stationary
obstacle, and the bulk speed is free to respond to the wake.

Re = U D / nu. Drag and lift use the force per unit depth divided by
0.5 rho U² D. The obstacle is centred at (xb, Ly / 2).
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from ...configurations.moduleConfigurations.boundaryConditions import BoundaryCondition, BoundaryConditionType
from ...modules.boundaryConditions import enforceDirichlet
from ...runner import Case, RunContext, caseMain, registerCase
from ...utils import buildDomainDescription
from warpSPHCore.kernels import sphKernel_xi
from ._fixed_obstacle import buildObstacleFluid, configureFixedObstacle, obstacleLocalCoordinates
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS,
                                 WEAKLY_COMPRESSIBLE_PARAMS,
                                 setupTimestep, shapeSdf, weaklyCompressibleDiagnostics)

__all__ = ['cylinderWakeCase']

def _geometry(ctx: RunContext):
    """(Lx, Ly, xc, yc) of the lattice: the box a whole number of rows, the body centre on the lattice half-spacing lines for the square."""
    dx = ctx.spec.L / ctx.spec.nx
    nx = ctx.spec.nx
    ny = int(round(ctx.param('Ly') / dx))
    xc, yc = ctx.param('xb'), 0.5 * ny * dx
    if ctx.param('shape') == 'square':
        yc, xc = round(yc / dx) * dx, round(xc / dx) * dx
    return nx * dx, ny * dx, xc, yc


def _bodySdf(ctx: RunContext, xc: float, yc: float):
    D = ctx.param('D')
    if ctx.param('shape') == 'square':
        return shapeSdf('box', args=[[0.5 * D, 0.5 * D]], offset=[xc, yc])
    return shapeSdf('circle', size=0.5 * D, offset=[xc, yc])


def _freestreamBoundary(length, support, speed):
    """One kernel support on each side of the streamwise periodic seam."""
    def seamSdf(positions):
        x = positions[:, 0]
        distance = torch.minimum(x, length - x) - support
        normal = torch.zeros_like(positions)
        normal[:, 0].fill_(1.).masked_fill_(x >= .5 * length, -1.)
        return distance, normal

    def streamwiseVelocity(state, config, schemeConfig, positions, d, n, t, dt):
        velocity = state.velocities.clone()
        velocity[:, 0] = speed
        return velocity

    return BoundaryCondition(type=BoundaryConditionType.constant, sdf=seamSdf,
                             dirichletFunctions={'velocities': streamwiseVelocity})


def configureScheme(ctx: RunContext) -> None:
    Lx, Ly, xc, yc = _geometry(ctx)
    dx = ctx.spec.L / ctx.spec.nx
    domain = buildDomainDescription(ctx.spec.L, ctx.spec.dim, True, ctx.device, ctx.dtype)
    domain.min = torch.zeros(2, device=ctx.device, dtype=ctx.dtype)
    domain.max = torch.tensor([Lx, Ly], device=ctx.device, dtype=ctx.dtype)
    domain.periodic[:] = True
    ctx.config.domain = domain
    ctx.config.dx = dx
    ctx.config.nx = ctx.spec.nx
    ctx.scratch['W'] = Ly
    diameter, speed = ctx.param('D'), ctx.param('U')
    shape = ctx.param('shape')
    if shape not in ('disk', 'square'):
        raise ValueError('cylinderWake requires shape=disk or shape=square')
    if not all(math.isfinite(x) and x > 0 for x in (diameter, speed, ctx.param('Re'))):
        raise ValueError('cylinderWake requires positive D, U and Re')
    support = float(ctx.spec.n_h) * dx
    buffer_gap = min(xc, Lx - xc) - .5 * diameter - support
    if buffer_gap <= 0.:
        raise ValueError('The wake obstacle must lie outside the freestream buffer')
    configureFixedObstacle(ctx, center=(xc, yc), half_size=diameter/2, box=shape == 'square')
    sc = ctx.schemeConfig
    sc.analyticPeriodicWalls = True
    sc.bodyForce = None
    sc.bodyForceAtWall = False
    sc.boundaryConditions = [_freestreamBoundary(Lx, support, speed)]
    ctx.scratch['bufferGap'] = buffer_gap
    # the viscosity of the Reynolds number: nu = U D / Re
    nu = ctx.param('U') * ctx.param('D') / ctx.param('Re')
    ctx.scratch['nuNominal'] = nu
    if ctx.param('fluidViscosity') == 'morris':
        sc.diffusionParams.viscidNu = nu / ctx.scratch['morrisCal']
    else:
        # Re is nominal for the continuum artificial-viscosity coefficient.
        sc.diffusionParams.inviscidAlpha = nu * 8.0 * float(sphKernel_xi(ctx.config.kernel.value, 2)) / (ctx.param('soundSpeed') * support)


def buildSystem(ctx: RunContext):
    Lx, Ly, xc, yc = _geometry(ctx)
    fluid = shapeSdf('box', args=[[0.5 * Lx, 0.5 * Ly]], offset=[0.5 * Lx, 0.5 * Ly])
    return buildObstacleFluid(ctx, fluid, _bodySdf(ctx, xc, yc))


def _initialVelocity(local, speed, diameter, width, *, box):
    """Curl of the streamfunction U*y*smoothstep(distance/width)."""
    half_size = .5 * diameter
    if box:
        displacement = local.sign() * (local.abs() - half_size).clamp_min(0.)
    else:
        radius = torch.linalg.vector_norm(local, dim=1, keepdim=True)
        displacement = local * (1. - half_size / radius.clamp_min(half_size))
    # The displacement from the closest solid point has length d and is d*grad(d).
    t = (torch.linalg.vector_norm(displacement, dim=1) / width).clamp_max(1.)
    blend = t**3 * (10. + t * (-15. + 6. * t))
    # d(blend)/d(d) contains t**2, so the velocity needs no division by d.
    slope = (30. / width**2) * local[:, 1] * t * (1. - t)**2
    return speed * torch.stack((blend + slope * displacement[:, 1],
                               -slope * displacement[:, 0]), dim=1)


def initialConditions(ctx: RunContext, system) -> None:
    st = system.state
    Lx, Ly, xc, yc = _geometry(ctx)
    U, D = ctx.param('U'), ctx.param('D')
    period = ctx.config.domain.max - ctx.config.domain.min
    local = obstacleLocalCoordinates(ctx, st.positions, period)
    # Finish the ramp before its nearest periodic image changes.
    width = min(D, .5 * (min(Lx, Ly) - D), ctx.scratch['bufferGap'])
    st.velocities.copy_(_initialVelocity(local, U, D, width, box=ctx.param('shape') == 'square'))
    ctx.scratch['blockage'] = D / Ly
    ctx.scratch['bodyCentre'] = (xc, yc)
    setupTimestep(ctx, system)
    applyFreestream(ctx, system, 0)


def applyFreestream(ctx: RunContext, system, step: int) -> None:
    # The RHS applies the same condition at each stage. Reapply to the
    # accepted state after integration and shifting, before any output.
    enforceDirichlet(system, system.t, ctx.config.dt, ctx.config, ctx.schemeConfig)


def diagnostics(ctx: RunContext, state) -> Dict[str, float]:
    out = weaklyCompressibleDiagnostics(ctx, state)
    load = getattr(ctx.schemeConfig, '_fluxbridgeObstacleLoad', None)
    if load is not None:
        # Last RHS force per depth. Normalize by the prescribed freestream speed.
        q = 0.5 * ctx.schemeConfig.fluid.restDensity * ctx.param('U') ** 2 * ctx.param('D')
        horizontal, vertical = load.values.tolist()
        for axis, (pressure, viscosity, total) in zip(('drag', 'lift'), (horizontal, vertical)):
            out[axis + 'PressureCoefficient'] = pressure / q
            out[axis + 'ViscousCoefficient'] = viscosity / q
            out[axis + 'Coefficient'] = total / q
    return out


def extraData(ctx: RunContext, state) -> Dict:
    return {k: ctx.param(k) for k in cylinderWakeCase.params}


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)

cylinderWakeCase = registerCase(Case(
    name='cylinderWake',
    scheme='deltaSPH',
    description='C2 delta-SPH flow past a fixed disc or square with a streamwise Dirichlet buffer in a periodic box. Reports pressure and viscous drag and lift.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    initialConditions=initialConditions,
    acceptedStep=applyFreestream,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=extraData,
    defaults=dict(
        WEAKLY_COMPRESSIBLE_DEFAULTS,
        caseName='cylinderWake',
        execution='eager',
        nx=300,
        L=30.0,
        n_h=4.0,
        kernel='Wendland2',
        integrationScheme='rungeKutta2',
        periodic=True,
        tLimit=150.0,
        plotInterval=400,
    ),
    params=dict(
        WEAKLY_COMPRESSIBLE_PARAMS,
        wallRepresentation='fluxbridge',
        shape='disk',
        D=1.0,
        U=1.0,
        Re=100.0,
        Ly=15.0,
        xb=10.0,
        soundSpeed=10.0,
        alpha=0.1,
        fluidViscosity='morris',
        wallBC='noSlip',
        wallViscosityClosure='mirror',
        wallPressureViscous=False,
        complementMoments=True,
        shifting=True,
        shiftScheme='michel2022',
        shiftProjection='michel2022',
        targetDt=1e-3,
    ),
))


if __name__ == '__main__':
    caseMain(cylinderWakeCase)
