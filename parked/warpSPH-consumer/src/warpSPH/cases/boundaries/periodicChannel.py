"""Plane Poiseuille flow between two analytic plates, periodic in x, driven by a body force (rung 3 of the boundaries repo's validation ladder, the gate of the channel-flow group,
docs/historic_plans/ANALYTIC_BOUNDARIES_PLAN.md stage 3).

    box [0, L] x [0, W], with fixed physical plates at y=0 and W and a paired periodic cut along x,
    `schemeConfig.bodyForce = (f, 0)` the pressure-gradient driver (momentum only, also in the wall pressure condition)

Steady state: `u(y) = f y (W - y) / (2 nu)`, mean `f W^2 / (12 nu)`, the plate loads sum to `rho f W L`. The viscosity is the artificial one (`alpha`, `nu = alpha c0 h / (8 xi)`: the wall term of the
no-slip mirror is the same operator): `nuReference` overrides it with a measured value (the shear-wave decay of the same discretisation, `shearWave=True`). The diagnostics report the fitted
amplitude of the profile over the parabola (1 = the wall is no-slip at y = 0, W with the bulk viscosity: free slip or a too weak wall flatten / sharpen it) and the plate loads.

`shearWave=True`: no plates, fully periodic, `u_x = u0 sin(2 pi y / W)`, no force: the amplitude decays as `exp(-nu k^2 t)`, which measures the viscosity of the discretisation.
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Dict

import torch

from ...enumTypes import *  # noqa: F401,F403
from ...enumTypes import isIncompressibleScheme
from ...runner import Case, RunContext, caseMain, registerCase
from ...utils import buildDomainDescription
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
                                 buildRegionSystem, fluidRegion, setupTimestep, shapeSdf, weaklyCompressibleDiagnostics)

__all__ = ['periodicChannelCase']

from warpSPHCore.kernels import sphKernel_xi


def configureScheme(ctx: RunContext) -> None:
    Lx = ctx.spec.L
    dx = Lx / ctx.spec.nx
    W = ctx.param('W')
    shear = ctx.param('shearWave')
    ny = ctx.spec.nx if shear else int(round(W / dx))          # the shear-wave box is square (wavelength 1: the long-wave viscosity, the finite-k correction of the symbol is (k dx)^2 small)
    ctx.scratch['W'] = ny * dx                                  # the lattice height: the channel is a whole number of rows
    h = ctx.spec.n_h * dx
    pad = 2.0 * h
    # the sampler puts lattice nodes on the non-periodic axes and cell centres on the periodic ones: the half-spacing shift of the lower bound puts the first rows at dx / 2 from the plates, as the boundaries repo's lattice
    ymin, ymax = (0.0, ny * dx) if shear else (-pad - 0.5 * dx, ny * dx + pad + 0.5 * dx)
    domain = buildDomainDescription(Lx, ctx.spec.dim, True, ctx.device, ctx.dtype)
    domain.min = torch.tensor([0.0, ymin], device=ctx.device, dtype=ctx.dtype)
    domain.max = torch.tensor([Lx, ymax], device=ctx.device, dtype=ctx.dtype)
    domain.periodic[:] = torch.tensor([True, bool(shear)], device=domain.periodic.device)
    ctx.config.domain = domain
    ctx.config.dx = dx
    ctx.config.nx = ctx.spec.nx

    if shear:
        configureFlow(ctx, dx, shear=True)
    else:
        if ctx.param('wallRepresentation') != 'fluxbridge':
            raise ValueError('The periodic channel plates use wallRepresentation=fluxbridge')
        _configureFluxBridgeChannel(ctx)


def configureFlow(ctx: RunContext, dx: float, shear: bool = False, *, fixed_channel: bool = False) -> None:
    """The scheme knobs the periodic validation cases share (`periodicChannel`, `stokesArray`): no gravity, the viscosity (the alpha artificial one or the physical Morris one with the no-slip moment closure),
    the uniform body force and its wall pressure condition, the periodic wall images, the stage 2 options of the incompressible loops."""
    sc = ctx.schemeConfig
    sc.surfaceDetectionConfig.active = False
    sc.gravityConfig.active = False
    sc.diffusionParams.inviscid = True
    sc.diffusionParams.inviscidAlpha = ctx.param('alpha')
    sc.wallViscosityClosure = ctx.param('wallViscosityClosure')
    inc = isIncompressibleScheme(ctx.scheme)
    if inc or ctx.param('fluidViscosity') == 'morris':
        from ...enumTypes import ViscosityTerm
        h = float(ctx.spec.n_h) * dx
        if fixed_channel:
            from ...modules.analyticBoundary.viscosityCalibration import morrisLatticeFactor
            cal = morrisLatticeFactor(ctx.config.kernel, ctx.spec.n_h)
        else:
            from ...modules.analyticBoundary.viscosityCalibration import morrisCalibration
            cal = morrisCalibration(h, dx, dx * dx)
        nu = ctx.param('nuPhysical') if inc else ctx.param('alpha') * ctx.param('soundSpeed') * h / (8.0 * float(sphKernel_xi(ctx.config.kernel.value, 2)))
        sc.diffusionParams.inviscid = False
        sc.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        sc.diffusionParams.viscidNu = nu / cal
        sc.morrisCalibration = None
        sc.complementMoments = ctx.param('complementMoments')
        ctx.scratch['morrisCal'] = cal
    if inc:
        sc.freeSurface = False
    sc.analyticPeriodicWalls = not shear
    sc.wallPressureViscous = bool(ctx.param('wallPressureViscous', False))
    sc.bodyForce = (ctx.param('fShear') if shear else ctx.param('f'), 0.0)
    sc.bodyForceAtWall = ctx.param('bodyForceAtWall')
    if not shear:
        sc.analyticWallLoads = not inc
    if hasattr(sc, 'shiftProperties'):
        from ...configurations.moduleConfigurations.shifting import ShiftingProjectionScheme, ShiftingScheme
        sc.shiftProperties.active = ctx.param('shifting')
        sc.shiftProperties.scheme = ShiftingScheme[ctx.param('shiftScheme')]
        sc.shiftProperties.projectionScheme = ShiftingProjectionScheme[ctx.param('shiftProjection')]




def _configureFluxBridgeChannel(ctx):
    from warpSPHBoundaries import Body
    from warpSPHBoundaries.fluxbridge import Geometry
    import warp as wp

    sc = ctx.schemeConfig
    projection = isIncompressibleScheme(ctx.scheme)
    if ctx.spec.dim != 2 or (ctx.spec.scheme != 'deltaSPH' and not projection):
        raise NotImplementedError('Fixed periodic plates support 2D delta-SPH, IISPH and DFSPH')
    if projection:
        from ...caseUtils.projection import validateProjectionOptions
        validateProjectionOptions(ctx)
        if sc.iisph.boundaryPressure != 'self' or sc.dfsph.pressureBoundary != 'native':
            raise NotImplementedError('The projected periodic channel uses the IISPH self-pressure wall operator')
        if ctx.param('shifting'):
            raise NotImplementedError('Projected channels require --no-shifting')
    if ctx.param('fluidViscosity') not in ('alpha', 'morris'):
        raise ValueError('The fixed channel supports alpha and Morris viscosity')
    closures = ('mirror', 'noslipMoment') if projection else ('mirror', 'alphaMirror')
    if ctx.param('wallViscosityClosure') not in closures or ctx.param('wallPressureViscous', False):
        raise NotImplementedError('Unsupported viscosity closure for the fixed periodic channel scheme')
    if ctx.param('shifting') and ctx.param('shiftScheme') not in ('deltaSPH', 'michel2022'):
        raise NotImplementedError('The fixed periodic polygon channel supports deltaSPH and Michel 2022 shifting')
    if ctx.param('wallBC') not in ('freeSlip', 'noSlip'):
        raise ValueError('The fixed channel requires freeSlip or noSlip plates')
    if not 0 < ctx.spec.n_h < ctx.spec.nx / 2:
        raise ValueError('The fixed periodic channel requires support shorter than half the period')
    L, width = ctx.spec.L, ctx.scratch['W']
    if width < 2 * ctx.spec.n_h * ctx.config.dx:
        raise ValueError('A support may touch at most one fixed channel plate')
    configureFlow(ctx, ctx.config.dx, fixed_channel=True)
    half = L / 2
    edges = torch.tensor([[[-half, 0], [half, 0]], [[half, 0], [half, width]],
                          [[half, width], [-half, width]], [[-half, width], [-half, 0]]],
                         dtype=ctx.dtype, device=ctx.device)
    seams = torch.tensor([[1, 3]], dtype=torch.int32, device=ctx.device)
    stream = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(ctx.device))) if ctx.device.type == 'cuda' else nullcontext()
    with stream:
        # The plate tile is authored about its centre at (L/2, 0).
        tile = Geometry.polygon(wp.from_torch(edges), solid='outside', periodic_seams=wp.from_torch(seams))
    sc.fluxbridgeBodies = (Body(tile, centre=(half, 0.)),)
    sc.fluxbridgeWallBC = ctx.param('wallBC')
    sc.analyticWallLoads = False
    sc.fluxbridgeProjection = projection
    sc._measureFluxBridgePlateLoad = ctx.param('measurePlateLoad')
    ctx.config._hasBoundaryParticles = False


def buildSystem(ctx: RunContext):
    Lx, W = ctx.spec.L, ctx.scratch['W']
    dx = ctx.config.dx
    fluidSdf = shapeSdf('box', args=[[0.5 * Lx, 0.5 * W]], offset=[0.5 * Lx, 0.5 * W])
    return buildRegionSystem(ctx, [fluidRegion(ctx, fluidSdf)])


def initialConditions(ctx: RunContext, system) -> None:
    st = system.state
    st.velocities[:] = 0.0
    if ctx.param('shearWave'):
        W = ctx.scratch['W']
        fluid = st.kinds == 0
        st.velocities[fluid, 0] = ctx.param('u0') * torch.sin(2.0 * math.pi * st.positions[fluid, 1] / W)
    if isIncompressibleScheme(ctx.scheme):
        ctx.scratch['nuNominal'] = ctx.param('nuPhysical')
        if ctx.param('shearWave'):
            raise NotImplementedError('The projected periodic shear-wave initialization is unavailable')
        from ...caseUtils.projectionWall import calibrateProjectionWall
        lower = torch.zeros(2, dtype=ctx.dtype, device=ctx.device)
        upper = torch.tensor((ctx.spec.L, ctx.scratch['W']), dtype=ctx.dtype, device=ctx.device)
        calibrateProjectionWall(ctx, st, lower, upper, ctx.schemeConfig.fluxbridgeBodies[0])
        if ctx.config.dt is None:
            ctx.config.dt = ctx.spec.dt if ctx.spec.dt is not None else 2e-3
        return
    ctx.scratch['nuNominal'] = ctx.param('alpha') * ctx.param('soundSpeed') * float(ctx.spec.n_h) * ctx.config.dx / (8.0 * float(sphKernel_xi(ctx.config.kernel.value, 2)))
    setupTimestep(ctx, system)


def diagnostics(ctx: RunContext, state) -> Dict[str, float]:
    st = state.state
    f = st.kinds == 0
    if isIncompressibleScheme(ctx.scheme):
        v = st.velocities[f]
        out = {'maxVelocity': float(torch.linalg.norm(v, dim=-1).max()), 'kineticEnergy': float(0.5 * (st.masses[f] * (v ** 2).sum(-1)).sum()),
               'minDensity': float(st.densities[f].min()), 'maxDensity': float(st.densities[f].max())}
    else:
        out = weaklyCompressibleDiagnostics(ctx, state)
    W = ctx.scratch['W']
    y, u = st.positions[f, 1].double(), st.velocities[f, 0].double()
    if ctx.param('shearWave'):
        s = torch.sin(2.0 * math.pi * y / W)
        out['modeAmplitude'] = float((u * s).sum() / (s * s).sum()) / (ctx.param('u0') or 1.0)
        return out
    nu = ctx.param('nuReference') or ctx.scratch['nuNominal']
    exact = ctx.param('f') * y * (W - y) / (2.0 * nu)
    out['profileAmplitude'] = float((u * exact).sum() / (exact * exact).sum())
    out['meanVelocity'] = float(u.mean())
    out['meanVelocityRef'] = ctx.param('f') * W * W / (12.0 * nu)
    out['fluidMass'] = float(st.masses[f].sum())
    load = getattr(ctx.schemeConfig, '_fluxbridgePlateLoad', None)
    if load is not None:
        # Diagnostic readback after the integrator's last RHS.
        pressure, viscosity, total = load.values.tolist()
        out.update(platePressureLoad=pressure, plateViscousLoad=viscosity, plateLoad=total)
    return out


def extraData(ctx: RunContext, state) -> Dict:
    return {k: ctx.param(k) for k in periodicChannelCase.params}


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)

periodicChannelCase = registerCase(Case(
    name='periodicChannel',
    scheme='deltaSPH',
    description=('Plane Poiseuille flow between two periodic plates with a streamwise body force. '
                 'The fixed Wendland C2 delta-SPH case uses FluxBridge walls and Michel shifting. '
                 'For IISPH or DFSPH select semiImplicitEuler, noslipMoment and --no-shifting. '
                 'plateLoad is the total horizontal reaction on both plates for the last step.'),
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    initialConditions=initialConditions,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=extraData,
    defaults=dict(
        WEAKLY_COMPRESSIBLE_DEFAULTS,
        caseName='periodicChannel',
        nx=48,                      # particles per unit length: the box is 1 long
        L=1.0,
        n_h=4.0,
        kernel='Wendland2',          # the analytic wall shifting is C2 only
        integrationScheme='rungeKutta2',
        execution='eager',
        periodic=True,
        tLimit=12.0,
        plotInterval=200,
    ),
    params=dict(
        WEAKLY_COMPRESSIBLE_PARAMS,
        alpha=0.5,
        soundSpeed=10.0,
        targetDt=2e-4,
        W=0.5,
        f=0.05,
        wallBC='noSlip',
        wallRepresentation='fluxbridge',
        measurePlateLoad=True,
        fluidViscosity='alpha',           # 'alpha' (the artificial viscosity, delta+'s default) | 'morris' (Morris 1997, the shear-carrying operator the no-slip closure is built for)
        wallViscosityClosure='mirror',    # 'mirror' (the exact wall Laplacian with the antisymmetric mirror) | 'noslipMoment' (the moment closure, Morris only)
        complementMoments=True,
        bodyForceAtWall=True,
        shearWave=False,
        fShear=0.0,                  # the body force of the plate-free box (a uniform force on a periodic fluid: the mean velocity grows as f t)
        u0=0.05,
        nuReference=None,
        # Native pressure projection uses physical Morris viscosity and the calibrated lattice.
        nuPhysical=0.0185,
        shifting=True,
        shiftScheme='michel2022',
        shiftProjection='michel2022',
    ),
))


if __name__ == '__main__':
    caseMain(periodicChannelCase)
