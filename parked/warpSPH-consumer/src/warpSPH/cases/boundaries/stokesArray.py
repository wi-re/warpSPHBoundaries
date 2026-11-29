"""Stokes flow through a square periodic array of cylinders (or squares), driven by a uniform body force (rungs 2 and 4 of the boundaries repo's validation ladder; stage 3 E6).

    unit cell [0, 1]^2, fully periodic, one analytic body at the centre (a disk of radius R, or a grid-aligned square of side a), the body force `f` on the fluid only

Steady state: the load of the fluid on the body (pressure + viscous) equals the body force on the fluid, `F = rho f (1 - c) L^2`, and the drag coefficient `K = F / (mu U)`, `U` the superficial velocity (the mean
over the whole cell, the solid counting zero), is compared with the Sangani-Acrivos / Hasimoto expansion of the square array `K_SA = 4 pi / (-1/2 ln c - 0.738 + c - 0.887 c^2 + 2.038 c^3)`, `c = pi R^2 / L^2`,
times `(1 - c)` because the body force acts on the fluid only (a mean pressure gradient would act on the cell). Square: the Fourier-penalisation Stokes solve of the boundaries repo, `K_ref = 25.91` for a = 1/3.
`mu = rho nu`, `nu` the viscosity of the discretisation (`nuReference`, from the shear-wave decay of `periodicChannel`'s `shearWave` mode) or the physical one of the incompressible loops.
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from ...runner import Case, RunContext, caseMain, registerCase
from ...utils import buildDomainDescription
from warpSPHCore.kernels import sphKernel_xi
from ._fixed_obstacle import buildObstacleFluid, configureFixedObstacle
from ..common.plotting import particlePlot
from ..common.weaklyCompressible import (VELOCITY_DENSITY_FIELDS, WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS,
                                 setupTimestep, shapeSdf, weaklyCompressibleDiagnostics)

__all__ = ['stokesArrayCase', 'sanganiAcrivos']

SQUARE_REF = {round(1.0 / 3.0, 6): 25.91}


def sanganiAcrivos(c: float) -> float:
    return 4.0 * math.pi / (-0.5 * math.log(c) - 0.738 + c - 0.887 * c ** 2 + 2.038 * c ** 3)


def wallCut(ctx: RunContext) -> float:
    """Extra initial clearance in particle spacings for an explicit lattice cut."""
    cut = ctx.param('wallCut')
    if cut is None:
        return 0.0
    return float(cut) * ctx.config.dx


def _bodySdf(ctx: RunContext):
    cut = wallCut(ctx)
    center = [0.5 * ctx.spec.L] * 2
    if ctx.param('shape') == 'square':
        a = ctx.param('a')
        return shapeSdf('box', args=[[0.5 * a + cut, 0.5 * a + cut]], offset=center)
    return shapeSdf('circle', size=ctx.param('R') + cut, offset=center)


def configureScheme(ctx: RunContext) -> None:
    dx = ctx.spec.L / ctx.spec.nx
    domain = buildDomainDescription(ctx.spec.L, ctx.spec.dim, True, ctx.device, ctx.dtype)
    domain.min = torch.zeros(2, device=ctx.device, dtype=ctx.dtype)
    domain.max = torch.full((2,), ctx.spec.L, device=ctx.device, dtype=ctx.dtype)
    domain.periodic[:] = True
    ctx.config.domain = domain
    ctx.config.dx = dx
    ctx.config.nx = ctx.spec.nx
    ctx.scratch['W'] = ctx.spec.L
    shape = ctx.param('shape')
    if shape not in ('disk', 'square'):
        raise ValueError('stokesArray requires shape=disk or shape=square')
    box = shape == 'square'
    configureFixedObstacle(ctx, center=(ctx.spec.L / 2.,) * 2,
                           half_size=ctx.param('a') / 2. if box else ctx.param('R'), box=box)


def buildSystem(ctx: RunContext):
    half = ctx.spec.L / 2.
    fluid_sdf = shapeSdf('box', args=[[half, half]], offset=[half, half])
    return buildObstacleFluid(ctx, fluid_sdf, _bodySdf(ctx))


def initialConditions(ctx: RunContext, system) -> None:
    st = system.state
    st.velocities[:] = 0.0
    dx = ctx.config.dx
    area = ctx.param('a') ** 2 if ctx.param('shape') == 'square' else math.pi * ctx.param('R') ** 2
    ctx.scratch['solidFraction'] = area / ctx.spec.L ** 2
    ctx.scratch['nuNominal'] = ctx.param('alpha') * ctx.param('soundSpeed') * float(ctx.spec.n_h) * dx / (8.0 * float(sphKernel_xi(ctx.config.kernel.value, 2)))
    setupTimestep(ctx, system)


def diagnostics(ctx: RunContext, state) -> Dict[str, float]:
    st = state.state
    f = st.kinds == 0
    out = weaklyCompressibleDiagnostics(ctx, state)
    rho0 = ctx.schemeConfig.fluid.restDensity
    V = st.masses[f].double() / rho0
    U = float((V * st.velocities[f, 0].double()).sum()) / ctx.spec.L ** 2                      # the superficial velocity: the whole cell, the solid counting zero
    nu = ctx.param('nuReference') or ctx.scratch['nuNominal']
    out['superficialVelocity'] = U
    out['fluidMass'] = float(st.masses[f].sum())
    load = getattr(ctx.schemeConfig, '_fluxbridgeObstacleLoad', None)
    if load is not None:
        pressure, viscosity, total = load.values[0].tolist()
        out.update(bodyPressureLoad=pressure, bodyViscousLoad=viscosity, bodyLoad=total)
        out['dragCoefficient'] = total / (rho0 * nu * U) if U > 0 and nu > 0 else 0.0
    return out


def extraData(ctx: RunContext, state) -> Dict:
    return {k: ctx.param(k) for k in stokesArrayCase.params}


setupPlot, updatePlot = particlePlot(VELOCITY_DENSITY_FIELDS)

stokesArrayCase = registerCase(Case(
    name='stokesArray',
    scheme='deltaSPH',
    description='C2 delta-SPH flow through periodic fixed FluxBridge discs or squares, including instantaneous drag.',
    buildSystem=buildSystem,
    configureScheme=configureScheme,
    initialConditions=initialConditions,
    diagnostics=diagnostics,
    setupPlot=setupPlot,
    updatePlot=updatePlot,
    extraData=extraData,
    defaults=dict(
        WEAKLY_COMPRESSIBLE_DEFAULTS,
        caseName='stokesArray',
        nx=48,
        L=1.0,
        n_h=4.0,
        kernel='Wendland2',
        integrationScheme='rungeKutta2',
        periodic=True,
        tLimit=20.0,
        plotInterval=200,
    ),
    params=dict(
        WEAKLY_COMPRESSIBLE_PARAMS,
        alpha=0.5,
        soundSpeed=10.0,
        targetDt=2e-4,
        W=1.0,
        shape='disk',
        wallRepresentation='fluxbridge',
        R=0.2,
        a=1.0 / 3.0,
        f=0.03,
        wallBC='noSlip',
        fluidViscosity='alpha',
        wallViscosityClosure='mirror',
        complementMoments=True,
        bodyForceAtWall=True,
        shearWave=False,
        fShear=0.0,
        u0=0.05,
        nuReference=None,
        nuPhysical=0.0185,
        wallCut=0.0,
        shifting=True,
        shiftScheme='michel2022',
        shiftProjection='michel2022',
        wallPressureViscous=False,
    ),
))


if __name__ == '__main__':
    caseMain(stokesArrayCase)
