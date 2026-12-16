"""Open hydrostatic tank from the registered dam break, walled by element bodies."""
from dataclasses import replace

from warpSPH.caseUtils.weaklyCompressible import alignInteriorDomainToLattice
from warpSPH.cases.freeSurface.dambreak import dambreakCase, prepareRegions
from warpSPH.configurations.region import BCType, RegionType
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.runner import CaseSpec
from warpSPHCases.tank import fixed_tank_walls, tank_geometry


def _configure(ctx):
    dambreakCase.configureScheme(ctx)
    domain = ctx.config.domain
    domain.periodic[1] = False
    alignInteriorDomainToLattice(domain, ctx.scratch['interiorDomain'], ctx.config.dx)


def tank_case(output, *, shifting=False):
    case = replace(dambreakCase, configureScheme=_configure)
    base = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = base.merged(
        device='cuda:0', cudaGraph=False, nx=128, L=2., nSteps=1, show=False,
        plot=True, video=True, progress=True, quiet=True, exportRoot=str(output / 'open-top'),
        schemeOverrides={'mdbcNoPenShiftMode': 'off'},
        params=dict(W=4., band=5, fillRatio=.5, fluidWidth=1., semiPeriodic=True, fullyPeriodic=False,
                    alignBoundaryLattice=False, hydrostaticInit=True, machTarget=.1,
                    enableFreestream=False, enableNoise=False, enableKolmogorovForcing=False,
                    obstacleActive=False, disableGravity=False, wallBC='noSlip', shifting=shifting),
    )
    return case, spec


def tank_system(ctx, *, split_rectangles=False, walls=None):
    fluid, = (region for region in prepareRegions(ctx) if region.type == RegionType.Fluid)
    ctx.config.regions = ctx.schemeConfig.regions = [fluid]
    system = initializeWeaklyCompressibleSimulation(
        [fluid], ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False)
    wall_kind = BCType[ctx.param('wallBC')]
    system.state = fixed_tank_walls(system.state, tank_geometry(ctx, split_rectangles) if walls is None else walls,
                                   wall_kind=wall_kind)
    return system
