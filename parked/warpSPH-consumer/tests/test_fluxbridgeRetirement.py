"""Legacy boundary selection fails before work; particle and canonical routes stay distinct."""
import importlib
from types import SimpleNamespace as S
import pytest


@pytest.mark.parametrize('operation', ['resolve', 'density', 'viscosity', 'stage', 'iisph'])
def test_legacy_provider_rejected_before_any_execution(operation):
    from warpSPH.modules.analyticBoundary.wallTerms import resolveWall
    from warpSPH.modules.analyticBoundary.density import computeWallDensity
    from warpSPH.modules.analyticBoundary.viscosity import computeWallViscosity
    from warpSPH.modules.analyticBoundary.stages import evaluateStageWall
    from warpSPH.modules.iisph.initialization import initializeIISPHBoundaries
    scheme = S(boundaryProvider=object())
    calls = {
        'resolve': lambda: resolveWall(None, None, scheme, None),
        'density': lambda: computeWallDensity(None, None, scheme),
        'viscosity': lambda: computeWallViscosity(None, None, scheme),
        'stage': lambda: evaluateStageWall(None, None, scheme, None),
        'iisph': lambda: initializeIISPHBoundaries(None, scheme),
    }
    with pytest.raises(NotImplementedError, match='legacy analytic boundary provider'):
        calls[operation]()


def test_particle_configuration_does_not_select_another_wall_engine():
    from warpSPH.modules.analyticBoundary.wallTerms import resolveWall
    from warpSPH.boundary import validateBoundaryRepresentations
    assert resolveWall(None, None, S(boundaryProvider=None), None) is None
    assert validateBoundaryRepresentations([S(representation=None)]) is None
    with pytest.raises(NotImplementedError, match='Scene boundary-provider'):
        validateBoundaryRepresentations([S(representation=object())])


def test_old_case_selector_is_rejected_before_geometry_or_initialization():
    from warpSPH.caseUtils.weaklyCompressible import buildRegions
    with pytest.raises(NotImplementedError, match="wallRepresentation='analytic'"):
        buildRegions(None, None, None, S(wallRepresentation='analytic'), None, None, None)


@pytest.mark.parametrize('name', ['native', 'mirrorStage', 'fluxbridgeDensity',
    'wallMoments', 'wallViscosity', 'noPenetration', 'latticeCalibration',
    'wallPressureMLS', 'contactImpulse', 'continuity', 'pressureLoads'])
def test_retired_module_cannot_be_imported(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('warpSPH.modules.analyticBoundary.' + name)


def test_namespace_and_native_fluid_inventory_do_not_advertise_old_wall_apis():
    from warpSPH.modules import analyticBoundary
    from warpSPH._native_exports import PACKAGES
    retired = {'WallState', 'evaluateWall', 'MLSPressureFit', 'buildMLSPressureFit',
        'latticeCalibration', 'wallIntegral', 'analyticNoPenShift', 'wallLoads',
        'wallPressureAccelerationOmni', 'wallViscousAcceleration'}
    assert not retired & set(analyticBoundary.__all__)
    entry = PACKAGES['warpSPH.modules.analyticBoundary']
    assert set(entry['names']) == set(analyticBoundary.__all__)
    for name in retired:
        assert not hasattr(analyticBoundary, name)


def test_arbitrary_wall_objects_cannot_activate_legacy_contractions():
    from warpSPH.modules.analyticBoundary.wallTerms import wallContinuity
    with pytest.raises(NotImplementedError, match='Retired wall aggregate'):
        wallContinuity(object(), None, None)


@pytest.mark.parametrize('selected', ['native', 'typo', None])
def test_unknown_wall_selector_cannot_fall_back_to_particles(selected):
    from warpSPH.caseUtils.weaklyCompressible import buildRegions
    with pytest.raises(ValueError, match='Unknown wall representation'):
        buildRegions(None, S(), None, S(wallRepresentation=selected), None, None, None)


def test_unconnected_case_cannot_drop_fluxbridge_walls():
    from warpSPH.caseUtils.weaklyCompressible import buildRegions
    with pytest.raises(NotImplementedError, match='no canonical FluxBridge wall contract'):
        buildRegions(None, S(), None, S(wallRepresentation='fluxbridge'), None, None, None)


def test_legacy_region_rejected_before_particle_initialization():
    from warpSPH.initializers.weaklyCompressible import initializeSimulation
    with pytest.raises(NotImplementedError, match='Scene boundary-provider'):
        initializeSimulation([S(representation=object())], None, S(), None, None)


def test_unconnected_kernel_rejected_before_consumer_preparation():
    from warpSPH.modules.analyticBoundary.fluxbridgeDevice import FluxBridgeWall
    from warpSPHCore import KernelFunctions
    with pytest.raises(NotImplementedError, match='No FluxBridge 2D wall integrals for QuinticSpline'):
        FluxBridgeWall(None, S(kernel=KernelFunctions.QuinticSpline), None)
