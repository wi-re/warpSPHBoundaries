"""Warp analytic consumer contract and hard removal of legacy dispatch."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries import fluxbridge as fb


def fixture(precision='float64'):
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    real=getattr(wp,precision)
    g=fb.Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device='cpu'),2)
    grid=ParticleHashFixture([[.2,.2],[3.,3.]],[1.,1.],precision=precision,device='cpu')
    search=fb.DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=64)
    q=wp.array([[.2,.2,0.],[3.,3.,0.]],dtype=wp.vec3 if precision=='float32' else wp.vec3d,device='cpu')
    h=wp.ones(2,dtype=real,device='cpu')
    return g,search,q,h


def material(g,affine=False):
    real=g.elements.dtype
    return (fb.AffineResistanceMaterial if affine else fb.ResistanceMaterial)(
        g,wp.array([[[[2.,0.],[0.,3.]]]],dtype=real,device='cpu'),wp.zeros((1,3,2),dtype=real,device='cpu'))


@pytest.mark.parametrize('precision',['float32','float64'])
def test_analytic_moments_fields_and_transpose(precision):
    g,search,q,h=fixture(precision);real=getattr(wp,precision)
    evaluator=fb.Evaluator(g,fb.baseline(2),precision=precision,search=search)
    assert evaluator.backend=='warp' and evaluator.method=='analytic'
    moments=evaluator.prepare_device(q,h,pair_capacity=2);values=moments.launch().numpy()
    assert values.dtype==np.dtype(precision)
    assert np.isfinite(values).all() and np.array_equal(values[1],np.zeros_like(values[1]))
    field=fb.PolynomialField.constant(g,wp.ones(1,dtype=real,device='cpu'))
    compiled=fb.FieldEvaluator(field,precision=precision,search=search)
    batch=compiled.prepare_device(q,h,pair_capacity=2);batch.launch()
    np.testing.assert_allclose(batch.numpy().reshape(-1),values[:,0],rtol=1e-5,atol=1e-6)
    out=wp.empty_like(compiled.coefficients,device='cpu')
    batch.transpose_device(wp.array([[2.],[3.]],dtype=real,device='cpu'),wp.ones(2,dtype=real,device='cpu'),out)
    np.testing.assert_allclose(out.numpy().sum(),2*values[0,0],rtol=1e-5,atol=1e-6)
    result=batch.values;batch.launch();assert batch.values is result


@pytest.mark.parametrize('affine',[False,True])
def test_material_work_contract_survives_without_native_dispatch(affine):
    g,search,q,h=fixture();model=material(g,affine);compiled=model.compile(search=search)
    batch=compiled.prepare_device(q,h,pair_capacity=2)
    u=wp.ones((2,2),dtype=wp.float64,device='cpu');mass=wp.ones(2,dtype=wp.float64,device='cpu')
    args=(u,mass,wp.full((2,2,2),.1,dtype=wp.float64,device='cpu')) if affine else (u,mass)
    batch.apply_device(*args);batch.check()
    assert compiled.backend==model.backend=='warp'
    assert np.isfinite(batch.force.numpy()).all() and np.isfinite(batch.reaction.numpy()).all()
    assert batch.dissipation.numpy()[0]>=0


@pytest.mark.parametrize('option', [
    {'method': 'conditioned_boundary'}, {'method': 'tet_quadrature'},
    {'method': 'analytic'}, {'nodes': 16}, {'preparation': 'device'},
    {'conditioning': 'protected'},
])
def test_removed_selectors_are_errors_for_evaluators_and_materials(option):
    g,search,q,h = fixture()
    with pytest.raises(TypeError):
        fb.Evaluator(g, fb.baseline(2), search=search, **option)
    with pytest.raises(TypeError):
        fb.FieldEvaluator(fb.PolynomialField.constant(g,wp.ones(1,dtype=wp.float64,device='cpu')),search=search,**option)
    model = material(g)
    with pytest.raises(TypeError):
        model.compile(search=search,**option)
    with pytest.raises(TypeError):
        model.compile(search=search).prepare_device(q,h,pair_capacity=2,**option)


def test_no_native_or_paired_precision_escape_hatches(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    g,search,q,h = fixture()
    assert fb.DEFAULT_BACKEND == 'warp' and fb.BACKENDS == ('warp',)
    assert fb.Evaluator(g, fb.baseline(2),search=search).backend == 'warp'
    with pytest.raises(ValueError, match='warp'):
        fb.Evaluator(g, fb.baseline(2), backend='native')
    with pytest.raises(ValueError, match='ordinary'):
        fb.Evaluator(g, fb.baseline(2), precision='float32_compensated',search=search)
    with pytest.raises(ValueError):
        fb.local_response(wp.zeros((1,2,2),dtype=wp.float64,device='cpu'),wp.ones((1,2),dtype=wp.float64,device='cpu'),wp.zeros((1,2),dtype=wp.float64,device='cpu'),wp.ones(1,dtype=wp.float64,device='cpu'),precision='float32_compensated')


@pytest.mark.parametrize('name', [
    'SceneBoundary', 'SolidEvaluator', 'SolidStep', 'PolygonEvaluator', 'PolygonStep',
    'PolygonAdjacency', 'BoxEvaluator', 'PlanarEvaluator', 'RadialEvaluator',
    'CircleEvaluator', 'CylinderEvaluator', 'DiskQuadratureEvaluator',
    'WeightedDiskEvaluator', 'DiskArrayEvaluator', 'SphereShellEvaluator',
    'solid_functions', 'prepare_solid_geometry', 'polygon_functions', 'round_functions',
])
def test_removed_public_paths_have_no_alias_or_backend_backdoor(name):
    from warpSPHBoundaries.fluxbridge.backends import warp
    for module in (fb, warp):
        assert name not in module.__all__ and name not in dir(module)
        with pytest.raises(AttributeError):
            getattr(module, name)


@pytest.mark.parametrize('name', ['warpsph', 'disk', 'weighted_disk', 'disks', 'sphere_shell',
    'round', 'conditioned2d', 'tet_quadrature', 'planar_shell'])
def test_removed_modules_have_no_compatibility_shim(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('warpSPHBoundaries.fluxbridge.'+name)


def test_clean_process_evaluates_without_legacy_dependencies():
    source = r'''
import importlib.abc, sys
class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        roots=('torch','scipy','warpSPHCore','warpSPHCore_config',
               'warpSPHBoundaries.scene','warpSPHBoundaries.native')
        names=('warpsph','tet_quadrature','conditioned2d','paired','disk',
               'weighted_disk','disks','sphere_shell','round','solid','polygon',
               '_paired_code','_solid_pair','conditioned_plan','tet_plan')
        if any(fullname==x or fullname.startswith(x+'.') for x in roots) or any(
            fullname=='warpSPHBoundaries.fluxbridge.'+x for x in names):
            raise ImportError('forbidden dependency: '+fullname)
sys.meta_path.insert(0,BlockLegacy())
from warpSPHBoundaries import fluxbridge as fb
import warp as wp
from types import SimpleNamespace
import numpy as np
g=fb.Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=wp.float64,device='cpu'),2)
grid=SimpleNamespace(D=2,sortedPositions=wp.array([[.2,.2]],dtype=wp.float64,device='cpu'),sortedSupports=wp.ones(1,dtype=wp.float64,device='cpu'),sortIndex=wp.zeros(1,dtype=int,device='cpu'),hashTable=wp.array([[0,1],[-1,0]],dtype=int,device='cpu'),sortedCellTable=wp.array([[5,0,1]],dtype=wp.int64,device='cpu'),qMin=wp.array([-1.,-1.],dtype=wp.float64,device='cpu'),numCells=wp.array([4,4],dtype=int,device='cpu'))
s=fb.DeviceSearch(g,particle_grid=grid,cell_width=wp.ones(1,dtype=wp.float64,device='cpu'),support_bound=wp.ones(1,dtype=wp.float64,device='cpu'),cell_capacity=16)
q=wp.array([[.2,.2,0.]],dtype=wp.vec3d,device='cpu');h=wp.ones(1,dtype=wp.float64,device='cpu')
e=fb.Evaluator(g,fb.baseline(2),search=s)
assert np.isfinite(e.prepare_device(q,h,pair_capacity=1).launch().numpy()).all()
f=fb.PolynomialField.constant(g,wp.ones(1,dtype=wp.float64,device='cpu'))
assert np.isfinite(fb.FieldEvaluator(f,search=s).prepare_device(q,h,pair_capacity=1).launch().numpy()).all()
m=fb.ResistanceMaterial(g,wp.array([[[[1.,0.],[0.,1.]]]],dtype=wp.float64,device='cpu'),wp.zeros((1,3,2),dtype=wp.float64,device='cpu'))
b=m.compile(search=s).prepare_device(q,h,pair_capacity=1)
b.apply_device(wp.ones((1,2),dtype=wp.float64,device='cpu'),wp.ones(1,dtype=wp.float64,device='cpu'));b.check()
assert np.isfinite(b.force.numpy()).all()
print('isolated analytic frontend passed')
'''
    result = subprocess.run([sys.executable, '-c', source], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stdout+result.stderr


def test_host_preparation_is_rejected_without_an_upload_shim():
    g,search,q,h=fixture()
    evaluator=fb.Evaluator(g,fb.baseline(2),search=search)
    with pytest.raises(ValueError,match='host query preparation is removed'):
        evaluator.prepare([[.2,.2]],1.)
    with pytest.raises(ValueError,match='host query preparation is removed'):
        material(g).prepare([[.2,.2]],1.,search=search)


def test_root_aliases_do_not_forward_to_reference_or_legacy_evaluation():
    import warpSPHBoundaries as package
    for name in ('value', 'gradient', 'hessian'):
        with pytest.raises(AttributeError):
            getattr(package, name)
