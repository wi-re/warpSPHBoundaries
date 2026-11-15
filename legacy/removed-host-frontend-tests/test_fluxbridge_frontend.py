"""Warp analytic consumer contract and hard removal of legacy dispatch."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from warpSPHBoundaries import fluxbridge as fb


def geometry(d):
    return fb.Geometry([np.vstack([np.zeros(d), 2*np.eye(d)])], d)


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_analytic_moments_fields_and_transpose(dimension, precision):
    g = geometry(dimension)
    q = [[.2]*dimension, [3.]*dimension]
    evaluator = fb.Evaluator(g, fb.baseline(dimension), precision=precision, device='cpu')
    assert evaluator.backend == 'warp' and evaluator.method == 'analytic'
    values = evaluator.evaluate(q, 1.)
    assert values.dtype == np.dtype(precision)
    assert np.isfinite(values).all() and np.array_equal(values[1], np.zeros_like(values[1]))
    field = fb.PolynomialField(g, [{(0,)*dimension: 1.}])
    compiled = fb.FieldEvaluator(field, precision=precision, device='cpu')
    batch = compiled.prepare(q, 1.)
    batch.launch()
    np.testing.assert_allclose(batch.numpy().reshape(-1), values[:, 0], rtol=1e-5, atol=1e-6)
    transpose = batch.transpose([2., 3.], [1., 1.])
    np.testing.assert_allclose(np.asarray(transpose).sum(), 2*values[0, 0], rtol=1e-5, atol=1e-6)
    # No query changed: launch storage is reused, rather than re-preparing.
    out = batch.values
    batch.launch()
    assert batch.values is out


@pytest.mark.parametrize('affine', [False, True])
def test_material_work_contract_survives_without_native_dispatch(affine):
    model = (fb.AffineResistanceMaterial if affine else fb.ResistanceMaterial)(
        geometry(2), [[np.diag([2., 3.])]], np.zeros((1, 3, 2)))
    compiled = model.compile(precision='float64', device='cpu')
    batch = compiled.prepare([[.2, .2]], 1.)
    args = ([[1., 2.]], [1.], [[[.1, 0.], [0., .2]]]) if affine else ([[1., 2.]], [1.])
    result = batch.apply(*args)
    assert compiled.backend == model.backend == 'warp'
    assert np.isfinite(result.fluid_force).all()
    assert np.isfinite(result.reaction).all()
    assert np.isfinite(result.dissipation).all()
    assert np.asarray(result.dissipation).min() >= 0


@pytest.mark.parametrize('option', [
    {'method': 'conditioned_boundary'}, {'method': 'tet_quadrature'},
    {'method': 'analytic'}, {'nodes': 16}, {'preparation': 'device'},
    {'conditioning': 'protected'},
])
def test_removed_selectors_are_errors_for_evaluators_and_materials(option):
    g = geometry(2)
    with pytest.raises(TypeError):
        fb.Evaluator(g, fb.baseline(2), **option)
    with pytest.raises(TypeError):
        fb.FieldEvaluator(fb.PolynomialField(g, [{(0, 0): 1.}]), **option)
    model = fb.ResistanceMaterial(g, [[np.eye(2)]], np.zeros((1, 3, 2)))
    with pytest.raises(TypeError):
        model.compile(**option)
    with pytest.raises(TypeError):
        model.prepare([[.2, .2]], 1., **option)


def test_no_native_or_paired_precision_escape_hatches(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND', 'native')
    g = geometry(2)
    assert fb.DEFAULT_BACKEND == 'warp' and fb.BACKENDS == ('warp',)
    assert fb.Evaluator(g, fb.baseline(2)).backend == 'warp'
    with pytest.raises(ValueError, match='warp'):
        fb.Evaluator(g, fb.baseline(2), backend='native')
    with pytest.raises(ValueError, match='ordinary'):
        fb.Evaluator(g, fb.baseline(2), precision='float32_compensated')
    with pytest.raises(ValueError, match='ordinary'):
        fb.local_response([np.eye(2)], [[1., 0.]], [[0., 0.]], .1, precision='float32_compensated')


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
import numpy as np
g=fb.Geometry([[[0.,0.],[2.,0.],[0.,2.]]],2)
e=fb.Evaluator(g,fb.baseline(2),precision='float64',device='cpu')
assert np.isfinite(e.evaluate([[.2,.2]],1.)).all()
f=fb.PolynomialField(g,[{(0,0):1.}])
assert np.isfinite(fb.FieldEvaluator(f).evaluate([[.2,.2]],1.)).all()
m=fb.ResistanceMaterial(g,[[np.eye(2)]],np.zeros((1,3,2)))
assert np.isfinite(m.prepare([[.2,.2]],1.).apply([[1.,0.]],[1.]).fluid_force).all()
print('isolated analytic frontend passed')
'''
    result = subprocess.run([sys.executable, '-c', source], capture_output=True, text=True, env=os.environ.copy())
    assert result.returncode == 0, result.stdout+result.stderr


def test_streamed_analytic_batches_match_direct_and_report_no_rule_options():
    evaluator = fb.Evaluator(geometry(2), fb.baseline(2), precision='float64')
    q = [[.2, .2], [.3, .2], [3., 3.]]
    actual, metrics = evaluator.evaluate_streamed(q, 1., chunk_size=1, return_metrics=True)
    np.testing.assert_allclose(actual, evaluator.evaluate(q, 1.), rtol=0, atol=0)
    assert metrics['method'] == 'analytic' and metrics['chunks'] == 3
    assert not any('quadrature' in key or 'nodes' in key for key in metrics)


def test_root_aliases_do_not_forward_to_reference_or_legacy_evaluation():
    import warpSPHBoundaries as package
    for name in ('value', 'gradient', 'hessian'):
        with pytest.raises(AttributeError):
            getattr(package, name)
