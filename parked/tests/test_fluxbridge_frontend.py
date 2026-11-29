"""Analytic consumer contract: BodySet terms, the deprecated field/material chain, option rejection."""
import importlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries import Body, BodySet, Evaluator
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.device_search import DeviceSearch


def fixture(precision='float64', support=1.0, device='cpu', point=(.2, .2)):
    """One triangle and two queries, one inside support and one outside, on Core's hash grid.

    Returns the geometry, the search of the deprecated field/material chain,
    the packed queries and supports, plus the body-set inputs.
    """
    from types import SimpleNamespace
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    real=getattr(wp,precision)
    g=fb.Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    points = [point, (3., 3.)]
    positions=wp.array(points,dtype=real,device=device)
    h=wp.full(2,support,dtype=real,device=device)
    domain=SimpleNamespace(dim=2,min=wp.array([-2.,-2.],dtype=real,device=device),
                           max=wp.array([5.,5.],dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    slots=makeHashMapSlots(2,domain,wp.full(1,support,dtype=real,device=device),device=device)
    grid=slots.update_device(positions,h)
    search=DeviceSearch(g,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,device=device)
    q=wp.array([(x, y, 0.) for x, y in points],dtype=wp.vec3 if precision=='float32' else wp.vec3d,device=device)
    fixture.walls=SimpleNamespace(domain=domain,slots=slots,grid=grid,positions=positions,supports=h)
    return g,search,q,h


def terms_of(geometry, terms, walls, **options):
    """Named terms of one fixed body at the zero pose."""
    bodies=BodySet([Body(geometry)],domain_min=walls.domain.min,domain_max=walls.domain.max)
    ev=Evaluator(bodies,terms,particle_grid=walls.grid,cell_width=walls.slots.hCell,
                 support_bound=walls.slots.radius,**options)
    return ev.update_device(walls.positions,walls.supports)


def material(g,affine=False):
    real=g.elements.dtype
    return (fb.AffineResistanceMaterial if affine else fb.ResistanceMaterial)(
        g,wp.array([[[[2.,0.],[0.,3.]]]],dtype=real,device='cpu'),wp.zeros((1,3,2),dtype=real,device='cpu'))


@pytest.mark.parametrize('precision',['float32','float64'])
def test_analytic_moments_fields_and_transpose(precision):
    g,search,q,h=fixture(precision);real=getattr(wp,precision)
    ev=terms_of(g,('occupancy','gradient'),fixture.walls).launch().check()
    values=ev.values.numpy()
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


def test_terms_needing_a_scratch_workspace_are_rejected_at_setup():
    g,search,q,h=fixture()
    with pytest.raises(NotImplementedError, match='scratch workspace'):
        terms_of(g,('occupancy','gradient'),fixture.walls,kernel='cubic')


@pytest.mark.parametrize('precision',['float32','float64'])
def test_retained_pair_values_are_written_before_their_reduction(precision):
    """Polygon Morris pairs are integrated, not read from stale storage."""
    from types import SimpleNamespace
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    real=getattr(wp,precision);vec3=wp.vec3 if precision=='float32' else wp.vec3d
    edges=wp.array([[[0.,0.],[1.,0.]],[[1.,0.],[1.,1.]],[[1.,1.],[0.,1.]],[[0.,1.],[0.,0.]]],dtype=real,device='cpu')
    g=fb.Geometry.polygon(edges)
    points=[(.05,.5),(.5,.03),(.97,.96),(.5,.5)]
    h=wp.full(len(points),.1,dtype=real,device='cpu')
    domain=SimpleNamespace(dim=2,min=wp.array([-1.,-1.],dtype=real,device='cpu'),max=wp.array([2.,2.],dtype=real,device='cpu'),
                           periodic=wp.zeros(2,dtype=bool,device='cpu'))
    slots=makeHashMapSlots(len(points),domain,wp.full(1,.1,dtype=real,device='cpu'),device='cpu')
    grid=slots.update_device(wp.array(points,dtype=real,device='cpu'),h)
    walls=SimpleNamespace(domain=domain,slots=slots,grid=grid,positions=wp.array(points,dtype=real,device='cpu'),supports=h)
    ev=terms_of(g,('occupancy','morris'),walls)
    batch=ev.groups[0].batch
    assert batch.pairs.size>0
    results=[]
    for marker in (123.,456.):
        batch.pairs.fill_(marker)
        results.append(ev.launch().check().values.numpy().copy())
    assert np.isfinite(results[0]).all()
    np.testing.assert_array_equal(results[0],results[1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("kernel", ["w2", "w4", "w6"])
@pytest.mark.parametrize("precision,tolerance", [("float32", 1e-5), ("float64", 1e-10)])
def test_triangle_occupancy_and_gradient_against_edge_integrals(device, kernel, precision, tolerance):
    """Occupancy and its two derivatives (1/m) for a triangle with 0.5 m support."""
    from oracles import core

    geometry, search, q, h = fixture(precision, support=0.5, device=device, point=(.125, .185))
    values = terms_of(geometry, ('occupancy', 'gradient'), fixture.walls, kernel=kernel).launch().check().values.numpy()
    triangle = geometry.elements.numpy()[0].tolist()
    for i, (point, radius) in enumerate(zip(q.numpy()[:, :2].tolist(), h.numpy().tolist())):
        expected = [core.value(triangle, point, kernel, radius),
                    *core.gradient(triangle, point, kernel, radius)]
        np.testing.assert_allclose(values[i], np.asarray(expected, dtype=float),
                                   rtol=tolerance, atol=0)


@pytest.mark.parametrize('affine',[False,True])
def test_material_work_contract_survives_without_native_dispatch(affine):
    g,search,q,h=fixture();model=material(g,affine);compiled=model.compile(search=search)
    batch=compiled.prepare_device(q,h,pair_capacity=2)
    u=wp.ones((2,2),dtype=wp.float64,device='cpu');mass=wp.ones(2,dtype=wp.float64,device='cpu')
    args=(u,mass,wp.full((2,2,2),.1,dtype=wp.float64,device='cpu')) if affine else (u,mass)
    batch.apply_device(*args);batch.check()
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
        terms_of(g, ('occupancy',), fixture.walls, **option)
    with pytest.raises(TypeError):
        fb.FieldEvaluator(fb.PolynomialField.constant(g,wp.ones(1,dtype=wp.float64,device='cpu')),search=search,**option)
    model = material(g)
    with pytest.raises(TypeError):
        model.compile(search=search,**option)
    with pytest.raises(TypeError):
        model.compile(search=search).prepare_device(q,h,pair_capacity=2,**option)


def test_clean_process_evaluates_without_legacy_dependencies():
    source = r'''
import importlib.abc, sys
class BlockLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        roots=('scipy','warpSPHBoundaries.scene','warpSPHBoundaries.native')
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
from warpSPHBoundaries import Body, BodySet, Evaluator
from warpSPHBoundaries.fluxbridge.device_search import DeviceSearch
g=fb.Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=wp.float64,device='cpu'),2)
grid=SimpleNamespace(D=2,sortedPositions=wp.array([[.2,.2]],dtype=wp.float64,device='cpu'),sortedSupports=wp.ones(1,dtype=wp.float64,device='cpu'),sortIndex=wp.zeros(1,dtype=int,device='cpu'),hashTable=wp.array([[0,1],[-1,0]],dtype=int,device='cpu'),sortedCellTable=wp.array([[5,0,1]],dtype=wp.int64,device='cpu'),qMin=wp.array([-1.,-1.],dtype=wp.float64,device='cpu'),numCells=wp.array([4,4],dtype=int,device='cpu'))
s=DeviceSearch(g,particle_grid=grid,cell_width=wp.ones(1,dtype=wp.float64,device='cpu'),support_bound=wp.ones(1,dtype=wp.float64,device='cpu'))
q=wp.array([[.2,.2,0.]],dtype=wp.vec3d,device='cpu');h=wp.ones(1,dtype=wp.float64,device='cpu')
lo,hi=wp.array([-1.,-1.],dtype=wp.float64,device='cpu'),wp.array([3.,3.],dtype=wp.float64,device='cpu')
grid.qMax,grid.periodicT=hi,wp.zeros(2,dtype=wp.bool,device='cpu')
bodies=BodySet([Body(g)],domain_min=grid.qMin,domain_max=hi)
e=Evaluator(bodies,('occupancy','gradient'),particle_grid=grid,cell_width=wp.ones(1,dtype=wp.float64,device='cpu'),support_bound=wp.ones(1,dtype=wp.float64,device='cpu'))
assert np.isfinite(e.update_device(wp.array([[.2,.2]],dtype=wp.float64,device='cpu'),h).launch().check().values.numpy()).all()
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
