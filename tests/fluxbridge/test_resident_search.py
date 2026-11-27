"""Whole typed geometry/search/field path; numerical oracles stay here."""
from importlib import import_module
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.fluxbridge import (
    Geometry,Evaluator,FieldEvaluator,PolynomialField,Request,DeviceSearch,DeviceAdjacency,
    ResistanceMaterial,monomials,
)

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])
TYPES=[('float32',1e-5),('float64',1e-10)]


def search_for(geo,q,h,grid=None):
    grid=ParticleHashFixture(q,h,precision=geo.precision,device=geo.device) if grid is None else grid
    search=DeviceSearch(geo,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                        cell_capacity=max(1,geo.element_count*1024),device=geo.device)
    return search,grid



def reject(*args,**kwargs):raise AssertionError('host numerical operation, readback, sync or allocation')


class BlockNumerics:
    def __getattr__(self,name):reject()


def block(patch,device,allocations=False):
    from warpSPHBoundaries.validation.execution import install_blocks
    install_blocks(patch.setattr,device,allocations)
    for short in ('geometry','evaluate','fields','field_plan','plan','triangle_plan','device_search','device_adjacency','material_plan','material','affine'):
        module=import_module('warpSPHBoundaries.fluxbridge.'+short)
        if hasattr(module,'np'):patch.setattr(module,'np',BlockNumerics())
    patch.setattr(wp.array,'numpy',reject)
    patch.setattr(wp,'synchronize',reject);patch.setattr(wp,'synchronize_device',reject)
    if allocations:
        patch.setattr(device.get_allocator(),'allocate',reject)
        patch.setattr(wp.utils,'array_scan',reject);patch.setattr(wp.utils,'radix_sort_pairs',reject)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_whole_device_construction_snapshots_and_actions(device,precision,budget,monkeypatch):
    real=wp.float32 if precision=='float32' else wp.float64
    vertices=wp.array([[[0.,0.],[2.,0.],[0.,2.]],[[2.,0.],[2.,2.],[0.,2.]]],dtype=real,device=device)
    alphas=monomials(2,3)
    coefficients=np.zeros((2,len(alphas),2),dtype=precision)
    coefficients[:,0]=[1.,2.];coefficients[:,alphas.index((3,0))]=[.3,-.2]
    coeff=wp.array(coefficients,dtype=real,device=device)
    g=Geometry(vertices,2);search,grid=search_for(g,[[.2,.3],[9.,9.]],[1.,1.]);f=PolynomialField(g,coeff,degree=3);warm=FieldEvaluator(f,precision=precision,device=device,search=search)
    x=wp.array([[.2,.3,0.],[9.,9.,0.]],dtype=warm.evaluator.api.vec,device=device);h=wp.full(2,1.,dtype=real,device=device)
    loads=wp.array([[.3,-.2],[.4,.5]],dtype=real,device=device);volumes=wp.full(2,.7,dtype=real,device=device)
    # Warm compilation only; all physical construction runs again under blocks.
    w=warm.prepare_device(x,h,pair_capacity=4);w.launch();out=wp.empty_like(warm.coefficients);w.transpose_device(loads,volumes,out)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device))
        geo=Geometry(vertices,2);field=PolynomialField(geo,coeff,degree=3)
        search,_=search_for(geo,None,None,grid=grid)
        owner=FieldEvaluator(field,precision=precision,device=device,search=search)
        b=owner.prepare_device(x,h,pair_capacity=4);b.launch();b.transpose_device(loads,volumes,out)
        vertices.fill_(0.);coeff.fill_(0.)
    np.testing.assert_allclose(b.numpy(),w.numpy(),atol=budget,rtol=budget)
    assert geo.elements.ptr!=vertices.ptr and field.coefficients.ptr!=coeff.ptr
    assert b.neighbors.check()==2
    expected=np.sum(b.numpy()*loads.numpy()*volumes.numpy()[:,None])
    np.testing.assert_allclose(np.sum(out.numpy()*owner.coefficients.numpy()),expected,atol=budget,rtol=budget)
    pointers=[a.ptr for a in (b.q,b.h,b.pq,b.pe,b.offsets,b.reverse,b.reverse_offsets,b.work,b.values)]
    x.fill_(owner.evaluator.api.vec(9.,9.,0.))
    grid.update([[9.,9.],[9.,9.]],[1.,1.])
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        b.update_device(x,h);b.launch();b.transpose_device(loads,volumes,out)
    assert pointers==[a.ptr for a in (b.q,b.h,b.pq,b.pe,b.offsets,b.reverse,b.reverse_offsets,b.work,b.values)]
    assert b.neighbors.check()==0
    np.testing.assert_array_equal(b.numpy(),0.)
    np.testing.assert_array_equal(out.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_sparse_pairs_and_reverse_match_independent_boxes(device,precision,budget):
    rng=np.random.default_rng(932);e=97;n=1103
    corners=rng.uniform(-3,3,(e,2));v=corners[:,None,:]+np.array([[[0.,0.],[.5,0.],[0.,.5]]])
    v[::2]=v[::2,::-1]
    q=rng.uniform(-4,4,(n,2)).astype(precision);h=rng.uniform(.2,.7,n).astype(precision)
    selected=v.astype(precision);lo=selected.min(1);hi=selected.max(1)
    delta=np.maximum(0,np.maximum(lo[None]-q[:,None],q[:,None]-hi[None]))/h[:,None,None]
    distance=np.sum(delta*delta,axis=2)
    margin=64*np.finfo(precision).eps
    qi,ei=np.where(distance<=1+margin)
    real=wp.float32 if precision=='float32' else wp.float64
    geo=Geometry(wp.array(selected,dtype=real,device=device),2)
    search,grid=search_for(geo,q,h)
    adj=DeviceAdjacency(search,n,len(qi)+19,precision=precision)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=search.api.vec,device=device);r=wp.array(h,dtype=real,device=device)
    adj.update(x,r);live=adj.check()
    assert live==len(qi) and live<n*e//10
    np.testing.assert_array_equal(adj.query.numpy()[:live],qi)
    np.testing.assert_array_equal(adj.element.numpy()[:live],ei)
    expected=np.argsort(ei,kind='stable')
    np.testing.assert_array_equal(adj.reverse.numpy()[:live],expected)
    np.testing.assert_array_equal(adj.reverse_offsets.numpy(),np.r_[0,np.cumsum(np.bincount(ei,minlength=e))])
    # Overflow is transactional; no partial CSR may be consumed.
    b=Evaluator(geo,[Request((0,0))],precision=precision,device=device,search=search).prepare_device(x,r,pair_capacity=1)
    b.launch()
    with pytest.raises(OverflowError):b.check()
    assert np.isnan(b.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_frozen_jets_through_resident_search(device,precision,budget,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    real=wp.float32 if precision=='float32' else wp.float64
    for case in cases:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        g=Geometry(wp.array([case['vertices']],dtype=real,device=device),2)
        search,_=search_for(g,[case['query']],[case['h']])
        ev=Evaluator(g,[Request(**r) for r in case['requests']],kernel=kernel,precision=precision,device=device,search=search)
        x=wp.array([[float(t) for t in case['query']]+[0.]],dtype=ev.api.vec,device=device)
        h=wp.full(1,float(case['h']),dtype=real,device=device)
        b=ev.prepare_device(x,h,pair_capacity=3);b.work.fill_(float('nan'));b.launch();b.check()
        expected=np.asarray(case['values'],float)
        assert np.max(abs(b.numpy()[0]-expected)/(1+abs(expected)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_changed_coefficients_and_invalid_inputs(device,precision,budget):
    real=wp.float32 if precision=='float32' else wp.float64
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    field=PolynomialField(geo,wp.ones((1,1,1),dtype=real,device=device),degree=0)
    search,grid=search_for(geo,[[.2,.2]],[1.])
    owner=FieldEvaluator(field,precision=precision,device=device,search=search);ev=owner.evaluator
    x=wp.array([[.2,.2,0.]],dtype=ev.api.vec,device=device);h=wp.ones(1,dtype=real,device=device)
    b=owner.prepare_device(x,h,pair_capacity=2);b.launch();expected=b.numpy().copy()
    coeff=wp.full((1,1,1),2.,dtype=real,device=device);owner.update_coefficients_device(coeff);b.launch()
    np.testing.assert_allclose(b.numpy(),2*expected,atol=budget,rtol=budget)
    coeff.fill_(float('nan'));owner.update_coefficients_device(coeff);b.launch()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.numpy()).all()
    coeff.fill_(1.);owner.update_coefficients_device(coeff);b.update_device(x,h);b.launch();b.check()
    h.fill_(-1);b.update_device(x,h);b.launch()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.numpy()).all()
    with pytest.raises(ValueError,match='contiguous Warp'):ResistanceMaterial(geo,[[[1.,0.],[0.,1.]]],[[[0.,0.]]])
    with pytest.raises(NotImplementedError):ev.device_search.workspace(1,2,periods=(1.,0.))
    other='float64' if precision=='float32' else 'float32'
    with pytest.raises(ValueError,match='dtype/device'):Evaluator(geo,[Request((0,0))],precision=other,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision', ['float32','float64'])
@pytest.mark.parametrize('elements,queries',[(0,3),(1,0),(0,0)])
def test_empty_resident_geometry(device,precision,elements,queries):
    real=wp.float32 if precision=='float32' else wp.float64
    vertices=np.array([[[0.,0.],[1.,0.],[0.,1.]]]*elements,dtype=precision).reshape(elements,3,2)
    g=Geometry(wp.array(vertices,dtype=real,device=device),2)
    search,_=search_for(g,np.zeros((queries,2)),np.ones(queries))
    ev=Evaluator(g,[Request((0,0))],precision=precision,device=device,search=search)
    b=ev.prepare_device(wp.zeros(queries,dtype=ev.api.vec,device=device),wp.ones(queries,dtype=real,device=device),pair_capacity=0)
    b.launch();b.check();assert b.neighbors.check()==0
    np.testing.assert_array_equal(b.numpy(),0.)


@pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('precision,budget',TYPES)
def test_resident_search_graph_changes_membership(precision,budget):
    device='cuda:0';real=wp.float32 if precision=='float32' else wp.float64
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]],[[5.,0.],[7.,0.],[5.,2.]]],dtype=real,device=device),2)
    search,grid=search_for(geo,[[.2,.2]],[1.])
    ev=Evaluator(geo,[Request((0,0))],precision=precision,device=device,search=search)
    x=wp.array([[.2,.2,0.]],dtype=ev.api.vec,device=device);h=wp.ones(1,dtype=real,device=device)
    b=ev.prepare_device(x,h,pair_capacity=2);b.launch();expected=b.numpy().copy()
    with wp.ScopedCapture(device=device) as capture:
        b.update_device(x,h);b.launch()
    x.fill_(ev.api.vec(5.2,.2,0.));grid.update([[5.2,.2]],[1.]);wp.capture_launch(capture.graph)
    b.check();np.testing.assert_array_equal(b.pe.numpy()[:1],[1])
    np.testing.assert_allclose(b.numpy(),expected,atol=budget,rtol=budget)
    x.fill_(ev.api.vec(9.,9.,0.));grid.update([[9.,9.]],[1.]);wp.capture_launch(capture.graph)
    assert b.neighbors.check()==0
    np.testing.assert_array_equal(b.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_whole_element_coverage_and_stale_grid_rejection(device,precision,budget):
    real=wp.float32 if precision=='float32' else wp.float64
    # The query touches the remote corner, far outside any centroid stencil.
    g=Geometry(wp.array([[[0.,0.],[20.,0.],[0.,20.]]],dtype=real,device=device),2)
    search,grid=search_for(g,[[19.8,.1]],[1.])
    ev=Evaluator(g,[Request((0,0))],precision=precision,device=device,search=search)
    x=wp.array([[19.8,.1,0.]],dtype=ev.api.vec,device=device);h=wp.ones(1,dtype=real,device=device)
    b=ev.prepare_device(x,h,pair_capacity=1);b.launch();b.check()
    assert b.neighbors.check()==1 and b.numpy()[0,0]>0
    x.fill_(ev.api.vec(9.,9.,0.))
    b.update_device(x,h);b.launch()
    with pytest.raises(ValueError,match='particle grid'):b.check()
    assert np.isnan(b.numpy()).all()
    # Even matching sorted coordinates are insufficient with stale cell tables.
    grid.sortedPositions.fill_(real(9.))
    b.update_device(x,h);b.launch()
    with pytest.raises(ValueError,match='particle grid'):b.check()
    grid.update([[9.,9.]],[1.]);b.update_device(x,h);b.launch();b.check()
    assert b.neighbors.check()==1
    # A changed grid frame invalidates precomputed element-cell tasks.
    grid.qMin.fill_(real(-31.))
    b.update_device(x,h);b.launch()
    with pytest.raises(ValueError,match='particle grid'):b.check()
    assert np.isnan(b.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_hash_capacity_and_metadata_guards(device,precision,budget):
    real=wp.float32 if precision=='float32' else wp.float64
    g=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    grid=ParticleHashFixture([[.2,.2]],[1.],precision=precision,device=device)
    with pytest.raises(ValueError,match='requires search='):Evaluator(g,[Request((0,0))],precision=precision,device=device)
    s=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=1,device=device)
    with pytest.raises(OverflowError,match='cell task capacity'):s.check()
    grid.width.fill_(real(0.))
    s=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=100,device=device)
    with pytest.raises(ValueError):s.check()
