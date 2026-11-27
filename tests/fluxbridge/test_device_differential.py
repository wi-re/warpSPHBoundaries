"""Frozen independent degree-nine kernel jets through shared device fields."""
from math import comb,prod
from pathlib import Path
import json
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,FieldEvaluator,differential,monomials
from warpSPHBoundaries.fluxbridge._device_differential import workspace_budget
from test_resident_search import DEVICES,TYPES,search_for,block

CASES={c['kernel']:c for c in json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases'] if c['dimension']==2 and len(c['requests'])==330}
JETS=((),(0,),(1,),(0,0),(0,1),(1,1))


def reference(kernel,coefficients,degree,shape,origin):
    case=CASES[kernel];moments={(tuple(r['alpha']),tuple(r['derivative'])):float(v) for r,v in zip(case['requests'],case['values'])}
    alphas=monomials(2,degree);q=np.array([.2,.2])-origin;weights=np.zeros((6,len(alphas)))
    for j,ds in enumerate(JETS):
        for a,(ax,ay) in enumerate(alphas):
            weights[j,a]=sum(comb(ax,bx)*comb(ay,by)*q[0]**(ax-bx)*q[1]**(ay-by)*moments[((bx,by),ds)] for bx in range(ax+1) for by in range(ay+1))
    values=weights@coefficients
    out=dict(interpolation=values[0].reshape(shape),gradient=values[1:3].T.reshape(shape+(2,)))
    h=np.stack((values[3],values[4],values[4],values[5]),axis=-1).reshape(shape+(2,2))
    out.update(hessian=h,laplacian=np.trace(h,axis1=-2,axis2=-1))
    if shape==(2,):out.update(divergence=out['gradient'][0,0]+out['gradient'][1,1],curl=out['gradient'][1,0]-out['gradient'][0,1])
    return out


def prepare(device,precision,degree,shape,kernel='w2',hessian=True,capacity=2):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    search,grid=search_for(g,[[.2,.2],[9.,9.]],[1.,1.])
    rng=np.random.default_rng(744);coeff=rng.normal(size=(len(monomials(2,degree)),prod(shape))).astype(precision)*.2
    cw=wp.array(coeff.reshape((1,len(coeff))+shape),dtype=real,device=device)
    field=PolynomialField(g,cw,degree=degree)
    owner=FieldEvaluator(field,differential=True,hessian=hessian,kernel=kernel,precision=precision,device=device,search=search)
    x=wp.array([[.2,.2,0.],[9.,9.,0.]],dtype=vec,device=device);h=wp.ones(2,dtype=real,device=device)
    batch=owner.prepare_device(x,h,pair_capacity=capacity)
    return field,owner,batch,coeff,x,h,grid


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree,shape',[(0,()),(1,(2,)),(3,(2,2)),(9,(2,))])
def test_union_differential_against_frozen_moments(device,precision,budget,kernel,degree,shape,monkeypatch):
    device=wp.get_device(device)
    field,owner,b,coeff,x,h,grid=prepare(device,precision,degree,shape,kernel)
    result=b.launch();b.check();expected=reference(kernel,coeff,degree,shape,field.origins.numpy()[0,:2])
    assert set(result)==set(expected)
    for key,out in result.items():
        assert out.shape==((2,)+shape if key=='hessian' else (2,)+np.shape(expected[key]))
        actual=out.numpy();assert np.max(abs(actual[0]-expected[key])/(1+abs(expected[key])))<=budget
        np.testing.assert_array_equal(actual[1],0.)
    before={k:v.numpy().copy() for k,v in result.items()};pointers={k:v.ptr for k,v in result.items()}
    with monkeypatch.context() as patch:block(patch,device,True);b.launch()
    assert pointers=={k:v.ptr for k,v in result.items()}
    for key,out in result.items():np.testing.assert_array_equal(out.numpy(),before[key])
    assert b.work_storage.capacity+b.moments_storage.capacity<=workspace_budget(device)
    if device.is_cuda:
        assert b.work.strides[0]==wp.types.type_size_in_bytes(b.work.dtype)
        assert b.moments.strides[0]==wp.types.type_size_in_bytes(b.moments.dtype)
    with monkeypatch.context() as patch:
        block(patch,device)
        replica=FieldEvaluator(field,differential=True,hessian=True,kernel=kernel,precision=precision,device=device,search=owner.evaluator.device_search)
        rebuilt=replica.prepare_device(x,h,pair_capacity=2);rebuilt.launch()
    for key,out in rebuilt.results.items():np.testing.assert_array_equal(out.numpy(),before[key])
    assert b.field_weights.capacity==0 and b.field_relative.capacity==0
    assert b.neighbors.sort is None and b.reverse.capacity==b.reverse_offsets.capacity==0
    from warpSPHBoundaries.fluxbridge.fields import FieldBatch
    with pytest.raises(ValueError,match='reverse CSR'):
        ordinary=FieldEvaluator(field,precision=precision,device=device,search=owner.evaluator.device_search)
        FieldBatch(ordinary,b.neighbors)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_bounded_workspace_updates_poisoning_graph_and_frontend(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    field,owner,b,coeff,x,h,grid=prepare(device,precision,3,(2,),capacity=131072)
    b.launch();b.check();expected={k:v.numpy().copy() for k,v in b.results.items()}
    assert b.work.shape[0]<b.count and b.work_storage.capacity+b.moments_storage.capacity<=workspace_budget(device)
    for array in [b.work_storage,b.moments_storage,b.pairs,*b.results.values()]:array.fill_(wp.nan)
    with monkeypatch.context() as patch:block(patch,device,True);b.launch()
    for key,out in b.results.items():np.testing.assert_array_equal(out.numpy(),expected[key])
    changed=wp.array((coeff*.5)[None],dtype=real,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True);owner.update_coefficients_device(changed);b.launch()
    for key,out in b.results.items():np.testing.assert_allclose(out.numpy(),expected[key]*.5,atol=budget,rtol=budget)
    bad=wp.full(changed.shape,wp.nan,dtype=real,device=device);owner.update_coefficients_device(bad);b.launch()
    with pytest.raises(ValueError):b.check()
    for out in b.results.values():assert np.isnan(out.numpy()).all()
    owner.update_coefficients_device(changed);b.launch();b.check();assert b.neighbors.status.numpy()[0]==0
    with pytest.raises(ValueError,match='transpose=True'):b.transpose_device(None,None,None)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:b.update_device(x,h);b.launch()
        grid.update([[9.,9.],[9.,9.]],[1.,1.]);x.fill_(owner.evaluator.api.vec(9.,9.,0.));wp.capture_launch(capture.graph);b.check()
        for out in b.results.values():np.testing.assert_array_equal(out.numpy(),0.)
    # The existing top-level function returns device tensors, with no host assembly.
    field2,o2,b2,c2,x2,h2,grid2=prepare(device,precision,1,(2,),hessian=False)
    result=differential(field2,x2,h2,pair_capacity=2,precision=precision,device=device,search=o2.evaluator.device_search)
    assert set(result)=={'interpolation','gradient','divergence','curl'}
    for key,out in result.items():assert isinstance(out,wp.array)
    ref=reference('w2',c2,1,(2,),field2.origins.numpy()[0,:2])
    for key,out in result.items():np.testing.assert_allclose(out.numpy()[0],ref[key],atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_empty_union_outputs(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    search,grid=search_for(g,np.empty((0,2),dtype=precision),np.empty(0,dtype=precision))
    field=PolynomialField(g,wp.ones((1,1,2),dtype=real,device=device),degree=0)
    owner=FieldEvaluator(field,differential=True,hessian=True,precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.empty(0,dtype=vec,device=device),wp.empty(0,dtype=real,device=device),pair_capacity=0)
    b.launch();b.check()
    assert b.work.capacity==0 and b.moments.capacity==0
    with monkeypatch.context() as patch:block(patch,device,True);outputs=b.launch()
    assert all(out.shape[0]==0 for out in outputs.values())


def interior_reference(coefficients,order,origin):
    # Independent smooth area quadrature: this small triangle is wholly inside
    # the regular radial interval, away from r=0 and the support boundary.
    nodes,w=np.polynomial.legendre.leggauss(order)
    a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij');wa,wb=np.meshgrid(w/2,w/2,indexing='ij')
    points=np.column_stack((a.ravel(),((1-a)*b).ravel()))*.125
    measure=(wa*wb*(1-a)*.125**2).ravel();r=points-.25;radius=np.linalg.norm(r,axis=1);u=r/radius[:,None]
    jet=np.zeros((len(points),6))
    for n,c in enumerate(np.array([1,0,-10,20,-15,4])*7/np.pi):
        jet[:,0]+=c*radius**n
        if n:
            jet[:,1:3]-=(n*c*radius**(n-1))[:,None]*u
            radial=n*c*radius**(n-2)
            jet[:,3]+=radial*(1+(n-2)*u[:,0]**2)
            jet[:,4]+=radial*(n-2)*u[:,0]*u[:,1]
            jet[:,5]+=radial*(1+(n-2)*u[:,1]**2)
    local=points-origin
    values=np.stack([local[:,0]**ax*local[:,1]**ay for ax,ay in monomials(2,9)],-1)@coefficients
    j=(jet*measure[:,None]).T@values;H=np.stack((j[3],j[4],j[4],j[5]),-1).reshape(2,2,2)
    return dict(interpolation=j[0],gradient=j[1:3].T,hessian=H,laplacian=j[3]+j[5],divergence=j[1,0]+j[2,1],curl=j[1,1]-j[2,0])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_contained_small_triangle(device,precision,budget):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array([[[0.,0.],[.125,0.],[0.,.125]]],dtype=real,device=device),2)
    search,grid=search_for(g,[[.25,.25]],[1.])
    coefficients=np.random.default_rng(728).normal(size=(55,2)).astype(precision)*.2
    field=PolynomialField(g,wp.array(coefficients[None],dtype=real,device=device),degree=9)
    owner=FieldEvaluator(field,differential=True,hessian=True,precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.array([[.25,.25,0.]],dtype=vec,device=device),wp.ones(1,dtype=real,device=device),pair_capacity=1)
    b.launch();b.check()
    # Derivative unions use the general Green path, including contained cells;
    # the existing value-only regular-interior shortcut is not selected here.
    high=interior_reference(coefficients,40,field.origins.numpy()[0,:2]);low=interior_reference(coefficients,24,field.origins.numpy()[0,:2])
    for key,out in b.results.items():
        assert np.max(abs(high[key]-low[key])/(1+abs(high[key])))<1e-12
        assert np.max(abs(out.numpy()[0]-high[key])/(1+abs(high[key])))<=budget
