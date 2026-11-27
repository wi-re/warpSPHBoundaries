"""Compact A/b exports feed local response without expanded product packs."""
from functools import lru_cache
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial,local_response,monomials
from test_resident_search import DEVICES,TYPES,search_for,block
from test_material_defaults import fixture
from test_triangle_primals import material_oracle


@lru_cache(None)
def truth(precision,p,kernel,case,order):
    v,D,c,q,_,_=fixture(precision,p,False,case)
    result=[]
    for x in q:
        cols=[]
        for j in range(2):
            u=np.zeros(2);u[j]=1
            cols.append(-material_oracle(v.astype(float),D.astype(float),np.zeros_like(c,dtype=float),x.astype(float),u,np.zeros((2,2)),1.,kernel,order,rd=3,vd=p)[0])
        forcing=material_oracle(v.astype(float),D.astype(float),c.astype(float),x.astype(float),np.zeros(2),np.zeros((2,2)),1.,kernel,order,rd=3,vd=p)[0]
        result.append((np.stack(cols,axis=-1),forcing))
    return result


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('p',[0,3])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_compact_integrals_response_updates_and_graphs(device,precision,budget,p,kernel,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    case='small' if kernel=='cubic' else 'rotated'
    v,D,c,q,_,_=fixture(precision,p,False,case)
    q=np.vstack((q,[[9,9]])).astype(precision)
    g=Geometry(wp.array(v[None],dtype=real,device=device),2);search,grid=search_for(g,q,np.ones(3,dtype=precision))
    dw=wp.array(D[None],dtype=real,device=device);cw=wp.array(c[None],dtype=real,device=device)
    cls=ResistanceMaterial if p==0 else AffineResistanceMaterial
    source=cls(g,dw,cw,resistance_degree=3,velocity_degree=p)
    owner=source.compile(kernel=kernel,precision=precision,device=device,search=search)
    qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(3,dtype=real,device=device)
    batch=owner.prepare_integrals_device(qw,h,pair_capacity=5)
    assert len(batch.owner.alphas)==len(monomials(2,3+p))
    assert batch.batch.pairs.shape==(5,6)
    assert not hasattr(batch,'reaction') and not hasattr(batch,'power')
    batch.launch();batch.check()
    expected=truth(precision,p,kernel,case,384);low=truth(precision,p,kernel,case,256)
    for lo,hi in zip(low,expected):
        for a,b in zip(lo,hi):assert np.max(abs(a-b)/(1+abs(b)))<1e-10
    for actual,index in ((batch.resistance.numpy(),0),(batch.forcing.numpy(),1)):
        ref=np.stack([x[index] for x in expected])
        assert np.max(abs(actual[:2]-ref)/(1+abs(ref)))<=budget
        np.testing.assert_array_equal(actual[2],0)
    np.testing.assert_array_equal(batch.batch.pairs.numpy()[2:],0)
    addresses=[a.ptr for a in (batch.values,batch.batch.moments,batch.batch.work,batch.batch.pairs)]
    velocity=wp.full((3,2),.2,dtype=real,device=device);out=wp.empty_like(velocity)
    matrices=wp.empty((3,2,2),dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device);dt=wp.full(1,.1,dtype=real,device=device)
    def run():
        batch.launch()
        local_response(batch.resistance,velocity,batch.forcing,dt,out=(out,matrices),status=status,precision=precision,device=device)
    run()
    actual=out.numpy().copy();Ds=batch.resistance.numpy();bs=batch.forcing.numpy()
    ref=np.stack([np.linalg.solve(np.eye(2)+float(np.array(.1,dtype=precision))*A,np.full(2,.2,dtype=precision)+float(np.array(.1,dtype=precision))*b) for A,b in zip(Ds,bs)])
    assert np.max(abs(actual-ref)/(1+abs(ref)))<=budget
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:run()
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(capture.graph)
    else:
        with monkeypatch.context() as patch:block(patch,device,True);run()
    batch.check();np.testing.assert_array_equal(out.numpy(),actual)
    zero=wp.zeros_like(cw)
    owner.update_device(dw,zero)
    with pytest.raises(ValueError,match='stale'):batch.check()
    with monkeypatch.context() as patch:block(patch,device,True);run()
    batch.check();np.testing.assert_array_equal(batch.forcing.numpy(),0)
    assert addresses==[a.ptr for a in (batch.values,batch.batch.moments,batch.batch.work,batch.batch.pairs)]
    bad=wp.full_like(dw,wp.nan);owner.update_device(bad,zero);batch.launch()
    with pytest.raises(ValueError):batch.check()
    assert np.isnan(batch.values.numpy()).all()
    owner.update_device(dw,cw);batch.launch();batch.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_integrals_units_borrowed_adjacency_and_explicit_expansion(device,precision,budget,kernel):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,c,q,u,L=fixture(precision,3,False,'small')
    expected=truth(precision,3,kernel,'small',384)
    for scale,expanded in ((.25,False),(4.,True)):
        vertices=(v*np.array(scale,dtype=precision)).astype(precision)
        queries=(q*np.array(scale,dtype=precision)).astype(precision)
        g=Geometry(wp.array(vertices[None],dtype=real,device=device),2)
        search,grid=search_for(g,queries,np.full(2,scale,dtype=precision))
        owner=ResistanceMaterial(g,wp.array(D[None],dtype=real,device=device),wp.array(c[None],dtype=real,device=device),
            resistance_degree=3,velocity_degree=3,precompute=expanded).compile(kernel=kernel,precision=precision,device=device,search=search)
        physical=owner.prepare_device(wp.array(np.pad(queries,((0,0),(0,1))),dtype=vec,device=device),wp.full(2,scale,dtype=real,device=device),pair_capacity=3)
        integrals=physical.prepare_integrals_device()
        assert integrals.batch.neighbors is physical.batch.neighbors
        integrals.launch();integrals.check()
        for actual,index in ((integrals.resistance.numpy(),0),(integrals.forcing.numpy(),1)):
            ref=np.stack([x[index] for x in expected])
            assert np.max(abs(actual-ref)/(1+abs(ref)))<=budget


@lru_cache(None)
def clipped_integral_reference(precision,kernel,case,order):
    from test_material_defaults import physical_reference
    v,q,D,c,_,_,h,_=physical_reference(precision,False,order,case,kernel)
    vf=v.astype(float)/float(h);qf=q.astype(float)/float(h)
    zero=np.zeros((2,2));controls=np.zeros_like(c[0],dtype=float)
    A=np.stack([-material_oracle(vf,D[0].astype(float),controls,qf,np.eye(2)[j],zero,1.,kernel,order)[0] for j in range(2)],axis=-1)
    b=material_oracle(vf,D[0].astype(float),c[0].astype(float),qf,np.zeros(2),zero,1.,kernel,order)[0]
    return A,b


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('case',['thin_clipped','thin_exterior'])
def test_clipped_exterior_compact_integrals(device,precision,budget,kernel,case,record_property):
    """A/b's degree-six producer must pass its own clipped/exterior oracles."""
    from test_material_defaults import physical_reference
    low,high=(720,1024) if kernel=='cubic' else (360,512)
    v,q,D,c,_,_,h,_=physical_reference(precision,False,high,case,kernel)
    truth=clipped_integral_reference(precision,kernel,case,high)
    coarse=clipped_integral_reference(precision,kernel,case,low)
    for a,z in zip(coarse,truth):assert np.max(abs(a-z)/(1+abs(z)))<1e-11
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array(v[None],dtype=real,device=device),2);search,_=search_for(g,[q],[h])
    owner=ResistanceMaterial(g,wp.array(D,dtype=real,device=device),wp.array(c,dtype=real,device=device),resistance_degree=3,velocity_degree=3).compile(kernel=kernel,precision=precision,device=device,search=search)
    batch=owner.prepare_integrals_device(wp.array([[*q,0]],dtype=vec,device=device),wp.full(1,float(h),dtype=real,device=device),pair_capacity=3)
    batch.launch();batch.check()
    for name,actual,z in zip(('A','b'),(batch.resistance.numpy()[0],batch.forcing.numpy()[0]),truth):
        error=float(np.max(abs(actual-z)/(1+abs(z))))
        record_property(name+'_error',error)
        assert error<=budget
