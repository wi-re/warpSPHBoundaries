"""Physical G^T load assembly: independent integrals/work/force/torque/lifetimes."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,AffineResistanceMaterial,pullback_gradient
from warpSPHBoundaries.validation.affine_loads import reconstruction,area_oracle
from test_resident_search import DEVICES,TYPES,search_for,block


def fixture(device,precision,empty=False):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=np.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=precision)
    q=np.array([[.25,.25],[.5,.25],[.25,.5]],dtype=precision)[:0 if empty else 3]
    g=Geometry(wp.array(vertices,dtype=real,device=device),2);search,_=search_for(g,q,np.ones(len(q),dtype=precision))
    D=np.array([[2.,.25],[.25,1.]],dtype=precision)
    controls=np.array([[[.1,-.2],[.3,.1],[-.1,.2]]],dtype=precision)
    material=AffineResistanceMaterial(g,wp.array([[D]],dtype=real,device=device),wp.array(controls,dtype=real,device=device),resistance_degree=0,velocity_degree=1)
    owner=material.compile(precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),wp.ones(len(q),dtype=real,device=device),pair_capacity=len(q))
    u=wp.array([[.3,-.2],[.4,.1],[-.2,.5]][:len(q)],dtype=real,device=device,ndim=2,shape=(len(q),2))
    mass=wp.full(len(q),.7,dtype=real,device=device);L=wp.empty((len(q),2,2),dtype=real,device=device)
    out=wp.empty_like(u);status=wp.empty(1,dtype=int,device=device);G=reconstruction(precision)
    def forward():
        if len(q):wp.launch(G.forward,L.shape,inputs=[u,L],device=device)
    def transpose(M,out,status):wp.launch(G.transpose,out.shape,inputs=[M,out,status],device=device)
    def action():forward();b.apply_device(u,mass,L);return pullback_gradient(b,transpose,out=out,status=status)
    return b,u,mass,L,out,status,action,transpose,(q,D,controls,vertices)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_independent_area_work_force_torque_and_reuse(device,precision,budget,monkeypatch):
    device=wp.get_device(device);b,u,mass,L,out,status,action,transpose,data=fixture(device,precision)
    assert action() is out;b.check();assert status.numpy()[0]==0
    q,D,c,vertices=data;uh=u.numpy();lh=L.numpy();mh=mass.numpy()
    refs=[area_oracle(qi,ui,Li,mi,D,c[0],96) for qi,ui,Li,mi in zip(q,uh,lh,mh)]
    refined=[area_oracle(qi,ui,Li,mi,D,c[0],128) for qi,ui,Li,mi in zip(q,uh,lh,mh)]
    for lo,hi in zip(refs,refined):
        for key in lo:np.testing.assert_allclose(lo[key],hi[key],rtol=1e-12,atol=1e-12)
    M=np.array([r['gradient_load'] for r in refined]);forces=np.array([r['force'] for r in refined]);reaction=sum(r['reaction'] for r in refined)
    expected=forces+np.array([[-4.,-4.],[4.,0.],[0.,4.]])@M.sum(0).T
    for actual,target in ((b.force.numpy(),forces),(b.gradient_load.numpy(),M),(b.reaction.numpy()[0],reaction),(out.numpy(),expected),
                          (b.power.numpy(),np.array([r['power'] for r in refined]))):
        np.testing.assert_allclose(actual,target,rtol=budget,atol=budget)
    np.testing.assert_allclose(out.numpy().sum(0)+b.reaction.numpy().sum((0,1)),0,atol=budget)
    np.testing.assert_allclose(np.sum(out.numpy()*uh)+np.sum(b.reaction.numpy()*c),-b.dissipation.numpy()[0],rtol=budget,atol=budget)
    def cross(x,f):return np.sum(x[...,0]*f[...,1]-x[...,1]*f[...,0])
    np.testing.assert_allclose(cross(q,out.numpy())+cross(vertices,b.reaction.numpy()),0,atol=budget)
    original=out.numpy().copy();pointers=[a.ptr for a in (out,status,b.force,b.gradient_load)]
    out.fill_(wp.nan)
    with monkeypatch.context() as patch:block(patch,device,True);assert action() is out
    np.testing.assert_array_equal(out.numpy(),original)
    assert pointers==[a.ptr for a in (out,status,b.force,b.gradient_load)]
    # Changed reconstruction input is observed, including graph replay.
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:action()
        u.fill_(.5);wp.capture_launch(capture.graph)
    else:u.fill_(.5);action()
    np.testing.assert_array_equal(L.numpy(),0.)
    np.testing.assert_allclose(np.sum(out.numpy()*.5)+np.sum(b.reaction.numpy()*c),-b.dissipation.numpy()[0],rtol=budget,atol=budget)
    assert not np.array_equal(out.numpy(),original)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_status_alias_metadata_failure_and_recovery(device,precision,budget,monkeypatch):
    device=wp.get_device(device);b,u,mass,L,out,status,action,transpose,_=fixture(device,precision)
    with pytest.raises(RuntimeError,match='apply'):pullback_gradient(b,transpose,out=out,status=status)
    action();expected=out.numpy().copy()
    with pytest.raises(ValueError,match='overlap'):pullback_gradient(b,transpose,out=b.force,status=status)
    with pytest.raises(ValueError,match='overlap'):pullback_gradient(b,transpose,out=out,status=b.action_status)
    wrong=wp.empty(out.shape,dtype=wp.float64 if precision=='float32' else wp.float32,device=device)
    with pytest.raises(ValueError,match='output'):pullback_gradient(b,transpose,out=wrong,status=status)
    np.testing.assert_array_equal(out.numpy(),expected)
    mass.fill_(-1.)
    with monkeypatch.context() as patch:block(patch,device,True);action()
    assert status.numpy()[0]==5;assert np.isnan(out.numpy()).all()
    mass.fill_(.7);action();np.testing.assert_array_equal(out.numpy(),expected)
    # A bad caller transpose or overflow must gate every particle, not just one.
    def bad(M,out,status):out.fill_(wp.inf)
    with monkeypatch.context() as patch:block(patch,device,True);pullback_gradient(b,bad,out=out,status=status)
    assert status.numpy()[0]==6;assert np.isnan(out.numpy()).all();assert b.action_status.numpy()[0]==0
    pullback_gradient(b,transpose,out=out,status=status);np.testing.assert_array_equal(out.numpy(),expected)
    b.gradient_load.fill_(wp.nan);pullback_gradient(b,transpose,out=out,status=status)
    assert status.numpy()[0]==5;assert np.isnan(out.numpy()).all()
    action();np.testing.assert_array_equal(out.numpy(),expected)
    b.action_status.fill_(4);b.gradient_load.fill_(wp.nan)
    pullback_gradient(b,transpose,out=out,status=status)
    assert status.numpy()[0]==4;assert np.isnan(out.numpy()).all()
    action();np.testing.assert_array_equal(out.numpy(),expected)
    maximum=np.finfo(precision).max
    b.force.fill_(maximum)
    def overflow(M,out,status):out.fill_(maximum)
    pullback_gradient(b,overflow,out=out,status=status)
    assert status.numpy()[0]==6;assert np.isnan(out.numpy()).all()
    action();np.testing.assert_array_equal(out.numpy(),expected)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:action()
        mass.fill_(-1.);wp.capture_launch(capture.graph)
        assert status.numpy()[0]==5;assert np.isnan(out.numpy()).all()
        mass.fill_(.7);wp.capture_launch(capture.graph)
        assert status.numpy()[0]==0;np.testing.assert_array_equal(out.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_empty(device,precision,budget,monkeypatch):
    b,u,mass,L,out,status,action,transpose,_=fixture(device,precision,True)
    action();assert status.numpy()[0]==0
    def forbidden(*args):raise AssertionError('empty callback')
    with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);pullback_gradient(b,forbidden,out=out,status=status)
    b.action_status.fill_(4);pullback_gradient(b,forbidden,out=out,status=status);assert status.numpy()[0]==4


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
def test_reconstruction_output_cannot_overwrite_material_owner(device,precision,budget,precompute,monkeypatch):
    from test_device_streaming import setup
    owner,q,h,grid,_=setup(device,precision,'affine',n=6,precompute=precompute)
    real=getattr(wp,precision);u=wp.full((6,2),.3,dtype=real,device=device);mass=wp.ones(6,dtype=real,device=device);L=wp.full((6,2,2),.1,dtype=real,device=device)
    status=wp.zeros(1,dtype=int,device=device);out=wp.empty_like(u)
    def zero(load,out,status):out.zero_()
    for b in (owner.prepare_device(q,h,pair_capacity=12),owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6)):
        b.apply_device(u,mass,L)
        controls=owner.material.controls.numpy().copy()
        bad=owner.material.controls.reshape((6,2))
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            with pytest.raises(ValueError,match='overlap'):pullback_gradient(b,zero,out=bad,status=status)
            with pytest.raises(ValueError,match='overlap'):pullback_gradient(b,zero,out=out,status=owner.material.status)
        np.testing.assert_array_equal(owner.material.controls.numpy(),controls)
