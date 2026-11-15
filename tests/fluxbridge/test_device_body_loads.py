"""Independent body-load reductions and complete affine physical balance."""
from math import fsum
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHBoundaries.fluxbridge.material import MaterialBatch
from warpSPHBoundaries.fluxbridge._device_fields import lattice
from test_resident_search import DEVICES,TYPES,block
from test_device_pullback import fixture


def synthetic(device,precision,e,degree,bodies=7,torque=True):
    real=getattr(wp,precision);rng=np.random.default_rng(4801)
    origin=rng.uniform(-2,2,(e,1,2)).astype(precision)
    v=origin+np.array([[[0.,0.],[1.,.25],[.125,1.]]],dtype=precision)
    g=Geometry(wp.array(v,dtype=real,device=device),2)
    R=rng.uniform(-1,1,(e,len(lattice(degree)),2)).astype(precision)
    ids=(np.arange(e)*13%max(1,bodies)).astype(np.int32)
    C=rng.uniform(-1,1,(bodies,2)).astype(precision)
    b=SimpleNamespace(material=SimpleNamespace(geometry=g,provenance={'velocity_degree':degree}),
        reaction=wp.array(R,dtype=real,device=device),action_status=wp.zeros(1,dtype=int,device=device),action_launched=True,check=lambda:None)
    # This isolated reduction fixture supplies current reactions directly; the
    # complete-action tests below exercise real material dependency generations.
    b.refresh_action_status=lambda out:wp.copy(out,b.action_status)
    indices=wp.array(ids,dtype=int,device=device)
    plan=MaterialBatch.prepare_body_loads(b,indices,bodies,torque=torque)
    centers=wp.array(C,dtype=real,device=device)
    return plan,b,indices,centers,(v,R,ids,C)


def reference(v,R,ids,C,degree):
    force=np.zeros_like(C,dtype=float);torque=np.zeros(len(C))
    bary=np.array(lattice(degree),dtype=float)/degree if degree else np.array([[1.,0.,0.]])
    positions=np.einsum('av,evj->eaj',bary,v.astype(float))
    for body in range(len(C)):
        selected=ids==body
        for j in range(2):force[body,j]=fsum(float(x) for x in R[selected,:,j].ravel())
        r=positions[selected]-C[body].astype(float)
        torque[body]=fsum(float(x) for x in (r[...,0]*R[selected,:,1]-r[...,1]*R[selected,:,0]).ravel())
    return force,torque


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,1,2,3])
@pytest.mark.parametrize('e',[0,1,129,17001])
def test_hierarchy_against_independent_fsum(device,precision,budget,degree,e,monkeypatch):
    device=wp.get_device(device);p,b,ids,C,data=synthetic(device,precision,e,degree,torque=degree>0)
    def apply():return p.apply_device(C if degree else None)
    apply();p.check();F,T=reference(*data,degree)
    np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
    if degree:np.testing.assert_allclose(p.torque.numpy(),T,atol=budget,rtol=budget)
    else:assert p.torque is None
    # Every live partial is consumed by the next level, with two reused owners.
    assert len(p.work)<=2
    assert p.workspace_bytes<=2*max(1,e)*p.channels*wp.types.type_size_in_bytes(p.real)
    retained=[p.force,p.status,p.element_body,*p.work]+([p.torque] if degree else [])
    pointers=[a.ptr for a in retained];expected=[a.numpy().copy() for a in (p.force,)+((p.torque,) if degree else ())]
    for a in p.work:a.fill_(wp.nan)
    with monkeypatch.context() as patch:block(patch,device,True);apply()
    assert pointers==[a.ptr for a in retained]
    for a,target in zip((p.force,)+((p.torque,) if degree else ()),expected):np.testing.assert_array_equal(a.numpy(),target)
    # Ownership is an explicit snapshot; changed IDs rebuild the same buffers.
    ids.zero_()
    with monkeypatch.context() as patch:block(patch,device,True);p.update_device(ids);apply()
    data=list(data);data[2]=np.zeros(e,dtype=int);F,T=reference(*data,degree)
    np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
    if degree:np.testing.assert_allclose(p.torque.numpy(),T,atol=budget,rtol=budget)
    np.testing.assert_array_equal(p.force.numpy()[1:],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_complete_affine_area_force_and_torque(device,precision,budget,monkeypatch):
    device=wp.get_device(device);b,u,mass,L,out,s,action,transpose,data=fixture(device,precision)
    action();q,D,c,vertices=data;real=getattr(wp,precision)
    ids=wp.array([0],dtype=int,device=device);centers=wp.array([[.7,-.4],[3.,2.]],dtype=real,device=device)
    p=b.prepare_body_loads(ids,2);p.apply_device(centers);p.check()
    from warpSPHBoundaries.validation.affine_loads import area_oracle
    refs=[area_oracle(qi,ui,Li,mi,D,c[0]) for qi,ui,Li,mi in zip(q,u.numpy(),L.numpy(),mass.numpy())]
    R=sum(r['reaction'] for r in refs);r=vertices[0]-centers.numpy()[0]
    expected_F=R.sum(0);expected_T=np.sum(r[:,0]*R[:,1]-r[:,1]*R[:,0])
    np.testing.assert_allclose(p.force.numpy()[0],expected_F,atol=budget,rtol=budget)
    np.testing.assert_allclose(p.torque.numpy()[0],expected_T,atol=budget,rtol=budget)
    np.testing.assert_array_equal(p.force.numpy()[1],0.);np.testing.assert_array_equal(p.torque.numpy()[1],0.)
    np.testing.assert_allclose(out.numpy().sum(0)+p.force.numpy().sum(0),0.,atol=budget)
    def cross(x,f):return x[...,0]*f[...,1]-x[...,1]*f[...,0]
    np.testing.assert_allclose(cross(q,out.numpy()).sum()+p.torque.numpy().sum()+cross(centers.numpy(),p.force.numpy()).sum(),0.,atol=budget)
    # Changing the torque origin changes torque by -delta x force, without
    # moving geometry or changing the physical material action.
    before=p.torque.numpy().copy();delta=np.array([.125,-.25],dtype=precision)
    centers.assign(centers.numpy()+delta)
    with monkeypatch.context() as patch:block(patch,device,True);p.apply_device(centers)
    np.testing.assert_allclose(p.torque.numpy(),before-cross(delta,p.force.numpy()),atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_guards_recovery_graph_and_metadata(device,precision,budget,monkeypatch):
    device=wp.get_device(device);p,b,ids,C,data=synthetic(device,precision,257,3)
    p.apply_device(C);original=p.force.numpy().copy();original_T=p.torque.numpy().copy()
    for bad in (-1,7):
        ids.fill_(bad)
        with monkeypatch.context() as patch:block(patch,device,True);p.update_device(ids);p.apply_device(C)
        with pytest.raises(ValueError,match='body rows'):p.check()
        assert p.status.numpy()[0]==5;assert np.isnan(p.force.numpy()).all();assert np.isnan(p.torque.numpy()).all()
        ids.assign(data[2]);p.update_device(ids);p.apply_device(C);p.check()
        np.testing.assert_array_equal(p.force.numpy(),original)
    for target in (C,b.reaction):
        old=target.numpy().copy();target.fill_(wp.nan)
        with monkeypatch.context() as patch:block(patch,device,True);p.apply_device(C)
        assert p.status.numpy()[0]==5;assert np.isnan(p.force.numpy()).all();assert np.isnan(p.torque.numpy()).all()
        target.assign(old);p.apply_device(C);p.check();np.testing.assert_array_equal(p.force.numpy(),original)
    b.action_status.fill_(4);b.reaction.fill_(wp.nan);p.apply_device(C)
    assert p.status.numpy()[0]==4;assert np.isnan(p.force.numpy()).all()
    b.action_status.zero_();b.reaction.assign(data[1]);p.apply_device(C)
    np.testing.assert_array_equal(p.force.numpy(),original)
    with pytest.raises(ValueError,match='overlap'):p.apply_device(p.force)
    bad=wp.empty(C.shape,dtype=wp.float64 if precision=='float32' else wp.float32,device=device)
    with pytest.raises(ValueError,match='body centers'):p.apply_device(bad)
    np.testing.assert_array_equal(p.torque.numpy(),original_T)
    b.action_launched=False
    with pytest.raises(RuntimeError,match='apply'):p.apply_device(C)
    b.action_launched=True
    if device.is_cuda:
        def action():p.update_device(ids);p.apply_device(C)
        with wp.ScopedCapture(device=device) as capture:action()
        ids.fill_(-1);wp.capture_launch(capture.graph);assert p.status.numpy()[0]==5
        ids.assign(data[2]);C.zero_();wp.capture_launch(capture.graph);p.check()
        F,T=reference(data[0],data[1],data[2],np.zeros_like(data[3]),3)
        np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
        np.testing.assert_allclose(p.torque.numpy(),T,atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_p0_torque_rejected_before_allocation_and_zero_bodies(device,precision,budget,monkeypatch):
    device=wp.get_device(device);p,b,ids,C,_=synthetic(device,precision,0,0,bodies=0,torque=False)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        with pytest.raises(NotImplementedError,match='P0'):MaterialBatch.prepare_body_loads(b,ids,0)
        p.apply_device()
    assert p.force.shape==(0,2);p.check()
    p,b,ids,C,_=synthetic(device,precision,129,1,bodies=0)
    p.apply_device(C)
    with pytest.raises(ValueError,match='body rows'):p.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_nonrepresentable_reduction_and_concentrated_cancellation(device,precision,budget):
    p,b,ids,C,data=synthetic(device,precision,65537,1,bodies=1)
    # Each bounded sum must preserve small contributions among large cancelling
    # terms, and deterministic hierarchy must agree with an independent fsum.
    R=np.ones_like(data[1]);R.reshape(-1)[::4]=1e6;R.reshape(-1)[2::4]=-1e6
    b.reaction.assign(R);p.apply_device(C);p.check()
    F,T=reference(data[0],R,data[2],data[3],1)
    np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
    np.testing.assert_allclose(p.torque.numpy(),T,atol=budget,rtol=budget)
    b.reaction.fill_(np.finfo(precision).max);p.apply_device(C)
    assert p.status.numpy()[0]==6;assert np.isnan(p.force.numpy()).all();assert np.isnan(p.torque.numpy()).all()
    b.reaction.zero_();p.apply_device(C);p.check();np.testing.assert_array_equal(p.force.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_preparation_many_empty_bodies_and_rigid_work(device,precision,budget,monkeypatch):
    device=wp.get_device(device);p,b,ids,C,data=synthetic(device,precision,129,3,bodies=4096)
    # Preparation processes only device ownership; exact integer schedules and
    # shape arithmetic remain host metadata. No physical host helper is used.
    with monkeypatch.context() as patch:
        block(patch,device)
        other=MaterialBatch.prepare_body_loads(b,ids,4096)
        other.apply_device(C)
    other.check();F,T=reference(*data,3)
    np.testing.assert_allclose(other.force.numpy(),F,rtol=budget,atol=budget)
    np.testing.assert_allclose(other.torque.numpy(),T,rtol=budget,atol=budget)
    v,R,owners,centers=data;bary=np.array(lattice(3))/3
    nodes=np.einsum('av,evj->eaj',bary,v.astype(float));r=nodes-centers[owners,None,:]
    velocity=np.array([.3,-.2]);omega=.7
    controls=velocity+omega*np.stack((-r[...,1],r[...,0]),-1)
    expected=np.sum(R*controls)
    actual=np.sum(other.force.numpy()*velocity)+omega*np.sum(other.torque.numpy())
    np.testing.assert_allclose(actual,expected,rtol=budget,atol=budget)
    # One body's overflowing load must gate even otherwise empty body rows.
    bad=np.zeros_like(R);bad[0]=np.finfo(precision).max;b.reaction.assign(bad)
    other.apply_device(C)
    assert other.status.numpy()[0]==6
    assert np.isnan(other.force.numpy()).all() and np.isnan(other.torque.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[1,2,3])
def test_force_only_drops_torque_storage_and_validates_updates(device,precision,budget,degree,monkeypatch):
    device=wp.get_device(device);p,b,ids,C,data=synthetic(device,precision,1025,degree,bodies=3,torque=False)
    p.apply_device();F,_=reference(*data,degree)
    np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
    assert p.torque is None and p.bary.capacity==0 and p.channels==2
    assert all(a.shape[1]==2 for a in p.work)
    old=p.force.numpy().copy()
    with pytest.raises(ValueError,match='force-only'):p.apply_device(C)
    wrong=wp.empty(ids.shape,dtype=wp.int64,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        with pytest.raises(ValueError,match='body rows'):p.update_device(wrong)
    np.testing.assert_array_equal(p.force.numpy(),old)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,1,3])
def test_framed_hierarchy_world_loads_and_pose_lifetime(device,precision,budget,degree,monkeypatch):
    device=wp.get_device(device);old,b,ids,C,data=synthetic(device,precision,17001,degree,torque=degree>0)
    real=getattr(wp,precision);v,R,body_ids,local_centers=data
    rotation=np.asarray([[0.,-1.],[1.,0.]],dtype=precision);origin=np.asarray([.5,-.25],dtype=precision)
    search=SimpleNamespace(framed=True,frame_center=wp.array(origin,dtype=real,device=device),
        frame_rotation=wp.array(rotation,dtype=real,device=device),generation=wp.zeros(1,dtype=wp.int64,device=device),
        status=wp.zeros(1,dtype=int,device=device))
    b.batch=SimpleNamespace(neighbors=SimpleNamespace(search=search))
    p=MaterialBatch.prepare_body_loads(b,ids,7,torque=degree>0)
    world_centers=(local_centers@rotation.T+origin).astype(precision)
    centers=wp.array(world_centers,dtype=real,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True);p.apply_device(centers if degree else None)
    p.check()
    world_vertices=v.astype(float)@rotation.astype(float).T+origin.astype(float)
    world_reactions=R.astype(float)@rotation.astype(float).T
    F,T=reference(world_vertices,world_reactions,body_ids,world_centers,degree)
    np.testing.assert_allclose(p.force.numpy(),F,atol=budget,rtol=budget)
    if degree:np.testing.assert_allclose(p.torque.numpy(),T,atol=budget,rtol=budget)
    assert p.workspace_bytes==old.workspace_bytes
    # A current material action cannot make a body reduction from the old pose
    # current; the body reduction retains its own frame generation.
    search.generation.fill_(1)
    with pytest.raises(ValueError,match='body loads'):p.check()
    p.apply_device(centers if degree else None);p.check()


@pytest.mark.parametrize('device',DEVICES)
def test_body_count_rejects_device_scalar_before_extraction(device,monkeypatch):
    torch=pytest.importorskip('torch');p,b,ids,C,data=synthetic(device,'float32',1,1)
    count=torch.tensor(7,device=device)
    def reject(*a,**k):raise AssertionError('body-count extraction')
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        for name in ['item','cpu','numpy','__index__','__int__','__bool__']:patch.setattr(torch.Tensor,name,reject)
        with pytest.raises(ValueError,match='static'):MaterialBatch.prepare_body_loads(b,ids,count)
