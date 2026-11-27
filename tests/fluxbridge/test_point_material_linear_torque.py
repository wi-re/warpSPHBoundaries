"""Distributed torque from varying resistance and a constant skeleton velocity."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import AffineResistanceMaterial, ResistanceMaterial
from test_direct_triangle_adoption import prepare
from test_device_materials import basis_values, lattice
from test_resident_search import DEVICES, TYPES, block


def controls_of_degree(vertex_controls,degree):
    values=np.asarray(lattice(degree),dtype=vertex_controls.dtype)/degree
    controls=np.einsum('ni,i...->n...',values,vertex_controls)
    # Introduce a genuinely higher-degree contribution with positive controls.
    for i,alpha in enumerate(lattice(degree)):
        if max(alpha)<degree:
            controls[i]*=1+(.2 if i%2==0 else -.1)
    return controls


def oracle(v,sites,radii,D,U,vel,mass,center,order,kernel,degree):
    from test_point_material_torque import split_distributed_load
    answer=np.zeros((len(sites),3))
    for qi,(x,h,u,m) in enumerate(zip(sites,radii,vel,mass)):
        controls=m*np.einsum('kij,j->ki',D,u-U[0])
        def traction(b,c):
            b,c=np.broadcast_arrays(b,c)
            bary=np.stack((1-b-c,b,c),axis=-1)
            return basis_values(bary,degree,'bernstein')@controls
        answer[qi]=split_distributed_load(v,x,h,traction,center,order,kernel)
    return answer


@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree',[1,2,3])
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('layout',['resident','stream'])
@pytest.mark.parametrize('thin',[False,True],ids=['regular','thin'])
def test_varying_resistance_distributed_torque(device,precision,budget,layout,thin,monkeypatch,kernel,degree):
    real=getattr(wp,precision)
    # A nonconstant positive tensor with off-diagonal controls. Test a
    # clipped edge, the interior, a near vertex, and a noninteracting site.
    v=np.array([[0.,0.],[.9,-.1],[.1,.73]],dtype=precision)
    sites=np.array([[-.13,.18],[.35,.25],[.86,-.22],[3.,0.]],dtype=precision)
    radii=np.array([.8,.68,.45,.5],dtype=precision)
    if thin:
        rotation=np.array([[.8,-.6],[.6,.8]],dtype=precision)
        v=np.array([[0.,0.],[.2,.03],[1.,0.]],dtype=precision)@rotation
        sites=np.array([[.4,.06],[.4,.01],[.8,-.02],[3.,0.]],dtype=precision)@rotation
        radii=np.array([1.,.25,.4,.5],dtype=precision)
    D=np.array([[[1.2,.25],[.25,.7]],[[.7,-.22],[-.22,2.2]],[[2.,.12],[.12,.2]]],dtype=precision)
    D=controls_of_degree(D,degree)
    U=np.array([[.2,-.3]],dtype=precision)
    vel=np.array([[.7,.3],[-.3,.5],[.8,-.4],[.2,0.]],dtype=precision)
    masses=np.array([1.4,.9,.75,1.],dtype=precision)
    centers=np.array([[.41,-.12],[-.2,.27]],dtype=precision)
    raw,grid,q,h=prepare(v[None],sites,radii,(),precision,device)
    ev=raw.evaluator
    tensor=wp.array(D[None],dtype=real,device=device)
    skeleton=wp.array(U[None],dtype=real,device=device)
    owner=ResistanceMaterial(ev.geometry,tensor,skeleton,resistance_degree=degree,velocity_degree=0,precompute=layout=='stream').compile(
        precision=precision,device=device,kernel=kernel,search=ev.device_search)
    if layout=='resident':batch=owner.prepare_device(q,h,pair_capacity=4)
    else:batch=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=3)
    ids=wp.zeros(1,dtype=int,device=device)
    centers_w=wp.array(centers,dtype=real,device=device)
    velocity=wp.array(vel,dtype=real,device=device)
    mass=wp.array(masses,dtype=real,device=device)
    force_only=batch.prepare_body_loads(ids,2,torque=False)
    body=batch.prepare_body_loads(ids,2)
    assert body.workspace_bytes==force_only.workspace_bytes
    def run():body.apply_device(centers_w,velocity=velocity,masses=mass)
    def check(idx):
        body.check()
        args=(v.astype(float),sites.astype(float),radii.astype(float),D.astype(float),U.astype(float),
              vel.astype(float),masses.astype(float),centers[idx].astype(float))
        pair=oracle(*args,96,kernel,degree)
        np.testing.assert_allclose(pair,oracle(*args,72,kernel,degree),rtol=budget/10,atol=budget/10)
        expected=pair.sum(axis=0)
        np.testing.assert_allclose(batch.force.numpy(),-pair[:,:2],rtol=budget,atol=budget)
        np.testing.assert_allclose(batch.reaction.numpy()[0,0],expected[:2],rtol=budget,atol=budget)
        np.testing.assert_allclose(batch.power.numpy(),np.einsum('qi,qi->q',vel-U[0],pair[:,:2]),
                                   rtol=budget,atol=budget)
        assert np.all(batch.power.numpy()>=0)
        np.testing.assert_allclose(np.r_[body.force.numpy()[idx],body.torque.numpy()[idx]],expected,
                                   rtol=budget,atol=budget)
        np.testing.assert_array_equal(body.force.numpy()[1-idx],0)
        np.testing.assert_array_equal(body.torque.numpy()[1-idx],0)
        return expected
    run()
    before=check(0)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:run()
        def replay():wp.capture_launch(capture.graph)
    else:replay=run
    D[[0,-1]]=D[[-1,0]]
    vel[0]=[.8,-.9]
    masses[1]=1.875
    tensor.assign(D[None])
    velocity.assign(vel)
    mass.assign(masses)
    owner.update_device(tensor,skeleton)
    ids.fill_(1)
    body.update_device(ids)
    with pytest.raises(ValueError):body.check()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        replay()
    after=check(1)
    assert abs(after[2]-before[2])>1e-3

    # Simultaneously translate both velocities and move the torque origin.
    vshift=np.array([.125,-.375],dtype=precision)
    arm_shift=np.array([.16,-.26],dtype=precision)
    centers[1]+=arm_shift
    U+=vshift
    vel+=vshift
    skeleton.assign(U[None])
    velocity.assign(vel)
    centers_w.assign(centers)
    owner.update_device(tensor,skeleton)
    replay()
    shifted=check(1)
    np.testing.assert_allclose(shifted[:2],after[:2],rtol=budget,atol=budget)
    expected_torque=after[2]-arm_shift[0]*after[1]+arm_shift[1]*after[0]
    np.testing.assert_allclose(shifted[2],expected_torque,rtol=budget,atol=budget)

    velocity.assign(np.broadcast_to(U,vel.shape).copy())
    replay()
    body.check()
    np.testing.assert_array_equal(batch.force.numpy(),0.)
    np.testing.assert_array_equal(batch.reaction.numpy(),0.)
    np.testing.assert_array_equal(batch.power.numpy(),0.)
    np.testing.assert_array_equal(body.torque.numpy(),0.)


@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree',[1,2,3])
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_varying_wall_and_corner_remain_dissipative(device,precision,budget,kernel,degree):
    from test_point_material_torque import split_distributed_load
    real=getattr(wp,precision)
    v=np.array([[0,0],[2,0],[0,2]],dtype=precision)
    q0=[[.7,-.98],[-.98*.6,-.98*.8],[-.95*.6,-.95*.8],
        [.7,-.82],[-.86*.6,-.86*.8]]
    sites=np.array(q0,dtype=precision)
    count=len(sites)
    D=np.array([1.,1.4,1.2],dtype=precision)
    D=controls_of_degree(D,degree)
    factors=D.astype(float)
    def traction(u,v):
        u,v=np.broadcast_arrays(u,v)
        value=basis_values(np.stack((1-u-v,u,v),axis=-1),degree,'bernstein')@factors
        return np.stack((value,value),axis=-1)
    raw,grid,q,h=prepare(v[None],sites,np.ones(count,dtype=precision),(),precision,device)
    ev=raw.evaluator
    boundary=wp.array([[[.25,-.5]]],dtype=real,device=device)
    owner=ResistanceMaterial(ev.geometry,wp.array((D[:,None,None]*np.eye(2))[None],dtype=real,device=device),
        boundary,resistance_degree=degree,velocity_degree=0,precompute=True).compile(
            precision=precision,device=device,kernel=kernel,search=ev.device_search)
    batch=owner.prepare_device(q,h,pair_capacity=count)
    compact=owner.prepare_integrals_device(q,h,pair_capacity=count)
    compact.launch()
    compact.check()
    body=batch.prepare_body_loads(wp.zeros(1,dtype=int,device=device),1)
    zeros=wp.zeros((1,2),dtype=real,device=device)
    velocity=wp.array(np.tile([1.25,.5],(count,1)),dtype=real,device=device)
    body.apply_device(zeros,velocity=velocity,masses=wp.ones(count,dtype=real,device=device))
    body.check()
    def reference(order):
        return np.stack([split_distributed_load(v,x.astype(float),1.,traction,[0.,0.],order,kernel) for x in sites])
    expected=reference(64)
    np.testing.assert_allclose(expected,reference(48),rtol=1e-8,atol=1e-24)
    assert np.all(batch.power.numpy()>0)
    small_budget=1e-4 if precision=='float32' else 1e-10
    np.testing.assert_allclose(batch.power.numpy(),2*expected[:,0],atol=0,rtol=small_budget)
    np.testing.assert_allclose(compact.resistance.numpy()[:,0,0],expected[:,0],atol=0,rtol=small_budget)
    np.testing.assert_allclose(compact.forcing.numpy(),expected[:,0,None]*np.array([.25,-.5]),
                               atol=0,rtol=small_budget)
    np.testing.assert_allclose(np.r_[body.force.numpy()[0],body.torque.numpy()[0]],expected.sum(axis=0),atol=0,rtol=small_budget)


@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree',[1,2,3])
@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_varying_framed_periodic_torque(device,precision,budget,kernel,degree):
    from test_device_frames import setup
    c=setup(device,precision,2,True,n=1,e=1)
    c.v[:]=[[[0.,0.],[.36,-.04],[.05,.38]]]
    c.geo.update_device(wp.array(c.v,dtype=c.real,device=device))
    c.search.rebuild_device()
    D=np.array([[[1.,.3],[.3,.6]],[[.85,-.15],[-.15,1.4]],[[1.25,0.],[0.,2.]]],dtype=precision)
    D=controls_of_degree(D,degree)
    U=np.array([[.15,-.25]],dtype=precision)
    owner=ResistanceMaterial(c.geo,wp.array(D[None],dtype=c.real,device=device),wp.array(U[None],dtype=c.real,device=device),
                             resistance_degree=degree,velocity_degree=0).compile(precision=precision,device=device,kernel=kernel,search=c.search)
    u=np.array([[.5,.625]],dtype=precision)
    velocity=wp.array(u,dtype=c.real,device=device)
    mass=wp.full(1,1.5,dtype=c.real,device=device)
    ids=wp.zeros(1,dtype=int,device=device)
    image=np.array([8.,-8.],dtype=precision)
    for step in range(2):
        if step:
            c.R[:]=[[0,-1],[1,0]]
            c.C+=np.array([.1,.05],dtype=precision)
            c.center.assign(c.C)
            c.rotation.assign(c.R)
            c.search.update_frame_device(c.center,c.rotation)
            with pytest.raises(ValueError):body.check()
        c.world[:]=np.array([[-.04,.1]],dtype=precision)@c.R.T+c.C+image
        c.x.assign(c.world)
        c.slots.update_device(c.x,c.hw)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status)
        if step:batch.update_device(c.queries,c.hw)
        else:
            batch=owner.prepare_device(c.queries,c.hw,pair_capacity=1)
            body=batch.prepare_body_loads(ids,1)
            stream=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=1,pair_capacity=1)
            streamed=stream.prepare_body_loads(ids,1)
        center=(c.C+np.array([-.32,.12],dtype=precision)@c.R.T).astype(precision)
        C=wp.array(center[None],dtype=c.real,device=device)
        body.apply_device(C,velocity=velocity,masses=mass)
        streamed.apply_device(C,velocity=velocity,masses=mass)
        body.check()
        streamed.check()
        R=c.R.astype(float)
        args=(c.v[0].astype(float)@R.T+c.C.astype(float),c.world.astype(float)-image,c.h.astype(float),
              R@D.astype(float)@R.T,U.astype(float)@R.T,u.astype(float)@R.T,np.array([1.5]),center.astype(float))
        expected=oracle(*args,96,kernel,degree).sum(axis=0)
        np.testing.assert_allclose(oracle(*args,72,kernel,degree).sum(axis=0),expected,atol=budget/10,rtol=budget/10)
        for loads in (body,streamed):
            np.testing.assert_allclose(np.r_[loads.force.numpy()[0],loads.torque.numpy()[0]],expected,atol=budget,rtol=budget)


def test_affine_rejects_constant_skeleton_test_basis_before_allocating(monkeypatch):
    with monkeypatch.context() as patch:
        block(patch,wp.get_device('cpu'),True)
        with pytest.raises(ValueError,match='test bases reproducing position'):
            AffineResistanceMaterial(None,None,None,resistance_degree=1,velocity_degree=0)
