"""Affine physical skeleton controls and their dual disc load moments."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import DeviceSearch,ResistanceMaterial
from warpSPHBoundaries.validation.disc_gradient import disc_mass
from warpSPHBoundaries.validation.disc_weighted import first_weights,higher_first_weights,second_weights


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_rotating_disc_affine_skeleton_loads(device,precision,budget,kernel,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.0625],dtype=precision)
    frame=np.array([1.,-.5],dtype=precision)
    rotation=np.array([[.6,-.8],[.8,.6]],dtype=precision)
    stencils=np.array([[15,8],[12,9],[16,-2],[7,0],[40,0]],dtype=precision)
    local=center+SPACING*stencils
    world=(frame+local@rotation.T).astype(precision)
    supports=np.full(len(local),SUPPORT,dtype=precision)
    g,_,grid,_,_,q,h=inputs([center],[RADIUS],world,supports,precision,device)
    s=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                   cell_capacity=4096,device=device,frame=(arr(frame),arr(rotation)))
    status=wp.empty(1,dtype=int,device=device)
    s.local_queries_device(arr(world),out=q,status=status)
    assert not status.numpy()[0]
    local=q.numpy()[:,:2].astype(float)
    D=np.array([[1.5,.25],[.25,.75]],dtype=precision)
    controls=np.array([[[.25,-.125],[0.,2.5],[-2.5,0.]]],dtype=precision)
    fluid=np.array([[.875,.125],[.75,1.],[.5,.625],[.25,-.125],[1.,.5]],dtype=precision)
    masses=np.array([1.,.75,1.25,.625,1.],dtype=precision)
    u,m=arr(fluid),arr(masses)
    matrix=arr(D.reshape(1,1,2,2))
    model=ResistanceMaterial(g,matrix,arr(controls),velocity_degree=1)
    ev=model.compile(kernel=kernel,precision=precision,device=device,search=s)
    b=ev.prepare_device(q,h,pair_capacity=len(local))
    stream=ev.prepare_streamed_device(q,h,query_capacity=2,pair_capacity=2)
    compact=ev.prepare_integrals_device(q,h,pair_capacity=len(local))
    borrowed=b.prepare_integrals_device()
    ids=wp.zeros(1,dtype=int,device=device)
    body=b.prepare_body_loads(ids,1)
    streamed_body=stream.prepare_body_loads(ids,1)
    torque_center=(frame+rotation@(center+np.array([.0625,.125],dtype=precision))).astype(precision)
    origins=arr([torque_center])
    assert b.reaction.shape==(1,3,2) and not b.batch.work.capacity and not b.batch.pairs.capacity

    def launch():
        b.apply_device(u,m)
        stream.apply_device(u,m)
        body.apply_device(origins)
        streamed_body.apply_device(origins)
        compact.launch()
        borrowed.launch()

    def compare(c):
        translation=c[0,0].astype(float)
        U=c[0,1:].astype(float).T
        if kernel=='w2':
            M0=np.array([oracle(RADIUS/SUPPORT,np.linalg.norm(p-center)/SUPPORT,192) for p in local])
            M1=np.array([first_weights(center,RADIUS,p,SUPPORT,144)[0] for p in local])
        else:
            M0=np.array([disc_mass(center,RADIUS,p,SUPPORT,192,kernel=kernel) for p in local])
            M1=np.array([higher_first_weights(center,RADIUS,p,SUPPORT,144,kernel=kernel) for p in local])
        M2=np.array([second_weights(center,RADIUS,p,SUPPORT,144,kernel=kernel) for p in local])
        offset=local-center
        delta=fluid.astype(float)-translation-offset@U.T
        DU=D@U
        stress=delta@D.T
        force=masses[:,None]*(M0[:,None]*stress-M1@DU.T)
        dual=masses[:,None,None]*(M1[:,:,None]*stress[:,None,:]-M2@DU.T)+offset[:,:,None]*force[:,None,:]
        power=masses*(M0*np.einsum('ni,ni->n',delta,stress)
                      -2*np.einsum('ni,ni->n',stress,M1@U.T)
                      +np.einsum('nij,ji->n',M2,U.T@DU))
        result=np.vstack((force.sum(axis=0),dual.sum(axis=0)))
        exact_A=M0[:,None,None]*D
        exact_b=(M0[:,None]*translation+(M1+M0[:,None]*offset)@U.T)@D.T
        o=rotation.astype(float).T@(torque_center.astype(float)-frame)
        arm=center-o
        moment=arm[0]*result[0,1]-arm[1]*result[0,0]+result[1,1]-result[2,0]

        for action in (b,stream):
            action.check()
            np.testing.assert_allclose(action.force.numpy(),-force,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.power.numpy(),power,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.dissipation.numpy()[0],power.sum(),rtol=budget,atol=budget)
            np.testing.assert_allclose(action.reaction.numpy()[0],result,rtol=budget,atol=budget)
        for owner in (body,streamed_body):
            owner.check()
            np.testing.assert_allclose(owner.force.numpy()[0],rotation@result[0],rtol=budget,atol=budget)
            np.testing.assert_allclose(owner.torque.numpy()[0],moment,rtol=budget,atol=budget*SUPPORT)
        for values in (compact,borrowed):
            values.check()
            np.testing.assert_allclose(values.resistance.numpy(),exact_A,rtol=budget,atol=budget)
            np.testing.assert_allclose(values.forcing.numpy(),exact_b,rtol=budget,atol=budget)

    for factor in (1.,.75):
        c=controls*np.asarray(factor,dtype=precision)
        if factor!=1.:
            ev.update_device(matrix,arr(c))
            with pytest.raises(ValueError,match='stale'):
                b.check()
        launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            launch()
        compare(c)

    # A symmetric, fully enclosed support has zero net force and nonzero
    # rotational drag. The work identity uses the actual resolved torque.
    g,s,_,_,_,q,h=inputs([[0.,0.]],[RADIUS],[[0.,0.]],[SUPPORT],precision,device)
    rotating=ResistanceMaterial(g,matrix,arr(controls),velocity_degree=1).compile(
        kernel=kernel,precision=precision,device=device,search=s)
    b=rotating.prepare_device(q,h,pair_capacity=1)
    loads=b.prepare_body_loads(ids,1)
    b.apply_device(arr(controls[:,0]),arr([1.]))
    loads.apply_device(arr([[0.,0.]]))
    loads.check()
    np.testing.assert_array_equal(loads.force.numpy(),0.)
    torque=loads.torque.numpy()[0]
    centred=second_weights([0.,0.],RADIUS,[0.,0.],SUPPORT,192,kernel=kernel)[0,0]
    expected_torque=-2.5*centred*np.trace(D)
    np.testing.assert_allclose(torque,expected_torque,rtol=budget,atol=0.)
    np.testing.assert_allclose(b.power.numpy()[0],-2.5*torque,rtol=budget,atol=0.)
    assert torque<0.


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_small_disc_affine_skeleton_compact_source(device,precision,budget,kernel,oracle):
    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    radius=.375*SUPPORT
    points=center+SUPPORT*np.array([[.4375,.1875],[.8125,.3125],[0.,0.],[-1.5,.25]],dtype=precision)
    h=np.full(len(points),SUPPORT,dtype=precision)
    g,s,_,_,_,q,supports=inputs([center],[radius],points,h,precision,device)
    D=np.array([[1.5,.25],[.25,.75]],dtype=precision)
    controls=np.array([[.25,-.125],[0.,2.5],[-2.5,0.]],dtype=precision)
    model=ResistanceMaterial(g,arr(D.reshape(1,1,2,2)),arr(controls[None]),velocity_degree=1)
    ev=model.compile(kernel=kernel,precision=precision,device=device,search=s)
    compact=ev.prepare_integrals_device(q,supports,pair_capacity=len(q))
    compact.launch()
    compact.check()
    delta=points.astype(float)-center
    if kernel=='w2':
        mass=np.array([oracle(radius/SUPPORT,np.linalg.norm(x)/SUPPORT,224) for x in delta])
        first=np.array([first_weights(center,radius,p,SUPPORT,192)[0] for p in points])
    else:
        mass=np.array([disc_mass(center,radius,p,SUPPORT,224,kernel=kernel) for p in points])
        first=np.array([higher_first_weights(center,radius,p,SUPPORT,192,kernel=kernel) for p in points])
    expected=mass[:,None]*controls[0]+(first+mass[:,None]*delta)@controls[1:]
    np.testing.assert_allclose(compact.resistance.numpy(),mass[:,None,None]*D,rtol=budget,atol=budget)
    np.testing.assert_allclose(compact.forcing.numpy(),expected@D.T,rtol=budget,atol=budget)
    assert mass[0]>0 and mass[1]>0 and not compact.batch.pairs.capacity and not compact.batch.work.capacity

    # Work and traction contain second spatial moments and use their radius domain.
    values=ev.prepare_device(q,supports,pair_capacity=len(q))
    values.apply_device(arr(np.tile([.5,.625],(len(q),1))),arr(np.ones(len(q))))
    with pytest.raises(ValueError,match='second moments require radius/support'):
        values.check()
