"""Disc constant resistance, physical reactions and compact A/b."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import ResistanceMaterial
from warpSPHBoundaries.validation.disc_gradient import disc_mass
from warpSPHBoundaries.validation.disc_weighted import first_weights,higher_first_weights


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel,small',(('w2',False),('w4',False),('w6',False),('cubic',False),
                                        ('w4',True),('w6',True),('cubic',True)))
def test_disc_constant_resistance_force_work_and_integrals(device,precision,budget,kernel,small,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda values: wp.array(values,dtype=real,device=device)
    centers=np.array([[0.,0.],[.375,.0625]],dtype=precision)
    positions=np.array([[15,8],[12,9],[13,6],[16,-2],[3,0],[50,12]],dtype=precision)*SPACING
    radii=np.full(len(centers),RADIUS,dtype=precision)
    if small:
        radii[:]=np.array([.625,.375],dtype=precision)*SUPPORT
        positions[:4]=np.array([[10.,6.],[9.,7.],[13.,2.],[7.,3.]],dtype=precision)*(SUPPORT/16)
        positions[3]+=centers[1]
    supports=np.full(len(positions),SUPPORT,dtype=precision)
    g,search,_,_,_,q,h=inputs(centers,radii,positions,supports,precision,device)
    resistance=np.array([[[1.5,.25],[.25,.75]],[[.75,-.125],[-.125,1.25]]],dtype=precision)
    skeleton=np.array([[.25,-.125],[-.125,.375]],dtype=precision)
    velocity=np.array([[.875,.125],[.75,1.],[.5,.625],[1.25,.375],skeleton[0],[.75,1.]],dtype=precision)
    masses=np.array([1.,.75,1.25,.625,.5,1.],dtype=precision)
    u,m=arr(velocity),arr(masses)
    material=ResistanceMaterial(g,arr(resistance[:,None,:,:]),arr(skeleton[:,None,:]),velocity_degree=0)
    ev=material.compile(kernel=kernel,precision=precision,device=device,search=search)
    batch=ev.prepare_device(q,h,pair_capacity=2*len(q))
    stream=ev.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6)
    integrals=ev.prepare_integrals_device(q,h,pair_capacity=2*len(q))
    borrowed=batch.prepare_integrals_device()
    ids=wp.array([0,1],dtype=int,device=device)
    reaction_centers=np.array([[-.0625,.125],[.3125,.125]],dtype=precision)
    body_centers=arr(reaction_centers)
    body=batch.prepare_body_loads(ids,2)
    stream_body=stream.prepare_body_loads(ids,2)
    assert not batch.batch.pairs.capacity and not batch.batch.work.capacity and batch.batch.neighbors.build_reverse
    assert not integrals.batch.neighbors.build_reverse

    if kernel=='w2':
        weights=np.array([[oracle(RADIUS/SUPPORT,np.linalg.norm(x.astype(float)-c)/SUPPORT,192)
                           for c in centers] for x in positions])
        first=np.array([[first_weights(c,RADIUS,p,SUPPORT)[0] for c in centers] for p in positions])
    else:
        weights=np.array([[disc_mass(c,r,p,SUPPORT,192,kernel=kernel)
                           for c,r in zip(centers,radii)] for p in positions])
        first=np.array([[higher_first_weights(c,r,p,SUPPORT,192,kernel=kernel)
                         for c,r in zip(centers,radii)] for p in positions])
    slip=velocity.astype(float)[:,None,:]-skeleton[None,:,:]
    lever=first+(positions[:,None,:]-reaction_centers[None,:,:])*weights[:,:,None]

    def compare(tensor):
        action = np.einsum('eij,nej->nei',tensor,slip)
        reaction = (masses[:,None]*weights)[:,:,None]*action
        expected_force=-reaction.sum(axis=1)
        expected_power=np.sum(reaction*slip,axis=(1,2))
        expected_A=np.einsum('ne,eab->nab',weights,tensor)
        expected_b=np.einsum('ne,eab,eb->na',weights,tensor,skeleton)
        batch.check()
        stream.check()
        torque=(lever[:,:,0]*action[:,:,1]-lever[:,:,1]*action[:,:,0])*masses[:,None]
        if small:
            assert np.all(abs(torque.sum(axis=0))>budget*SUPPORT)
        for bload in (body,stream_body):
            bload.check()
            np.testing.assert_allclose(bload.force.numpy(),reaction.sum(axis=0),rtol=budget,atol=budget)
            np.testing.assert_allclose(bload.torque.numpy(),torque.sum(axis=0),rtol=budget,atol=budget*SUPPORT)
        for result in (batch,stream):
            np.testing.assert_allclose(result.force.numpy(),expected_force,rtol=budget,atol=budget)
            np.testing.assert_allclose(result.power.numpy(),expected_power,rtol=budget,atol=budget)
            np.testing.assert_allclose(result.reaction.numpy()[:,0,:],reaction.sum(axis=0),rtol=budget,atol=budget)
            np.testing.assert_allclose(result.dissipation.numpy()[0],expected_power.sum(),rtol=budget,atol=budget)
            np.testing.assert_allclose(result.force.numpy().sum(axis=0)+result.reaction.numpy().sum(axis=(0,1)),
                                       [0.,0.],atol=budget*np.sum(abs(expected_force)),rtol=0.)
            np.testing.assert_array_equal(result.force.numpy()[4:],0.)
            np.testing.assert_array_equal(result.power.numpy()[4:],0.)
        for values in (integrals,borrowed):
            values.check()
            np.testing.assert_allclose(values.resistance.numpy(),expected_A,rtol=budget,atol=budget)
            np.testing.assert_allclose(values.forcing.numpy(),expected_b,rtol=budget,atol=budget)

    batch.apply_device(u,m)
    stream.apply_device(u,m)
    integrals.launch()
    borrowed.launch()
    body.apply_device(body_centers,velocity=u,masses=m)
    stream_body.apply_device(body_centers,velocity=u,masses=m)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        batch.apply_device(u,m)
        stream.apply_device(u,m)
        integrals.launch()
        borrowed.launch()
        body.apply_device(body_centers,velocity=u,masses=m)
        stream_body.apply_device(body_centers,velocity=u,masses=m)
    compare(resistance)
    with pytest.raises(ValueError,match='overlap'):
        batch.apply_device(batch.force,m)
    bad=resistance.copy()
    bad[0,0,0]=-1.
    ev.update_device(arr(bad[:,None,:,:]),arr(skeleton[:,None,:]))
    batch.apply_device(u,m)
    assert np.isnan(batch.force.numpy()).all()
    ev.update_device(arr(2*resistance[:,None,:,:]),arr(skeleton[:,None,:]))
    batch.apply_device(u,m)
    stream.apply_device(u,m)
    integrals.launch()
    borrowed.launch()
    body.apply_device(body_centers,velocity=u,masses=m)
    stream_body.apply_device(body_centers,velocity=u,masses=m)
    compare(2*resistance)
