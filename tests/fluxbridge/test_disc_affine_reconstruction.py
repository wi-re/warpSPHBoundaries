"""Physical affine disc reconstruction, its dual load and work balance."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import AffineResistanceMaterial,pullback_gradient
from warpSPHBoundaries.validation.disc_gradient import disc_mass
from warpSPHBoundaries.validation.disc_weighted import first_weights,higher_first_weights,second_weights


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_disc_affine_reconstruction_and_physical_pullback(device,precision,budget,kernel,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda x:wp.array(x,dtype=real,device=device)
    center=np.array([.125,-.0625],dtype=precision)
    offsets=SPACING*np.array([[15,8],[12,9],[16,-2],[3,2],[40,0]],dtype=precision)
    sites=center+offsets
    supports=np.full(len(sites),SUPPORT,dtype=precision)
    g,search,_,_,_,q,h=inputs([center],[RADIUS],sites,supports,precision,device)
    resistance=np.array([[1.5,.25],[.25,.75]],dtype=precision)
    skeleton=np.array([[.25,-.125],[.25,2.5],[-2.5,-.25]],dtype=precision)
    fluid=np.array([[.875,.125],[.75,1.],[.5,.625],[.25,-.125],[1.,.5]],dtype=precision)
    mass=np.array([1.,.75,1.25,.625,1.],dtype=precision)
    reconstruction=np.array([1.5,-.75],dtype=precision)
    slopes=fluid[:,:,None]*reconstruction[None,None,:]
    vel,m,L=arr(fluid),arr(mass),arr(slopes)
    model=AffineResistanceMaterial(g,arr(resistance[None,None]),arr(skeleton[None]),velocity_degree=1)
    evaluator=model.compile(kernel=kernel,precision=precision,device=device,search=search)
    b=evaluator.prepare_device(q,h,pair_capacity=len(q))
    stream=evaluator.prepare_streamed_device(q,h,query_capacity=2,pair_capacity=2)
    body=b.prepare_body_loads(wp.zeros(1,dtype=int,device=device),1)
    origin=center+np.array([.0625,.125],dtype=precision)
    origin_device=arr([origin])
    output=wp.empty_like(b.force)
    status=wp.zeros(1,dtype=int,device=device)

    @wp.kernel(module='unique',enable_backward=False)
    def adjoint(load:wp.array3d(dtype=real),out:wp.array2d(dtype=real),code:wp.array(dtype=int)):
        i=wp.tid()
        for j in range(2):
            out[i,j]=real(1.5)*load[i,j,0]-real(.75)*load[i,j,1]

    def pullback(load,out,code):
        wp.launch(adjoint,len(q),inputs=[load,out,code],device=device)

    def launch():
        b.apply_device(vel,m,L)
        stream.apply_device(vel,m,L)
        body.apply_device(origin_device)
        pullback_gradient(b,pullback,out=output,status=status)

    launch()
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        launch()
    b.check()
    stream.check()
    body.check()
    assert not status.numpy()[0] and not b.batch.work.capacity and not b.batch.pairs.capacity

    if kernel=='w2':
        M0=np.array([oracle(RADIUS/SUPPORT,np.linalg.norm(offset)/SUPPORT,192) for offset in offsets])
        M1=np.array([first_weights(center,RADIUS,p,SUPPORT,144)[0] for p in sites])
    else:
        M0=np.array([disc_mass(center,RADIUS,p,SUPPORT,192,kernel=kernel) for p in sites])
        M1=np.array([higher_first_weights(center,RADIUS,p,SUPPORT,144,kernel=kernel) for p in sites])
    M2=np.array([second_weights(center,RADIUS,p,SUPPORT,144,kernel=kernel) for p in sites])
    center_slip=fluid.astype(float)-skeleton[0]-offsets@skeleton[1:]
    relative=slopes.astype(float)-skeleton[1:].T[None]
    traction=center_slip@resistance.T
    derivative=np.einsum('ij,njk->nik',resistance,relative)
    cauchy=M0[:,None]*traction+np.einsum('nik,nk->ni',derivative,M1)
    first=M1[:,:,None]*traction[:,None,:]+M2@np.swapaxes(derivative,1,2)
    gradient=-np.swapaxes(first,1,2)*mass[:,None,None]
    reaction=(mass[:,None]*cauchy).sum(axis=0)
    weighted_reaction=mass[:,None,None]*(first+offsets[:,:,None]*cauchy[:,None,:])
    modal=weighted_reaction.sum(axis=0)
    power=mass*(M0*np.einsum('ni,ni->n',center_slip,traction)
                +2*np.einsum('ni,nik,nk->n',traction,relative,M1)
                +np.einsum('nia,nab,nib->n',relative,M2,derivative))
    exact_rhs=M0[:,None]*(fluid@resistance.T)-cauchy
    base_force=-mass[:,None]*cauchy
    exact_force=base_force+gradient@reconstruction
    for action in (b,stream):
        np.testing.assert_allclose(action.force.numpy(),base_force,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.gradient_load.numpy()/SUPPORT,gradient/SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.rhs.numpy(),exact_rhs,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.power.numpy(),power,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.reaction.numpy()[0],np.vstack((reaction,modal)),rtol=budget,atol=budget)
    arm=center-origin
    expected_torque=arm[0]*reaction[1]-arm[1]*reaction[0]+modal[0,1]-modal[1,0]
    np.testing.assert_allclose(body.torque.numpy()[0],expected_torque,rtol=budget,atol=budget*SUPPORT)
    np.testing.assert_allclose(output.numpy(),exact_force,rtol=budget,atol=budget)
    # Both physical load spaces do work. The caller's transpose retains
    # their sum against the provided fluid velocity.
    skeleton_work=np.sum(b.reaction.numpy()[0]*skeleton)
    fluid_work=np.sum(output.numpy()*fluid)
    np.testing.assert_allclose(-(skeleton_work+fluid_work),b.dissipation.numpy()[0],rtol=budget,atol=budget)

    changed=slopes.copy()
    changed[-1,0,0]=np.nan
    b.apply_device(vel,m,arr(changed))
    with pytest.raises(ValueError,match='finite velocity/gradient'):
        b.check()
    assert np.isnan(b.gradient_load.numpy()).all()
    launch()
    b.check()
