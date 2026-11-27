"""Public quadratic skeleton moments for constant point resistance on discs."""

import numpy as np
import pytest

from test_disc_frontend import inputs
from test_disc_gradient import SUPPORT
from test_resident_search import DEVICES,TYPES
from warpSPHBoundaries.fluxbridge import Evaluator,Request
from warpSPHBoundaries.validation.disc_weighted import higher_spatial_weights


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
@pytest.mark.parametrize('degree',(4,5,6))
def test_disc_higher_material_weights(device,precision,budget,kernel,degree):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    request=tuple(Request((degree-j,j)) for j in range(degree+1))
    for ratio in (1.,4.,16.,.375):
        radius=ratio*SUPPORT
        gaps=np.r_[np.linspace(-.995,.995,89),-.501,-.5,-.499,.499,.5,.501]
        sites=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        sites=np.vstack((center,center+SUPPORT*np.array([ratio+1.125,0.],dtype=precision),sites))
        if ratio<1.:
            sites=sites[:2]
        supports=np.full(len(sites),SUPPORT,dtype=precision)
        if ratio==4.:
            supports[-1]*=.875
        g,s,_,_,_,q,h=inputs([center],[radius],sites,supports,precision,device)
        b=Evaluator(g,request,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        reference=np.array([higher_spatial_weights(center,radius,x,z,192,kernel=kernel,degree=degree) for x,z in zip(sites,supports)])
        scale=supports[:,None].astype(float)**degree
        np.testing.assert_allclose(b.numpy()/scale,reference/scale,rtol=budget,atol=budget)
        np.testing.assert_array_equal(b.numpy()[0,1::2] if degree%2==0 else b.numpy()[0],0.)
        np.testing.assert_array_equal(b.numpy()[1],0.)
        assert not b.work.capacity and not b.pairs.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
@pytest.mark.parametrize('affine',(False,True))
@pytest.mark.parametrize('degree',(2,3),ids=('quadratic','cubic_degree'))
def test_disc_polynomial_skeleton_physical_and_body_loads(device,precision,budget,kernel,affine,degree,monkeypatch):
    import warp as wp

    from test_resident_search import block
    from warpSPHBoundaries.fluxbridge import AffineResistanceMaterial,ResistanceMaterial
    from warpSPHBoundaries.validation.disc_material import quadratic_disc_material,quadratic_mesh_material

    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    radius=4.*SUPPORT
    normalized=np.array([[3.75,2.],[3.25,1.25],[4.,-.5],[3.,0.],[0.,0.],[8.,1.]],dtype=precision)
    sites=(center+SUPPORT*normalized).astype(precision)
    supports=np.full(len(sites),SUPPORT,dtype=precision)
    supports[2]*=.875
    g,s,_,_,_,q,h=inputs([center],[radius],sites,supports,precision,device)
    D=np.array([[1.5,.25],[.25,.875]],dtype=precision)
    coefficients=np.array([[.25,-.125],[-.75,1.25],[1.5,-.75],[2.,-2.5],[.875,2.],[-3.,1.5]],dtype=precision)
    if degree==3:
        cubic=np.array([[4.,-3.],[-6.,2.],[2.,3.5],[-4.5,2.]],dtype=precision)
        coefficients=np.vstack((coefficients,cubic))
    velocity=np.column_stack((np.linspace(.375,.875,len(q)),np.linspace(.5,.125,len(q)))).astype(precision)
    mass=np.linspace(.625,1.25,len(q)).astype(precision)
    fgrad=np.tile([[[.5,-.25],[.75,.375]]],(len(q),1,1)).astype(precision) if affine else np.zeros((len(q),2,2))
    model_type=AffineResistanceMaterial if affine else ResistanceMaterial
    material=model_type(g,arr(D[None,None]),arr(coefficients[None]),velocity_degree=degree)
    evaluator=material.compile(kernel=kernel,precision=precision,device=device,search=s)
    resident=evaluator.prepare_device(q,h,pair_capacity=len(q))
    stream=evaluator.prepare_streamed_device(q,h,query_capacity=2,pair_capacity=2)
    integrals=evaluator.prepare_integrals_device(q,h,pair_capacity=len(q))
    borrowed=resident.prepare_integrals_device()
    ids=wp.zeros(1,dtype=int,device=device)
    body=resident.prepare_body_loads(ids,1)
    streamed_body=stream.prepare_body_loads(ids,1)
    origin=center+np.array([.0625,-.125],dtype=precision)
    args=(arr(velocity),arr(mass),arr(fgrad)) if affine else (arr(velocity),arr(mass))
    origins=arr(origin[None])

    def launch():
        resident.apply_device(*args)
        stream.apply_device(*args)
        body.apply_device(origins)
        streamed_body.apply_device(origins)
        integrals.launch()
        borrowed.launch()

    for step in (1.,.75):
        controls=coefficients*np.asarray(step,dtype=precision)
        if step!=1.:
            evaluator.update_device(arr(D[None,None]),arr(controls[None]))
            with pytest.raises(ValueError,match='stale'):
                resident.check()
        launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            launch()
        reference=[quadratic_disc_material(center,radius,site,z,D,controls,u,du,m,kernel=kernel,order=128)
                   for site,z,u,du,m in zip(sites,supports,velocity,fgrad,mass)]
        dual,power,gradient,A,b,rhs=map(np.asarray,zip(*reference))
        source=dual.sum(axis=0)
        offset=center-origin
        torque=offset[0]*source[0,1]-offset[1]*source[0,0]+source[1,1]-source[2,0]
        for evaluation in (resident,stream):
            evaluation.check()
            np.testing.assert_allclose(evaluation.force.numpy(),-dual[:,0],rtol=budget,atol=budget)
            np.testing.assert_allclose(evaluation.power.numpy(),power,rtol=budget,atol=budget)
            np.testing.assert_allclose(evaluation.dissipation.numpy(),power.sum(),rtol=budget,atol=budget)
            powers=[0,1,1,2,2,2]
            if degree==3:
                powers.extend([3,3,3,3])
            scale=radius**np.asarray(powers,dtype=float)
            np.testing.assert_allclose(evaluation.reaction.numpy()[0]/scale[:,None],source/scale[:,None],rtol=budget,atol=budget)
            if affine:
                np.testing.assert_allclose(evaluation.gradient_load.numpy()/SUPPORT,gradient/SUPPORT,rtol=budget,atol=budget)
                np.testing.assert_allclose(evaluation.rhs.numpy(),rhs,rtol=budget,atol=budget)
        for world in (body,streamed_body):
            world.check()
            np.testing.assert_allclose(world.force.numpy()[0],source[0],rtol=budget,atol=budget)
            np.testing.assert_allclose(world.torque.numpy()[0],torque,rtol=budget,atol=budget*SUPPORT)
        for compact in (integrals,borrowed):
            compact.check()
            np.testing.assert_allclose(compact.resistance.numpy(),A,rtol=budget,atol=budget)
            np.testing.assert_allclose(compact.forcing.numpy(),b,rtol=budget,atol=budget)
        assert not resident.batch.pairs.capacity and not resident.batch.work.capacity

        if step==1. and not affine:
            errors=[]
            for sides in (48,192,768):
                angle=2*np.pi*np.arange(sides)/sides
                vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
                mesh=quadratic_mesh_material(vertices,center,sites[0],supports[0],D,controls,velocity[0],fgrad[0],mass[0],kernel=kernel)
                errors.append(abs(mesh[1]-power[0])/power[0])
            assert np.all(np.array(errors[1:])<.3*np.array(errors[:-1])),errors
