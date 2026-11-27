"""Cubic, Wendland C4 and C6 first moments and linear field values."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import OBLIQUE_LATTICE,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,FieldEvaluator,PolynomialField,Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_mass
from warpSPHBoundaries.validation.disc_weighted import (higher_first_weights,higher_weighted_gradient,
                                                       polygon_higher_first,polygon_higher_weighted_gradient)


FIRST=(Request((1,0)),Request((0,1)))
COVARIANCE=tuple(Request(a,(j,)) for a in ((1,0),(0,1)) for j in range(2))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_higher_disc_weighted_fields(device,precision,budget,kernel,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (.125,.375,.625,.875,1.,1.25,4.,16.):
        radius=ratio*SUPPORT
        gaps=np.r_[np.linspace(-.999,.99,102),-.5,.5,.999]
        positions=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        positions=np.vstack((center,positions,center+np.array([radius+SUPPORT,0.],dtype=precision)))
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        elif ratio in (.375,.625):
            site=np.array([7,3] if ratio==.375 else [10,6],dtype=precision)
            positions=np.vstack((center+site*(SUPPORT/16),positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,FIRST,kernel=kernel,precision=precision,device=device,search=s)
        b=e.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()
        truth=np.array([higher_first_weights(center,radius,p,SUPPORT,176,kernel=kernel) for p in positions])
        np.testing.assert_allclose(actual/SUPPORT,truth/SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[-2]/SUPPORT,truth[-2]/SUPPORT,rtol=budget,atol=0.)
        np.testing.assert_array_equal(actual[-1],0.)
        raw=Evaluator(g,COVARIANCE,kernel=kernel,precision=precision,device=device,search=s).bind_device(b.neighbors)
        output=wp.empty((len(q),4),dtype=real,device=device)
        status=wp.zeros(1,dtype=int,device=device)
        raw.launch(out=output,status=status)
        raw.check()
        covariance=np.array([higher_weighted_gradient(center,radius,p,SUPPORT,176,kernel=kernel)
                             for p in positions])
        matrices=output.numpy().reshape(len(q),2,2)
        np.testing.assert_allclose(matrices,covariance,rtol=budget,atol=budget)
        if ratio not in (.375,.625,4.):
            continue
        np.testing.assert_allclose(np.linalg.norm(actual[0]),np.linalg.norm(truth[0]),rtol=budget,atol=0.)
        np.testing.assert_allclose(np.trace(matrices[0]),np.trace(covariance[0]),rtol=budget,atol=0.)
        mesh_error,gradient_mesh_error=[],[]
        for sides in (64,256,1024,4096):
            angle=np.arange(sides)*2*np.pi/sides
            p=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((p,np.roll(p,-1,axis=0)),axis=1)
            estimate=polygon_higher_first(edges,positions[0].astype(float),SUPPORT,28,kernel=kernel)
            mesh_error.append(np.linalg.norm(estimate-truth[0])/np.linalg.norm(truth[0]))
            estimate=polygon_higher_weighted_gradient(edges,positions[0].astype(float),SUPPORT,28,kernel=kernel)
            gradient_mesh_error.append(np.linalg.norm(estimate-covariance[0])/np.linalg.norm(covariance[0]))
        assert np.all(np.array(mesh_error[1:])<.18*np.array(mesh_error[:-1]))
        assert np.all(np.array(gradient_mesh_error[1:])<.18*np.array(gradient_mesh_error[:-1]))
        coefficients=np.array([.875,2.,-.75],dtype=precision)
        field=PolynomialField(g,arr(coefficients[None,:,None]),degree=1)
        ev=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q),transpose=True)
        stream=ev.prepare_streamed_device(q,h,query_capacity=7,pair_capacity=7,transpose=True)
        masses=np.array([disc_mass(center,radius,p,SUPPORT,176,kernel=kernel) for p in positions])
        moments=np.column_stack((masses,truth+(positions.astype(float)-center)*masses[:,None]))
        reference=moments@coefficients
        load=np.linspace(-.25,.75,len(q)).astype(precision)
        volume=np.linspace(.125,.375,len(q)).astype(precision)
        loads,volumes=arr(load[:,None]),arr(volume)
        direct,alternate=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
        batch.launch()
        batch.transpose_device(loads,volumes,direct)
        stream.transpose_device(loads,volumes,alternate)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch()
            batch.transpose_device(loads,volumes,direct)
            stream.transpose_device(loads,volumes,alternate)
        batch.check()
        stream.check()
        for action,target in ((batch,direct),(stream,alternate)):
            np.testing.assert_allclose(action.values.numpy()[:,0],reference,rtol=budget,atol=budget)
            np.testing.assert_allclose(target.numpy()[0,:,0],moments.T@(load*volume),rtol=budget,atol=budget)
        assert not batch.work.capacity and not batch.pairs.capacity

        ev=FieldEvaluator(field,kernel=kernel,differential=True,precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q),transpose=True)
        unweighted=np.array([disc_gradient(center,radius,p,SUPPORT,176,kernel=kernel) for p in positions])
        physical_covariance=covariance+(positions.astype(float)-center)[:,:,None]*unweighted[:,None,:]
        weighted=np.column_stack((unweighted[:,None,:],physical_covariance))
        derivative=coefficients@weighted
        gradient_load=np.column_stack((load,-.5*load))
        loads={'gradient':arr(gradient_load[:,None,:])}
        batch.launch(loads=loads,volumes=volumes,coefficient_loads=direct)
        batch.check()
        np.testing.assert_allclose(batch.results['gradient'].numpy()[:,0]*SUPPORT,derivative*SUPPORT,
                                   rtol=budget,atol=budget)
        expected=np.einsum('i,iaj,ij->a',volume,weighted,gradient_load)
        np.testing.assert_allclose(direct.numpy()[0,:,0]*SUPPORT,expected*SUPPORT,rtol=budget,atol=budget)
        if ratio==.625:
            stream=ev.prepare_streamed_device(q,h,query_capacity=7,pair_capacity=7,transpose=True)
            stream.transpose_device(loads,volumes,alternate)
            with monkeypatch.context() as patch:
                block(patch,g.device,True)
                stream.transpose_device(loads,volumes,alternate)
            stream.check()
            np.testing.assert_allclose(stream.results['gradient'].numpy()[:,0]*SUPPORT,derivative*SUPPORT,
                                       rtol=budget,atol=budget)
            np.testing.assert_allclose(alternate.numpy()[0,:,0]*SUPPORT,expected*SUPPORT,rtol=budget,atol=budget)
            ev.update_coefficients_device(arr(-coefficients[None,:,None]))
            batch.launch()
            batch.check()
            np.testing.assert_allclose(batch.results['gradient'].numpy()[:,0]*SUPPORT,-derivative*SUPPORT,
                                       rtol=budget,atol=budget)
