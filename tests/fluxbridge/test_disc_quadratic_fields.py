"""Resolved C2 quadratic field values and physical coefficient loads."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,FieldEvaluator,PolynomialField,Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_hessian,disc_mass
from warpSPHBoundaries.validation.disc_weighted import (first_weight_hessian,first_weights,polygon_quadratic_hessian,
                                                       polygon_second_weight_gradient,second_weight_gradient,
                                                       second_weight_hessian,second_weights,higher_first_weights,
                                                       higher_weighted_gradient)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_quadratic_disc_product_and_loads(device,precision,budget,kernel,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    centers=np.array([[0.,0.],[.375,.0625]],dtype=precision)
    q=np.array([[15,8],[12,9],[13,6],[16,-2],[0,0],[24,4],[25,4],[60,40]],dtype=precision)*SPACING
    h=np.full(len(q),SUPPORT,dtype=precision)
    h[6]/=2
    g,s,_,_,_,x,z=inputs(centers,[RADIUS,RADIUS],q,h,precision,device)
    coefficients=np.array([[[.875,-.25],[2.,-.75],[1.,.5]],
                           [[.375,.75],[-4.,3.],[.375,-.75]]],dtype=precision)
    affine=PolynomialField(g,arr(coefficients),degree=1)
    field=affine.product(affine,'dot')
    a,u,v=coefficients[:,0],coefficients[:,1],coefficients[:,2]
    magnitude=lambda u,v:np.einsum('ni,ni->n',u,v)
    expected_coefficients=np.column_stack((magnitude(a,a),2*magnitude(a,u),2*magnitude(a,v),
                                           magnitude(u,u),2*magnitude(u,v),magnitude(v,v)))
    np.testing.assert_array_equal(field.coefficients.numpy()[:,:,0],expected_coefficients)

    ev=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=s)
    batch=ev.prepare_device(x,z,pair_capacity=2*len(q),transpose=True)
    stream=ev.prepare_streamed_device(x,z,query_capacity=3,pair_capacity=6,transpose=True)
    basis=np.empty((len(q),len(centers),6))
    gradient_basis=np.empty((len(q),len(centers),6,2))
    for i,(point,step) in enumerate(zip(q,h)):
        for j,center in enumerate(centers):
            delta=point.astype(float)-center
            if kernel=='w2':
                m=oracle(RADIUS/float(step),np.linalg.norm(delta)/float(step),192)
                a,A=first_weights(center,RADIUS,point,step,144)
            else:
                m=disc_mass(center,RADIUS,point,step,144,kernel=kernel)
                a=higher_first_weights(center,RADIUS,point,step,144,kernel=kernel)
                A=higher_weighted_gradient(center,RADIUS,point,step,144,kernel=kernel)
            b=second_weights(center,RADIUS,point,step,144,kernel=kernel)
            B=second_weight_gradient(center,RADIUS,point,step,144,kernel=kernel)
            v=disc_gradient(center,RADIUS,point,step,144,kernel=kernel)
            translated=b+np.outer(a,delta)+np.outer(delta,a)+m*np.outer(delta,delta)
            basis[i,j]=np.r_[m,a+m*delta,translated[(0,0,1),(0,1,1)]]
            translated_gradient=B+A[:,None,:]*delta[None,:,None]+delta[:,None,None]*A[None,:,:]
            translated_gradient+=np.outer(delta,delta)[:,:,None]*v
            gradient_basis[i,j]=np.vstack((v,A+np.outer(delta,v),translated_gradient[(0,0,1),(0,1,1)]))
    expected=np.einsum('iea,ea->i',basis,expected_coefficients)
    loads=np.linspace(-.25,1.25,len(q)).astype(precision)
    volumes=np.linspace(.125,.375,len(q)).astype(precision)
    device_loads,device_volumes=arr(loads[:,None]),arr(volumes)
    direct,alternate=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
    batch.launch()
    stream.transpose_device(device_loads,device_volumes,alternate)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        batch.launch()
        batch.transpose_device(device_loads,device_volumes,direct)
        stream.transpose_device(device_loads,device_volumes,alternate)
    batch.check()
    stream.check()
    target=np.einsum('iea,i,i->ea',basis,loads,volumes)
    for action,coefficient_loads in ((batch,direct),(stream,alternate)):
        np.testing.assert_allclose(action.values.numpy()[:,0],expected,atol=budget,rtol=budget)
        np.testing.assert_allclose(coefficient_loads.numpy()[:,:,0],target,atol=budget,rtol=budget)
        np.testing.assert_allclose(np.sum(expected_coefficients*coefficient_loads.numpy()[:,:,0]),
                                   np.dot(expected,loads*volumes),atol=budget,rtol=budget)
    assert not batch.work.capacity and not batch.pairs.capacity

    ev=FieldEvaluator(field,kernel=kernel,differential=True,precision=precision,device=device,search=s)
    batch=ev.prepare_device(x,z,pair_capacity=2*len(q),transpose=True)
    stream=ev.prepare_streamed_device(x,z,query_capacity=3,pair_capacity=6,transpose=True)
    gradient_load=np.column_stack((loads*.25,-loads*.5))
    products={'gradient':arr(gradient_load)}
    batch.launch(loads=products,volumes=device_volumes,coefficient_loads=direct)
    stream.transpose_device(products,device_volumes,alternate)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        batch.launch(loads=products,volumes=device_volumes,coefficient_loads=direct)
        stream.transpose_device(products,device_volumes,alternate)
    expected_gradient=np.einsum('ieaj,ea->ij',gradient_basis,expected_coefficients)
    expected_load=np.einsum('ieaj,ij,i->ea',gradient_basis,gradient_load,volumes)
    for action,result in ((batch,direct),(stream,alternate)):
        action.check()
        np.testing.assert_allclose(action.results['gradient'].numpy()*SUPPORT,
                                   expected_gradient*SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(result.numpy()[:,:,0]*SUPPORT,expected_load*SUPPORT,rtol=budget,atol=budget)

    errors=[]
    expected_wave=second_weight_gradient(centers[0],RADIUS,q[0],h[0],168,kernel=kernel)
    for sides in (64,256,1024,4096):
        angle=2*np.pi*np.arange(sides)/sides
        v=(centers[0]+RADIUS*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
        edges=np.stack((v,np.roll(v,-1,axis=0)),axis=1)
        estimate=polygon_second_weight_gradient(edges,q[0].astype(float),h[0],32,kernel=kernel)
        errors.append(np.linalg.norm(estimate-expected_wave)/np.linalg.norm(expected_wave))
    assert np.all(np.array(errors[1:])<.19*np.array(errors[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_quadratic_disc_hessian_and_transpose(device,precision,budget,kernel,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    sites=np.array([[15,8],[14,9],[12,9],[15,5],[0,0],[12,-8],[21,4],[24,7],[60,40]],dtype=precision)
    positions=center+SPACING*sites
    supports=np.full(len(sites),SUPPORT,dtype=precision)
    supports[-3]*=.5
    supports[-2]*=2.
    g,s,_,_,_,q,h=inputs([center],[RADIUS],positions,supports,precision,device)
    raw=np.array([second_weight_hessian(center,RADIUS,x,z,176,kernel=kernel) for x,z in zip(positions,supports)])
    alphas=((2,0),(1,1),(0,2))
    derivatives=((0,0),(0,1),(1,1))
    ev=Evaluator(g,tuple(Request(a,d) for a in alphas for d in derivatives),
                 kernel=kernel,precision=precision,device=device,search=s)
    batch=ev.prepare_device(q,h,pair_capacity=len(q))
    batch.launch()
    batch.check()
    expected_raw=np.column_stack([raw[:,i,j,k,l] for i,j in derivatives for k,l in derivatives])
    np.testing.assert_allclose(batch.numpy(),expected_raw,rtol=budget,atol=budget)

    coeff=np.array([.375,.5,-.25,8.,-6.,4.],dtype=precision)
    f=PolynomialField(g,arr(coeff[None,:,None]),degree=2)
    fe=FieldEvaluator(f,differential=True,hessian=True,kernel=kernel,precision=precision,device=device,search=s)
    batch=fe.prepare_device(q,h,pair_capacity=len(q),transpose=True)
    stream=fe.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=3,transpose=True)
    basis=[]
    for po,z,H2 in zip(positions,supports,raw):
        H0=disc_hessian(center,RADIUS,po,z,176,kernel=kernel)
        H1=first_weight_hessian(center,RADIUS,po,z,176,kernel=kernel)
        dx=po.astype(float)-center
        quadratic=[H2[i,j]+dx[i]*H1[j]+dx[j]*H1[i]+dx[i]*dx[j]*H0 for i,j in derivatives]
        basis.append(np.stack((H0,*(H1+dx[:,None,None]*H0),*quadratic)))
    basis=np.asarray(basis)
    expected=np.einsum('najk,a->njk',basis,coeff)
    h2=supports[:,None,None]**2
    assert np.max(abs(expected[0]))*SUPPORT**2>.1
    load=np.tile([[[.125,-.25],[.75,.5]]],(len(q),1,1))
    volume=np.linspace(.125,.375,len(q)).astype(precision)
    mat=wp.mat22 if precision=='float32' else wp.mat22d
    loads={'hessian':wp.array(load[:,None,:,:],dtype=mat,device=device)}
    volumes=arr(volume)
    direct,alternate=wp.empty_like(f.coefficients),wp.empty_like(f.coefficients)
    batch.launch(loads=loads,volumes=volumes,coefficient_loads=direct)
    stream.transpose_device(loads,volumes,alternate)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        batch.launch(loads=loads,volumes=volumes,coefficient_loads=direct)
        stream.transpose_device(loads,volumes,alternate)
    batch.check()
    stream.check()
    reaction=np.einsum('najk,njk,n->a',basis,load,volume)
    for action,target in ((batch,direct),(stream,alternate)):
        np.testing.assert_allclose(action.results['hessian'].numpy()[:,0]*h2,expected*h2,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.results['laplacian'].numpy()[:,0]*supports**2,
                                   np.trace(expected,axis1=1,axis2=2)*supports**2,rtol=budget,atol=budget)
        np.testing.assert_allclose(target.numpy()[0,:,0]*SUPPORT**2,reaction*SUPPORT**2,rtol=budget,atol=budget)
    assert not batch.work.capacity and not batch.pairs.capacity
    errors=[]
    for sides in (64,256,1024,4096):
        phi=2*np.pi*np.arange(sides)/sides
        vertices=(center+RADIUS*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
        edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
        mesh=polygon_quadratic_hessian(edges,center,positions[0].astype(float),SUPPORT,24,kernel=kernel)
        observed=np.stack([mesh[i,j] for i,j in derivatives])
        errors.append(np.max(abs(observed-basis[0,3:])))
    assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_quadratic_hessian_signed_arcs(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    alphas=((2,0),(1,1),(0,2))
    axes=((0,0),(0,1),(1,1))
    requests=tuple(Request(a,d) for a in alphas for d in axes)
    gaps=np.r_[np.linspace(-.999,.999,73),-.6001,-.6,-.5999,-.5001,-.5,-.4999,.4999,.5,.5001,.5999,.6,.6001]
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        sites=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        sites=np.vstack((center,sites,center+np.array([radius+SUPPORT,0.],dtype=precision)))
        g,s,_,_,_,x,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        b=e.prepare_device(x,h,pair_capacity=len(sites))
        b.launch()
        b.check()
        truth=np.array([second_weight_hessian(center,radius,q,SUPPORT,168,kernel=kernel) for q in sites])
        expected=np.column_stack([truth[:,a,c,i,j] for a,c in axes for i,j in axes])
        actual=b.numpy()
        scaled=abs(actual-expected)/(1.+abs(expected))
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,sites[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[0],[2.,0.,0.,0.,1.,0.,0.,0.,2.])
        np.testing.assert_array_equal(actual[-1],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_resolved_higher_disc_quadratic_raw_moments(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    powers=((2,0),(1,1),(0,2))
    requests=tuple(Request(alpha) for alpha in powers)+tuple(Request(alpha,(j,)) for alpha in powers for j in (0,1))
    gaps=np.r_[-.99999,np.linspace(-.998,.998,111),0.,.03125,-.03125,1.125]
    for ratio in (1.,1.25,4.,16.):
        radius=ratio*SUPPORT
        q=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        q=np.vstack((center,q))
        h=np.full(len(q),SUPPORT,dtype=precision)
        geometry,search,_,_,_,x,z=inputs([center],[radius],q,h,precision,device)
        evaluator=Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device,search=search)
        batch=evaluator.prepare_device(x,z,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        reference=[]
        for point in q:
            tensor=second_weights(center,radius,point,SUPPORT,224,kernel=kernel)
            derivatives=second_weight_gradient(center,radius,point,SUPPORT,224,kernel=kernel)
            axes=((0,0,1),(0,1,1))
            reference.append(np.r_[tensor[axes],derivatives[axes].ravel()])
        reference=np.array(reference)
        scale=np.r_[np.full(3,SUPPORT**-2),np.full(6,SUPPORT**-1)]
        error=abs(actual-reference)*scale/(1.+abs(reference)*scale)
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,q[worst[0]],worst[1],error[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        np.testing.assert_array_equal(actual[0,3:],0.)
