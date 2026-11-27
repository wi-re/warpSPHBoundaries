"""Cubic physical fields and their coefficient transpose on discs."""
from math import comb

import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import OBLIQUE_LATTICE,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,FieldEvaluator,PolynomialField,Request
from warpSPHBoundaries.fluxbridge.contract import monomials
from warpSPHBoundaries.validation.disc_gradient import disc_mass
from warpSPHBoundaries.validation.disc_weighted import (first_weights,higher_first_weights,polygon_third_weights,
                                                       second_weights,third_weights)


ALPHAS=monomials(2,3)
THIRD=tuple(Request(a) for a in ALPHAS if sum(a)==3)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_disc_third_spatial_values_and_physical_transpose(device,precision,budget,oracle,kernel,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value:wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,4.,8.,16.):
        radius=ratio*SUPPORT
        distances=np.r_[np.linspace(max(0.,ratio-1),ratio+.999,93),ratio+.25,0.]
        q=(center+distances[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            q=np.vstack((center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision),q))
        g,s,_,_,_,x,h=inputs([center],[radius],q,np.full(len(q),SUPPORT,dtype=precision),precision,device)
        raw=Evaluator(g,THIRD,kernel=kernel,precision=precision,device=device,search=s)
        b=raw.prepare_device(x,h,pair_capacity=len(q))
        b.launch()
        b.check()
        moment=np.array([third_weights(center,radius,p,SUPPORT,176,kernel=kernel) for p in q])
        np.testing.assert_allclose(b.numpy()/SUPPORT**3,moment/SUPPORT**3,rtol=budget,atol=budget)
        np.testing.assert_array_equal(b.numpy()[-1],0.)
        if ratio!=4.:
            continue
        np.testing.assert_allclose(b.numpy()[0]/SUPPORT**3,moment[0]/SUPPORT**3,rtol=budget,atol=0.)
        errors=[]
        for sides in (64,256,1024,4096):
            angle=2*np.pi*np.arange(sides)/sides
            path=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((path,np.roll(path,-1,axis=0)),axis=1)
            estimate=polygon_third_weights(edges,q[0].astype(float),SUPPORT,40,kernel=kernel)
            errors.append(np.linalg.norm(estimate-moment[0])/np.linalg.norm(moment[0]))
        assert np.all(np.array(errors[1:])<.20*np.array(errors[:-1]))

        linear=PolynomialField(g,arr([[.75,1.25,-.875]]),degree=1)
        field=linear.product(linear).product(linear)
        coefficients=np.array([comb(3,a+b)*comb(a+b,a)*.75**(3-a-b)*1.25**a*(-.875)**b
                               for a,b in ALPHAS])
        np.testing.assert_array_equal(field.coefficients.numpy()[0,:,0],coefficients)
        translated=[]
        for point,t3 in zip(q,moment):
            offset=point.astype(float)-center
            if kernel=='w2':
                m=oracle(ratio,np.linalg.norm(offset)/SUPPORT,176)
                f,_=first_weights(center,radius,point,SUPPORT,160)
            else:
                m=disc_mass(center,radius,point,SUPPORT,192,kernel=kernel)
                f=higher_first_weights(center,radius,point,SUPPORT,192,kernel=kernel)
            S=second_weights(center,radius,point,SUPPORT,160,kernel=kernel)
            raw_values=dict(zip(ALPHAS,np.r_[m,f,S[(0,0,1),(0,1,1)],t3]))
            translated.append([sum(comb(a,i)*comb(b,j)*offset[0]**(a-i)*offset[1]**(b-j)*raw_values[(i,j)]
                                   for i in range(a+1) for j in range(b+1)) for a,b in ALPHAS])
        weights=np.array(translated)
        expected=weights@coefficients
        rhs=np.linspace(.125,.75,len(x)).astype(precision)
        volume=np.linspace(.25,.5,len(x)).astype(precision)
        loads,volumes=arr(rhs[:,None]),arr(volume)
        out,alternate=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
        ev=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(x,h,pair_capacity=len(x),transpose=True)
        stream=ev.prepare_streamed_device(x,h,query_capacity=7,pair_capacity=7,transpose=True)
        batch.launch()
        batch.transpose_device(loads,volumes,out)
        stream.transpose_device(loads,volumes,alternate)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch()
            batch.transpose_device(loads,volumes,out)
            stream.transpose_device(loads,volumes,alternate)
        batch.check()
        stream.check()
        for action,target in ((batch,out),(stream,alternate)):
            np.testing.assert_allclose(action.values.numpy()[:,0],expected,rtol=budget,atol=budget)
            np.testing.assert_allclose(target.numpy()[0,:,0],weights.T@(rhs*volume),rtol=budget,atol=budget)
        assert not batch.work.capacity and not batch.pairs.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_disc_third_weight_kernel_gradient(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_gradient import disc_gradient
    from warpSPHBoundaries.validation.disc_weighted import (higher_weighted_gradient,polygon_third_weight_gradient,
                                                           second_weight_gradient,third_weight_gradient)

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    index=tuple((a,b,c,j) for a,b,c in ((0,0,0),(0,0,1),(0,1,1),(1,1,1)) for j in range(2))
    request=tuple(Request((3-a-b-c,a+b+c),(j,)) for a,b,c,j in index)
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
        truth=np.array([third_weight_gradient(center,radius,x,z,192,kernel=kernel) for x,z in zip(sites,supports)])
        reference=np.column_stack([truth[:,a,b,c,j] for a,b,c,j in index])/supports[:,None].astype(float)**2
        actual=b.numpy().astype(float)/supports[:,None].astype(float)**2
        error=abs(actual-reference)/(1.+abs(reference))
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,sites[worst[0]],index[worst[1]],error[worst],actual[worst],reference[worst])
        np.testing.assert_array_equal(actual[1],0.)
        assert not b.work.capacity and not b.pairs.capacity
        if ratio!=4.:
            continue
        real=getattr(wp,precision)
        arr=lambda value:wp.array(value,dtype=real,device=device)
        coefficients=np.array([.75,1.25,-.875,4.,-2.,3.,12.,-8.,4.,-10.],dtype=precision)
        field=PolynomialField(g,arr(coefficients[None,:,None]),degree=3)
        action=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=s,differential=True)
        resident=action.prepare_device(q,h,pair_capacity=len(q),transpose=True)
        stream=action.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17,transpose=True)
        tangent_load=np.tile([.25,-.5],(len(sites),1)).astype(precision)
        volume=np.linspace(.125,.375,len(sites)).astype(precision)
        loads={'gradient':arr(tangent_load[:,None,:])}
        volumes=arr(volume)
        out,other=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
        resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
        stream.transpose_device(loads,volumes,other)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
            stream.transpose_device(loads,volumes,other)
        gradient_basis=[]
        for site,support,T in zip(sites,supports,truth):
            delta=site.astype(float)-center
            g0=disc_gradient(center,radius,site,support,192,kernel=kernel)
            g1=(first_weights(center,radius,site,support,192)[1] if kernel=='w2'
                else higher_weighted_gradient(center,radius,site,support,192,kernel=kernel))
            q2=second_weight_gradient(center,radius,site,support,192,kernel=kernel)
            g2=q2[(0,0,1),(0,1,1)]
            g3=T[(0,0,0,1),(0,0,1,1),(0,1,1,1)]
            table=dict(zip(ALPHAS,np.vstack((g0,g1,g2,g3))))
            gradient_basis.append([sum(comb(m,i)*comb(n,j)*delta[0]**(m-i)*delta[1]**(n-j)*table[i,j]
                                       for i in range(m+1) for j in range(n+1)) for m,n in ALPHAS])
        gradient_basis=np.asarray(gradient_basis)
        expected=np.einsum('naj,a->nj',gradient_basis,coefficients)
        expected_load=np.einsum('naj,nj,n->a',gradient_basis,tangent_load,volume)
        for evaluation,coefficient_loads in ((resident,out),(stream,other)):
            evaluation.check()
            np.testing.assert_allclose(evaluation.results['gradient'].numpy()[:,0]*SUPPORT,expected*SUPPORT,rtol=budget,atol=budget)
            np.testing.assert_allclose(coefficient_loads.numpy()[0,:,0]*SUPPORT,expected_load*SUPPORT,rtol=budget,atol=budget)
        assert not resident.pairs.capacity and not resident.work.capacity

        fixed=(center+SUPPORT*np.array([3.75,2.])).astype(precision)
        control=third_weight_gradient(center,radius,fixed,SUPPORT,192,kernel=kernel)
        errors=[]
        for sides in (64,256,1024,4096):
            angle=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            mesh=polygon_third_weight_gradient(edges,fixed,SUPPORT,kernel=kernel)
            errors.append(np.linalg.norm(mesh-control)/np.linalg.norm(control))
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_disc_third_weight_kernel_hessian(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_gradient import disc_hessian
    from warpSPHBoundaries.validation.disc_weighted import (first_weight_hessian,polygon_third_weight_hessian,
                                                           second_weight_hessian,third_weight_hessian)

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    index=tuple((a,b,c,j,k) for a,b,c in ((0,0,0),(0,0,1),(0,1,1),(1,1,1)) for j,k in ((0,0),(0,1),(1,1)))
    requests=tuple(Request((3-a-b-c,a+b+c),(j,k)) for a,b,c,j,k in index)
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
        b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        expected=np.array([third_weight_hessian(center,radius,x,z,192,kernel=kernel) for x,z in zip(sites,supports)])
        reference=np.column_stack([expected[:,a,b,c,j,k] for a,b,c,j,k in index])/supports[:,None].astype(float)
        actual=b.numpy().astype(float)/supports[:,None].astype(float)
        error=abs(actual-reference)/(1.+abs(reference))
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,sites[worst[0]],index[worst[1]],error[worst],actual[worst],reference[worst])
        np.testing.assert_array_equal(actual[:2],0.)
        assert not b.work.capacity and not b.pairs.capacity
        if ratio!=4.:
            continue
        real=getattr(wp,precision)
        arr=lambda value:wp.array(value,dtype=real,device=device)
        coefficients=np.array([.75,1.25,-.875,4.,-2.,3.,12.,-8.,4.,-10.],dtype=precision)
        field=PolynomialField(g,arr(coefficients[None,:,None]),degree=3)
        evaluator=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=s,differential=True,hessian=True)
        resident=evaluator.prepare_device(q,h,pair_capacity=len(q),transpose=True)
        stream=evaluator.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17,transpose=True)
        mat=wp.mat22 if precision=='float32' else wp.mat22d
        hessian_load=np.broadcast_to([[.125,-.25],[.25,.5]],(len(sites),2,2)).astype(precision)
        laplacian_load=np.linspace(.25,.375,len(sites)).astype(precision)
        volume=np.linspace(.125,.375,len(sites)).astype(precision)
        loads={'hessian':wp.array(hessian_load[:,None,:,:],dtype=mat,device=device),
               'laplacian':arr(laplacian_load[:,None])}
        volumes=arr(volume)
        out,other=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
        resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
        stream.transpose_device(loads,volumes,other)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            resident.launch(loads=loads,volumes=volumes,coefficient_loads=out)
            stream.transpose_device(loads,volumes,other)
        basis=[]
        for site,support,H in zip(sites,supports,expected):
            delta=site.astype(float)-center
            h0=disc_hessian(center,radius,site,support,192,kernel=kernel)
            h1=first_weight_hessian(center,radius,site,support,192,kernel=kernel)
            q2=second_weight_hessian(center,radius,site,support,192,kernel=kernel)
            h2=q2[(0,0,1),(0,1,1)]
            h3=H[(0,0,0,1),(0,0,1,1),(0,1,1,1)]
            table=dict(zip(ALPHAS,np.concatenate((h0[None],h1,h2,h3))))
            basis.append([sum(comb(m,i)*comb(n,j)*delta[0]**(m-i)*delta[1]**(n-j)*table[i,j]
                              for i in range(m+1) for j in range(n+1)) for m,n in ALPHAS])
        basis=np.asarray(basis)
        physical=np.einsum('naij,a->nij',basis,coefficients)
        cotangent=hessian_load+laplacian_load[:,None,None]*np.eye(2)
        target=np.einsum('naij,nij,n->a',basis,cotangent,volume)
        weight_scale=SUPPORT**2/np.array([radius**sum(a) for a in ALPHAS])
        for action,coefficient_loads in ((resident,out),(stream,other)):
            action.check()
            scale=supports[:,None,None].astype(float)**2
            np.testing.assert_allclose(action.results['hessian'].numpy()[:,0]*scale,physical*scale,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.results['laplacian'].numpy()[:,0]*scale[:,0,0],
                                       np.trace(physical,axis1=1,axis2=2)*scale[:,0,0],rtol=budget,atol=budget)
            np.testing.assert_allclose(coefficient_loads.numpy()[0,:,0]*weight_scale,target*weight_scale,rtol=budget,atol=budget)
        assert not resident.pairs.capacity and not resident.work.capacity

        fixed=(center+SUPPORT*np.array([3.75,2.])).astype(precision)
        control=third_weight_hessian(center,radius,fixed,SUPPORT,192,kernel=kernel)
        errors=[]
        for sides in (64,256,1024,4096):
            angle=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            mesh=polygon_third_weight_hessian(edges,fixed,SUPPORT,kernel=kernel)
            errors.append(np.linalg.norm(mesh-control)/np.linalg.norm(control))
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))
