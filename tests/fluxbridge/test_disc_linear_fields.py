"""Disc-centred linear C2 fields and physical coefficient transpose."""

import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs, oracle
from test_disc_gradient import RADIUS, SPACING, SUPPORT
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator, FieldEvaluator, PolynomialField, Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_hessian
from warpSPHBoundaries.validation.disc_weighted import first_weight_hessian,first_weights,polygon_linear_hessian


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_linear_disc_field_value_gradient_and_transpose(device,precision,budget,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    centers=np.array([[0.,0.],[.375,.0625]],dtype=precision)
    radii=np.array([RADIUS,RADIUS/8],dtype=precision)
    positions=np.array([[15,8],[12,9],[13,6],[16,-2],[0,0],[24,4],[25,4],[60,40]],dtype=precision)*SPACING
    h=np.full(len(positions),SUPPORT,dtype=precision)
    h[6]=SUPPORT/2
    geometry,search,grid,typed_centers,typed_radii,q,support=inputs(centers,radii,positions,h,precision,device)
    coefficients=np.array([[[.875,-.25],[2.,-.75],[1.,.5]],[[.375,.75],[-4.,3.],[.375,-.75]]],dtype=precision)
    field=PolynomialField(geometry,arr(coefficients),degree=1)
    field=field.product(PolynomialField.constant(geometry,arr([1.25,.5])))
    coefficients=coefficients*np.array([1.25,.5],dtype=precision)[:,None,None]
    np.testing.assert_array_equal(field.coefficients.numpy(),coefficients)
    with pytest.raises(NotImplementedError,match='degrees zero through three'):
        field.product(field).product(field.product(field))

    ev=FieldEvaluator(field,differential=True,precision=precision,device=device,search=search)
    batch=ev.prepare_device(q,support,pair_capacity=2*len(q),transpose=True)
    stream=ev.prepare_streamed_device(q,support,query_capacity=3,pair_capacity=6,transpose=True)
    assert not batch.pairs.capacity and not batch.work.capacity
    # Scalar shells give independent basis weights for the external physical load.
    # The order here is (query, element, physical monomial, query derivative).
    weights=np.empty((len(positions),len(radii),3,3))
    for i,(x,z) in enumerate(zip(positions,h)):
        for e,(c,r) in enumerate(zip(centers,radii)):
            delta=x.astype(float)-c.astype(float)
            m=oracle(float(r)/float(z),np.linalg.norm(delta)/float(z),192)
            g=disc_gradient(c,r,x,z,160)
            y,C=first_weights(c,r,x,z,160)
            weights[i,e,0]=np.r_[m,g]
            weights[i,e,1:,0]=y+delta*m
            weights[i,e,1:,1:]=C+np.outer(delta,g)
    values=np.einsum('ieaj,eac->icj',weights,coefficients)
    loads=np.tile([[.25,-.5,.125],[-.625,.375,.75]],(len(q),1,1)).astype(precision)
    volume=np.linspace(.125,.375,len(q)).astype(precision)
    products={'interpolation':arr(loads[:,:,0]),'gradient':arr(loads[:,:,1:])}
    v=arr(volume)
    direct,streamed=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
    batch.launch(loads=products,volumes=v,coefficient_loads=direct)
    stream.transpose_device(products,v,streamed)
    with monkeypatch.context() as patch:
        block(patch,geometry.device,True)
        batch.launch(loads=products,volumes=v,coefficient_loads=direct)
        stream.transpose_device(products,v,streamed)
    batch.check()
    stream.check()
    expected_loads=np.einsum('ieaj,icj,i->eac',weights,loads,volume)
    for action,target in ((batch,direct),(stream,streamed)):
        gradient=action.results['gradient'].numpy()
        np.testing.assert_allclose(action.results['interpolation'].numpy(),values[:,:,0],rtol=budget,atol=budget)
        np.testing.assert_allclose(gradient*h[:,None,None],values[:,:,1:]*h[:,None,None],rtol=budget,atol=budget)
        np.testing.assert_allclose(action.results['divergence'].numpy()*h,(values[:,0,1]+values[:,1,2])*h,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.results['curl'].numpy()*h,(values[:,1,1]-values[:,0,2])*h,rtol=budget,atol=budget)
        np.testing.assert_allclose(target.numpy()*SUPPORT,expected_loads*SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(np.sum(coefficients*target.numpy())*SUPPORT,
                                   np.einsum('icj,icj,i->',values,loads,volume)*SUPPORT,
                                   rtol=budget,atol=budget)

    ev.update_coefficients_device(arr(coefficients*2))
    with pytest.raises(ValueError,match='stale'):
        batch.check()
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.results['interpolation'].numpy(),2*values[:,:,0],rtol=budget,atol=budget)

    translation=np.array([.25,-.125],dtype=precision)
    moved=positions+translation
    typed_centers.assign(centers+translation)
    q.assign(np.pad(moved,((0,0),(0,1))))
    grid.update(moved,h)
    geometry.update_device(typed_centers,typed_radii)
    search.rebuild_device()
    batch.update_device(q,support)
    batch.launch()
    with pytest.raises(ValueError,match='invalid'):
        batch.check()
    updated=arr(coefficients*2)
    with monkeypatch.context() as patch:
        block(patch,geometry.device,True)
        ev.update_coefficients_device(updated)
        batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.results['interpolation'].numpy(),2*values[:,:,0],rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel,ratio',(('w2',4.),('w2',.375),('w2',.625),('w4',4.),('w6',4.),('cubic',4.)))
def test_linear_disc_field_hessian_laplacian_and_transpose(device,precision,budget,kernel,ratio,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    center=np.array([.125,-.25],dtype=precision)
    radius=ratio*SUPPORT
    if ratio==4.:
        sites=np.array([[15,8],[14,9],[12,9],[15,5],[0,0],[12,-8],[21,4],[24,7]],dtype=precision)
        positions=center+SPACING*sites
    else:
        sites=np.array([[7,3] if ratio==.375 else [10,6],[11,6],[12,9],[15,5],[0,0],[12,-8],[20,4],[16,7]],dtype=precision)
        positions=center+(SUPPORT/16)*sites
    supports=np.full(len(sites),SUPPORT,dtype=precision)
    supports[-2]*=.5
    supports[-1]*=2.
    g,s,_,_,_,q,h=inputs([center],[radius],positions,supports,precision,device)
    coefficients=np.array([[[.875,-.25],[2.,-.75],[1.,.5]]],dtype=precision)
    field=PolynomialField(g,arr(coefficients),degree=1)
    ev=FieldEvaluator(field,differential=True,hessian=True,kernel=kernel,precision=precision,device=device,search=s)
    batch=ev.prepare_device(q,h,pair_capacity=len(q),transpose=True)
    stream=ev.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=3,transpose=True)
    expected=np.empty((len(sites),3,2,2))
    for i,(x,z) in enumerate(zip(positions,supports)):
        m=disc_hessian(center,radius,x,z,192,kernel=kernel)
        expected[i,0]=m
        expected[i,1:]=first_weight_hessian(center,radius,x,z,192,kernel=kernel)+(x-center)[:,None,None]*m
    hf=np.einsum('najk,ac->ncjk',expected,coefficients[0])
    laplacian=np.trace(hf,axis1=2,axis2=3)
    scaled=supports[:,None,None,None]**2
    assert np.max(abs(laplacian[0]))*SUPPORT**2>.1
    charge=np.tile([[[[.125,-.25],[.75,.5]],[[-.5,.625],[-.125,-.75]]]],(len(q),1,1,1))
    weight=np.linspace(.125,.375,len(q)).astype(precision)
    mat=wp.mat22 if precision=='float32' else wp.mat22d
    loads={'hessian':wp.array(charge,dtype=mat,device=device)}
    direct,streamed=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
    batch.launch(loads=loads,volumes=arr(weight),coefficient_loads=direct)
    stream.launch()
    stream.transpose_device(loads,arr(weight),streamed)
    weights=arr(weight)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        batch.launch(loads=loads,volumes=weights,coefficient_loads=direct)
        stream.transpose_device(loads,weights,streamed)
    batch.check()
    stream.check()
    assert not batch.pairs.capacity and not batch.work.capacity
    reaction=np.einsum('najk,ncjk,n->ac',expected,charge,weight)
    for action,out in ((batch,direct),(stream,streamed)):
        np.testing.assert_allclose(action.results['hessian'].numpy()*scaled,hf*scaled,rtol=budget,atol=budget)
        np.testing.assert_allclose(action.results['laplacian'].numpy()*supports[:,None]**2,
                                   laplacian*supports[:,None]**2,rtol=budget,atol=budget)
        np.testing.assert_allclose(out.numpy()[0]*SUPPORT**2,reaction*SUPPORT**2,rtol=budget,atol=budget)
    errors=[]
    for sides in (64,256,1024,4096):
        phi=2*np.pi*np.arange(sides)/sides
        x=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
        edges=np.stack((x,np.roll(x,-1,axis=0)),axis=1)
        fine=polygon_linear_hessian(edges,center,positions[0].astype(float),SUPPORT,24,kernel=kernel)
        errors.append(np.max(abs(fine-expected[0,1:]))*SUPPORT**2)
    assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))
    ev.update_coefficients_device(arr(-coefficients))
    batch.launch()
    batch.check()
    np.testing.assert_allclose(batch.results['hessian'].numpy()*scaled,-hf*scaled,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_small_disc_first_hessian_moments(device,precision,budget):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    derivatives=((0,0),(0,1),(1,1))
    requests=tuple(Request(alpha,d) for alpha in ((1,0),(0,1)) for d in derivatives)
    for ratio in (.125,.147,.25,.375,.5,.625,.875,.975,.999):
        radius=np.asarray(ratio*SUPPORT,dtype=precision)
        radial=np.r_[0.,np.geomspace(.0001,.1,12),np.linspace(.1,ratio+.997,136),
                     ratio,1.-ratio,np.sqrt(1.-ratio**2)]
        sites=(center+SUPPORT*radial[:,None]*direction).astype(precision)
        g,s,_,_,_,x,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,requests,precision=precision,device=device,search=s)
        b=e.prepare_device(x,h,pair_capacity=len(sites))
        b.launch()
        b.check()
        truth=np.array([first_weight_hessian(center,radius,site,SUPPORT,168) for site in sites])
        expected=np.column_stack([truth[:,a,i,j] for a in (0,1) for i,j in derivatives])
        actual=b.numpy()
        error=abs(actual-expected)*SUPPORT/(1.+abs(expected)*SUPPORT)
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,radial[worst[0]],worst[1],error[worst])
        np.testing.assert_array_equal(actual[0],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_small_c2_long_arc_dense_gradient_and_laplacian_load(device,precision,budget):
    radius=.625
    grid=np.arange(-13,14,dtype=precision)/16
    positions=np.stack(np.meshgrid(grid,grid),axis=-1).reshape(-1,2)
    square=np.sum(positions**2,axis=1)
    eligible=positions[((1.-radius)**2<square)&(square+radius**2<1.)]
    positions=eligible[np.linspace(0,len(eligible)-1,128,dtype=int)]
    positions[0]=[.625,.375]
    support=np.ones(len(positions),dtype=precision)
    real=getattr(wp,precision)
    typed=lambda a:wp.array(a,dtype=real,device=device)
    g,s,_,_,_,q,h=inputs([[0.,0.]],[radius],positions,support,precision,device)
    field=PolynomialField(g,typed([[[.75,.5],[.25,.125],[-.125,.25]]]),degree=1)
    e=FieldEvaluator(field,precision=precision,device=device,search=s,differential=True,hessian=True)
    batch=e.prepare_device(q,h,pair_capacity=len(q),transpose=True)
    gradient_load=np.array([[.25,-.5],[.625,.75]])
    laplace_load=np.array([.0625,-.125])
    coefficients=wp.empty_like(field.coefficients)
    loads={'gradient':typed(np.broadcast_to(gradient_load,(len(q),2,2))),
           'laplacian':typed(np.broadcast_to(laplace_load,(len(q),2)))}
    batch.launch(loads=loads,volumes=typed(support),coefficient_loads=coefficients)
    batch.check()
    independent=np.zeros((3,2))
    for site in positions:
        g0=disc_gradient([0.,0.],radius,site,1.,192)
        z0=disc_hessian([0.,0.],radius,site,1.,192)
        _,covariance=first_weights([0.,0.],radius,site,1.,192)
        affine_hessian=first_weight_hessian([0.,0.],radius,site,1.,192)
        gradients=np.vstack((g0,covariance+site[:,None]*g0))
        trace=np.r_[np.trace(z0),np.trace(affine_hessian,axis1=-2,axis2=-1)+site*np.trace(z0)]
        independent+=gradients@gradient_load.T+trace[:,None]*laplace_load
    actual=coefficients.numpy()[0]
    np.testing.assert_array_less(abs(actual-independent)/(1.+abs(independent)),budget)
    assert not batch.pairs.capacity and not batch.work.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_resolved_higher_disc_first_hessian_moments(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    derivatives=((0,0),(0,1),(1,1))
    requests=tuple(Request(alpha,d) for alpha in ((1,0),(0,1)) for d in derivatives)
    gaps=np.r_[np.linspace(-.997,.997,113),-.501,-.5,-.499,0.,.499,.5,.501]
    for ratio in (1.,4.,16.):
        radius=np.asarray(ratio*SUPPORT,dtype=precision)
        sites=(center+SUPPORT*(ratio+gaps)[:,None]*direction).astype(precision)
        g,s,_,_,_,x,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        b=e.prepare_device(x,h,pair_capacity=len(sites))
        b.launch()
        b.check()
        truth=np.array([first_weight_hessian(center,radius,site,SUPPORT,192,kernel=kernel)
                        for site in sites])
        expected=np.column_stack([truth[:,a,i,j] for a in (0,1) for i,j in derivatives])
        actual=b.numpy()
        error=abs(actual-expected)*SUPPORT/(1.+abs(expected)*SUPPORT)
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,gaps[worst[0]],worst[1],error[worst])

    sites=np.array([center,center+SUPPORT*.625*direction],dtype=precision)
    g,s,_,_,_,x,h=inputs([center],[.625*SUPPORT],sites,np.full(2,SUPPORT,dtype=precision),
                         precision,device)
    e=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
    b=e.prepare_device(x,h,pair_capacity=len(sites))
    b.launch()
    with pytest.raises(ValueError,match='radius/support'):
        b.check()
