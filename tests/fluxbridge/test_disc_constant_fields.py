"""Canonical P0 disc field products and physical coefficient contractions."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs,oracle
from test_disc_gradient import RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import FieldEvaluator,PolynomialField
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_hessian


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('derivative',[(),(0,),(0,1)])
def test_constant_fields_and_volume_transpose(device,precision,budget,derivative,oracle,monkeypatch):
    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    centers=np.array([[0.,0.],[.375,.0625]],dtype=precision)
    radii=np.array([RADIUS,RADIUS],dtype=precision)
    positions=np.array([[15,8],[12,9],[13,6],[16,-2],[7,0],[50,12]],dtype=precision)*SPACING
    supports=np.full(len(positions),SUPPORT,dtype=precision)
    g,search,_,_,_,q,h=inputs(centers,radii,positions,supports,precision,device)
    f0=np.array([[.875,-.25],[.375,.75]],dtype=precision)
    f1=np.array([1.25,.5],dtype=precision)
    first=PolynomialField.constant(g,arr(f0))
    second=PolynomialField.constant(g,arr(f1))
    field=first.product(second)
    stored=f0*f1[:,None]
    np.testing.assert_array_equal(field.coefficients.numpy()[:,0,:],stored)
    ev=FieldEvaluator(field,derivative=derivative,precision=precision,device=device,search=search)
    default=ev.prepare_device(q,h,pair_capacity=2*len(positions))
    batch=ev.prepare_device(q,h,pair_capacity=2*len(positions),transpose=True)
    stream=ev.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6,transpose=True)
    assert not default.neighbors.build_reverse and batch.neighbors.build_reverse
    assert not default.pairs.capacity and not default.work.capacity and not batch.pairs.capacity

    weights=np.zeros((len(positions),len(centers)))
    for i,x in enumerate(positions):
        for e,(c,r) in enumerate(zip(centers,radii)):
            if not derivative:
                weights[i,e]=oracle(float(r)/SUPPORT,np.linalg.norm(x.astype(float)-c)/SUPPORT,192)
            if derivative==(0,):
                weights[i,e]=disc_gradient(c,r,x,SUPPORT,128)[0]
            if derivative==(0,1):
                weights[i,e]=disc_hessian(c,r,x,SUPPORT,128)[0,1]

    value=weights@stored
    loads=np.array([[.25,-.75],[.75,1.25],[-.875,.625],[.5,.25],[.375,-.25],[1.,.5]],dtype=precision)
    volumes=np.linspace(.125,.375,len(positions)).astype(precision)
    eout=wp.empty_like(field.coefficients)
    sout=wp.empty_like(eout)
    loads_device,volumes_device=arr(loads),arr(volumes)
    default.launch()
    batch.launch()
    stream.transpose_device(loads_device,volumes_device,sout)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        default.launch()
        batch.launch()
        batch.transpose_device(loads_device,volumes_device,eout)
        stream.transpose_device(loads_device,volumes_device,sout)
    default.check()
    batch.check()
    stream.check()
    scale=SUPPORT**len(derivative)
    np.testing.assert_allclose(default.numpy()*scale,value*scale,rtol=budget,atol=budget)
    np.testing.assert_array_equal(batch.numpy(),default.numpy())
    np.testing.assert_array_equal(stream.values.numpy(),default.numpy())
    expected=weights.T@(volumes[:,None]*loads)
    for out in (eout,sout):
        np.testing.assert_allclose(out.numpy()[:,0,:]*scale,expected*scale,rtol=budget,atol=budget)
    np.testing.assert_allclose(np.sum(eout.numpy()[:,0,:]*stored)*scale,
        np.sum(default.numpy()*loads*volumes[:,None])*scale,rtol=budget,atol=budget)

    updated=arr((2*stored)[:,None,:])
    ev.update_coefficients_device(updated)
    with pytest.raises(ValueError,match='stale'):
        default.check()
    default.launch()
    default.check()
    np.testing.assert_allclose(default.numpy()*scale,2*value*scale,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_constant_field_joint_differentials(device,precision,budget,oracle):
    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    centers=np.array([[0.,0.],[.375,.0625]],dtype=precision)
    positions=np.array([[15,8],[12,9],[13,6],[16,-2],[3,0],[50,12]],dtype=precision)*SPACING
    h=np.full(len(positions),SUPPORT,dtype=precision)
    g,s,_,_,_,q,support=inputs(centers,[RADIUS,RADIUS],positions,h,precision,device)
    coefficients=np.array([[.875,-.25],[.375,.75]],dtype=precision)
    f=PolynomialField.constant(g,arr(coefficients))
    ev=FieldEvaluator(f,differential=True,hessian=True,precision=precision,device=device,search=s)
    batch=ev.prepare_device(q,support,pair_capacity=2*len(q),transpose=True)
    stream=ev.prepare_streamed_device(q,support,query_capacity=3,pair_capacity=6,transpose=True)
    grad=np.array([[disc_gradient(c,RADIUS,x,SUPPORT,128) for c in centers] for x in positions])
    hess=np.array([[disc_hessian(c,RADIUS,x,SUPPORT,128) for c in centers] for x in positions])
    expected_G=np.einsum('nex,ec->ncx',grad,coefficients)
    expected_H=np.einsum('nexy,ec->ncxy',hess,coefficients)
    expected={
        'gradient':expected_G, 'laplacian':np.trace(expected_H,axis1=-2,axis2=-1),
        'hessian':expected_H,'curl':expected_G[:,1,0]-expected_G[:,0,1],
        'divergence':expected_G[:,0,0]+expected_G[:,1,1]}
    loads={
        'gradient':arr(np.tile([[.25,-.5],[.625,.75]],(len(q),1,1))),
        'laplacian':arr(np.tile([[.0625,-.125]],(len(q),1))),
        'curl':arr(np.full(len(q),.5))}
    volumes=arr(np.linspace(.125,.375,len(q)))
    out,other=wp.empty_like(f.coefficients),wp.empty_like(f.coefficients)
    batch.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    stream.transpose_device(loads,volumes,other)
    batch.check()
    stream.check()
    for name,truth in expected.items():
        order=2 if name in ('hessian','laplacian') else 1
        for action in (batch,stream):
            np.testing.assert_allclose(action.results[name].numpy()*SUPPORT**order,truth*SUPPORT**order,
                                       rtol=budget,atol=budget)
    work=sum(np.sum(truth*loads[name].numpy()*volumes.numpy().reshape((-1,)+(1,)*(truth.ndim-1)))
             for name,truth in expected.items() if name in loads)
    for adjoint in (out,other):
        np.testing.assert_allclose(np.sum(adjoint.numpy()[:,0,:]*coefficients)*SUPPORT**2,
                                   work*SUPPORT**2,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_bound_fields_with_repeated_requests(device,precision,budget):
    from warpSPHBoundaries.fluxbridge import DeviceAdjacency,Evaluator,Request

    real=getattr(wp,precision)
    arr=lambda value: wp.array(value,dtype=real,device=device)
    center=[0.,0.]
    x=np.array([[.234375,.125],[.21875,.09375],[1.,0.]],dtype=precision)
    h=np.full(len(x),SUPPORT,dtype=precision)
    g,s,_,_,_,q,support=inputs([center],[RADIUS],x,h,precision,device)
    r=Request((0,0),(0,))
    ev=Evaluator(g,(r,r),precision=precision,device=device,search=s)
    adj=DeviceAdjacency(s,len(q),len(q),precision=precision,build_reverse=True)
    adj.update(q,support)
    batch=ev.bind_device(adj)
    values=arr([[.75,-.25]])
    out=wp.empty((len(q),2,2),dtype=real,device=device)
    status=wp.empty(1,dtype=int,device=device)
    batch.interpolate_device(values,out=out,status=status)
    batch.check()
    grad=np.array([disc_gradient(center,RADIUS,p,SUPPORT,128)[0] for p in x])
    expected=grad[:,None]*values.numpy()
    np.testing.assert_allclose(out.numpy()[:,0,:]*SUPPORT,expected*SUPPORT,atol=budget,rtol=budget)
    np.testing.assert_array_equal(out.numpy()[:,0,:],out.numpy()[:,1,:])
    loads=np.tile([[.5,-.75],[.375,.125]],(len(q),1,1))
    volumes=np.array([.125,.25,.375])
    target=wp.empty_like(values)
    batch.transpose_device(arr(loads),arr(volumes),target,status=status)
    batch.check()
    np.testing.assert_allclose(target.numpy()[0]*SUPPORT,
                               (grad*volumes)@loads.sum(axis=1)*SUPPORT,atol=budget,rtol=budget)
