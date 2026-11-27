"""Independent accuracy checks of the ten live cubic-resistance moments."""
from functools import lru_cache
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge.contract import monomials
from warpSPHBoundaries.fluxbridge._triangle_interval import functions
from test_resident_search import DEVICES,TYPES


@lru_cache(None)
def kernel(precision):
    api=functions(precision);real,vec=api.real,api.vec
    @wp.kernel(module='unique',enable_backward=False)
    def evaluate(vertices:wp.array(dtype=vec),queries:wp.array(dtype=vec),h:real,out:wp.array2d(dtype=real)):
        row=wp.tid();total=api.moments();valid=bool(True)
        for face in range(3):
            p=(vertices[face]-queries[row])/h;q=(vertices[(face+1)%3]-queries[row])/h
            valid=valid and api.eligible(p,q)
            total=total+api.edge(p,q)
        for j in range(10):
            out[row,j]=total[j]
            if not valid:out[row,j]=real(wp.nan)
    return evaluate


@lru_cache(None)
def nodes(order):
    z,w=np.polynomial.legendre.leggauss(order);u=(z+1)/2;w=w/2
    a,b=np.meshgrid(u,u,indexing='ij');wa,wb=np.meshgrid(w,w,indexing='ij')
    return np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1),wa*wb*(1-a)


@lru_cache(None)
def fixture(precision,case,scale):
    v=np.array([[0.,0.],[1.,0.],[.2,.03]],dtype=precision)
    if case=='small':v=np.array([[0.,0.],[.3,0.],[.06,.24]],dtype=precision)
    if case=='rotated':v=(v@np.array([[.8,-.6],[.6,.8]],dtype=precision)).astype(precision)
    a=.24+.02*(np.arange(32)%8);b=.24+.04*(np.arange(32)//8)
    q=np.vstack((v.mean(0,dtype=np.dtype(precision)),np.column_stack((1-a-b,a,b))@v)).astype(precision)
    return (v*scale).astype(precision),(q*scale).astype(precision)


@lru_cache(None)
def reference(precision,case,scale,order):
    v,q=fixture(precision,case,scale);v=v.astype(float)/scale;q=q.astype(float)/scale
    bary,weight=nodes(order);points=bary@v
    jac=abs(np.linalg.det((v[1:]-v[0]).T));out=[]
    for query in q:
        x=points-query;r=np.linalg.norm(x,axis=-1)
        W=7/np.pi*np.maximum(1-r,0)**4*(1+4*r)
        out.append([np.sum(weight*jac*W*x[:,:,0]**a*x[:,:,1]**b) for a,b in monomials(2,3)])
    return np.array(out)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('case',['thin','rotated','small'])
@pytest.mark.parametrize('scale',[1.,.5])
def test_ten_moments_against_area_integral(device,precision,budget,case,scale):
    api=functions(precision);v,q=fixture(precision,case,scale)
    vertices=wp.array(np.pad(v,((0,0),(0,1))),dtype=api.vec,device=device)
    queries=wp.array(np.pad(q,((0,0),(0,1))),dtype=api.vec,device=device)
    out=wp.empty((len(q),10),dtype=api.real,device=device)
    wp.launch(kernel(precision),len(q),inputs=[vertices,queries,api.real(scale),out],device=device)
    actual=out.numpy();truth=reference(precision,case,scale,512);lo=reference(precision,case,scale,256)
    assert np.max(abs(lo-truth)/(1+abs(truth)))<1e-10
    assert np.isfinite(actual).all()
    assert np.max(abs(actual-truth)/(1+abs(truth)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('case',['thin','rotated','small'])
def test_point_p0_action_work_updates_and_guards(device,precision,budget,case,monkeypatch):
    from types import SimpleNamespace
    from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial
    from warpSPHBoundaries.fluxbridge._device_material_direct import kernels
    from test_triangle_primals import material_oracle
    from test_resident_search import search_for,block
    api=functions(precision);device=wp.get_device(device)
    v,q=fixture(precision,case,1.);q=q[[0,13,32]]
    D=np.array([[[1+.07*j,.08],[.08,.7+.03*j]] for j in range(10)],dtype=precision)
    us=np.array([[[.1,-.2]]],dtype=precision)
    u=np.array([[.3,-.2],[.1,.4],[-.2,.1]],dtype=precision);mass=np.array([.7,.5,1.2],dtype=precision)
    g=Geometry(wp.array(v[None],dtype=api.real,device=device),2);search,grid=search_for(g,q,np.ones(3,dtype=precision))
    dw=wp.array(D[None],dtype=api.real,device=device);sw=wp.array(us,dtype=api.real,device=device)
    owner=ResistanceMaterial(g,dw,sw,resistance_degree=3,velocity_degree=0,precompute=False).compile(precision=precision,device=device,search=search)
    qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=api.vec,device=device);h=wp.ones(3,dtype=api.real,device=device)
    b=owner.prepare_device(qw,h,pair_capacity=5)
    uw=wp.array(u,dtype=api.real,device=device);mw=wp.array(mass,dtype=api.real,device=device)
    def apply():b.apply_device(uw,mw)
    apply();b.check()
    pointers=[x.ptr for x in (b.force,b.reaction,b.power,b.batch.moments,b.batch.work,b.batch.pairs)]
    for changed in (False,True):
        controls=np.zeros_like(us) if changed else us
        if changed:
            zero=wp.zeros_like(sw);owner.update_device(dw,zero)
            with pytest.raises(ValueError,match='stale'):b.check()
            if device.is_cuda:
                with wp.ScopedCapture(device=device) as capture:apply()
                with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(capture.graph)
            else:
                with monkeypatch.context() as patch:block(patch,device,True);apply()
        b.check()
        expected=[material_oracle(v,D,controls[0],point,velocity,np.zeros((2,2)),float(m),'w2',512,rd=3,vd=0)
                  for point,velocity,m in zip(q,u,mass)]
        for array,index in [(b.force,0),(b.power,3)]:
            ref=np.array([x[index] for x in expected]);actual=array.numpy()
            assert np.max(abs(actual-ref)/(1+abs(ref)))<=budget
        reaction=sum(x[2] for x in expected)
        assert np.max(abs(b.reaction.numpy()[0]-reaction)/(1+abs(reaction)))<=budget
        np.testing.assert_allclose(b.force.numpy().sum(0)+b.reaction.numpy()[0].sum(0),0,atol=budget)
        physical_work=np.sum(b.force.numpy().astype(float)*u)+np.sum(b.reaction.numpy().astype(float)*controls)
        power=b.power.numpy().astype(float).sum()
        assert abs(physical_work+power)/(1+abs(power))<=budget
        assert abs(float(b.dissipation.numpy()[0])-power)/(1+abs(power))<=budget
        assert np.all(b.power.numpy()>=-budget)
        np.testing.assert_array_equal(b.batch.pairs.numpy()[3:],0)
        assert pointers==[x.ptr for x in (b.force,b.reaction,b.power,b.batch.moments,b.batch.work,b.batch.pairs)]
    bad=wp.full(3,-1,dtype=api.real,device=device);b.apply_device(uw,bad)
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.force.numpy()).all()
    apply();b.check()
    mw.zero_();apply();b.check()
    for array in (b.force,b.reaction,b.power,b.dissipation):np.testing.assert_array_equal(array.numpy(),0)
