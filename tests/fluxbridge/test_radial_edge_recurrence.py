"""Isolate the production radial primitive from material-profile cancellation.

Quadrature and host arrays are independent test oracles, never runtime inputs
other than the explicitly constructed endpoint buffers.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge._triangle_interval_collection import radial_source
from test_resident_search import DEVICES

POWERS=(1,3,5,7,9,11)


@lru_cache(None)
def radial_kernel():
    vec=wp.vec3;real=wp.float32
    source=radial_source('float32',9,POWERS)
    for i,n in enumerate(POWERS):
        for j in range(10):
            source+=f'*(T*)((char*)out.data+slot*out.strides[0]+{10*i+j}*out.strides[1])=mu{n}[{j}];\n'
    @wp.func_native(source)
    def radial(p:vec,q:vec,out:wp.array2d(dtype=real),slot:int): ...
    @wp.kernel(module='unique',enable_backward=False)
    def evaluate(p:wp.array(dtype=vec),q:wp.array(dtype=vec),out:wp.array2d(dtype=real)):
        row=wp.tid();radial(p[row],q[row],out,row)
    return evaluate


def endpoints():
    # One edge of an ordinary right triangle: interior, near-vertex, and
    # exterior queries. Last two straddle rho=2, without changing the mesh.
    queries=[(.25,.2),(.000025,-.007),(-.01,.01),(.05,-.02),(-.1,.05),
             (-.1239,.02),(-.1243,.02),(-.4,.2)]
    pairs=[]
    for query in queries:
        p=-np.array(query);q=np.array((1.,0.))-query
        for rotation in (np.eye(2),np.array([[.8,-.6],[.6,.8]])):
            for sign in (1.,-1.):
                pp=p@rotation*sign;qq=q@rotation*sign
                pairs.extend([(pp,qq),(qq,pp)])
    p,q=np.array(pairs,dtype=np.float32).transpose(1,0,2)
    return np.pad(p,((0,0),(0,1))),np.pad(q,((0,0),(0,1)))


def oracle(p,q,order):
    t,w=np.polynomial.legendre.leggauss(order)
    basis=np.polynomial.legendre.legvander(t,9)
    rows=[]
    for lo,hi in zip(p.astype(float),q.astype(float)):
        x=(lo+hi)/2+t[:,None]*(hi-lo)/2;r=np.linalg.norm(x,axis=1)
        rows.append(np.array([(w*r**n)@basis for n in POWERS]))
    return np.array(rows)


@pytest.mark.parametrize('device',DEVICES)
def test_fp32_radial_moments_on_vertex_and_exterior_edges(device,record_property):
    p,q=endpoints();out=wp.empty((len(p),60),dtype=wp.float32,device=device)
    wp.launch(radial_kernel(),len(p),inputs=[wp.array(p,dtype=wp.vec3,device=device),
              wp.array(q,dtype=wp.vec3,device=device),out],device=device)
    truth=oracle(p,q,1024);coarse=oracle(p,q,512)
    rmax=np.maximum(np.linalg.norm(p.astype(float),axis=1),np.linalg.norm(q.astype(float),axis=1))
    scale=rmax[:,None,None]**np.array(POWERS)[None,:,None]
    assert np.max(abs(truth-coarse)/scale)<1e-10,'oracle did not converge'
    actual=out.numpy().reshape(len(p),len(POWERS),10)
    error=abs(actual-truth)/scale
    record_property('normalized_moment_error',float(error.max()))
    for i,n in enumerate(POWERS):record_property(f'radial_{n}_error',float(error[:,i,:].max()))
    assert np.isfinite(actual).all()
    # Isolated scalar error budget, tighter than the 1e-5 physical budget.
    assert error.max()<1e-6,(np.unravel_index(error.argmax(),error.shape),error.max())


def test_exact_residual_laurent_identity_and_far_box_bounds():
    path=Path(__file__).resolve().parents[2]/'scripts/bench/fluxbridge_recurrence_bound.py'
    spec=importlib.util.spec_from_file_location('recurrence_bound',path)
    proof=importlib.util.module_from_spec(spec);spec.loader.exec_module(proof)
    for n in POWERS:
        proof.residual_identity(n)
        # A whole box, not agreement at its midpoint. The full-domain cover is
        # reproduced by the explicit certificate driver rather than every test.
        answer=proof.enclose((.1,.101,.1,.101),n,proof.matrices(n))
        assert answer is not None and answer[0]<2**-26
    assert proof.excluded((.95,1.,1.95,2.))
    assert not proof.excluded((.1,.2,.1,.2))
