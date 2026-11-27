"""Independent edge-profile checks for the retained ordinary W6 failure.

Host arrays/quadrature are diagnostic oracles. They are never runtime profile
preparation or dependencies of FluxBridge execution.
"""
from fractions import Fraction as F
from functools import lru_cache
import json
from math import comb, factorial
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.edge.kernels import KERNELS
from warpSPHBoundaries.fluxbridge._triangle_interval_collection import radial_source
from warpSPHBoundaries.fluxbridge._triangle_material_reference import (
    _cap_preparation, _mean_source, _first_source, _higher_profile_source,
)
from test_resident_search import DEVICES,TYPES,search_for
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial
from test_triangle_primals import material_oracle


def profile(k,ray):
    beta=(lambda n,k:F(factorial(n+k+1)*factorial(9-k),factorial(n+11))) if ray else (lambda n,k:F(1,n+k+2))
    block=KERNELS['w6'].blocks[0]
    return beta, {n:c*beta(n,k) for n,c in enumerate(block.coeffs) if c}


@lru_cache(None)
def edge_kernel(k,ray):
    beta,_=profile(k,ray);block=KERNELS['w6'].blocks[0]
    code=radial_source('float32',9,[7,9,11],shared_width=64)
    code+='auto power=[](T x,int n){T y=T(1);for(int i=0;i<n;++i)y*=x;return y;};'
    code+=_cap_preparation('float32')
    code+=_mean_source(block,9,beta,fixed_degree=k)
    code+=_first_source(block,9,beta,fixed_degree=k)
    code+=_mean_source(block,9,beta,True,fixed_degree=k)
    code+=_first_source(block,9,beta,True,fixed_degree=k)
    names=['collected_mean(k)','collected_first_raw(k)','collected_second_raw(k)','collected_third_raw(k)']
    for m in range(4,10):
        code+=_higher_profile_source(block,beta,k,m)
        names.append(f'collected_raw{m}()')
    code+=f'constexpr int k={k};'
    for m,name in enumerate(names):
        code+=f'out[row*10+{m}]='+ (name if m<4 else f'(C<=A?{name}:T(0))')+';'
    code=code.replace('FMA','::fmaf')
    @wp.func_native(code)
    def primitive(p:wp.vec3,q:wp.vec3,out:wp.array(dtype=wp.float32),row:int): ...
    @wp.kernel(module='unique',enable_backward=False)
    def run(p:wp.array(dtype=wp.vec3),q:wp.array(dtype=wp.vec3),out:wp.array(dtype=wp.float32)):
        row=wp.tid();primitive(p[row],q[row],out,row)
    return run


def endpoints():
    fixture=Path(__file__).resolve().parents[1]/'fixtures/fluxbridge/w6_regular_p3.json'
    data=json.loads(fixture.read_text());vertices=np.array(data['vertices'],dtype=np.float32)
    query=np.array(data['queries'][23],dtype=np.float32);vertices-=query
    pairs=[]
    for i in range(3):
        a,b=vertices[i],vertices[(i+1)%3];d=b-a;length=np.sqrt(d@d);t=d/length
        lo=t@a;height=t[1]*a[0]-t[0]*a[1]
        cut=np.sqrt((np.float32(1)-abs(height))*(np.float32(1)+abs(height)))
        lower=max(lo,-cut);upper=min(lo+length,cut)
        p=a+(lower-lo)/length*d;q=a+(upper-lo)/length*d
        pairs.extend([(p,q),(q,p)])
    p,q=np.array(pairs,dtype=np.float32).transpose(1,0,2)
    return np.pad(p,((0,0),(0,1))),np.pad(q,((0,0),(0,1)))


def oracle(p,q,k,ray,order):
    _,coeffs=profile(k,ray)
    # Exact shift into 1-r before rounding: avoids cancellation in the oracle's
    # own W6 polynomial near r=1. This is not an uploaded runtime table.
    shifted=[float(sum(c*comb(n,j)*(-1)**j for n,c in coeffs.items() if n>=j)) for j in range(12)]
    t,w=np.polynomial.legendre.leggauss(order);answer=[];eligible=[]
    for a,b in zip(p.astype(float),q.astype(float)):
        mid=(a+b)/2;half=(b-a)/2;L=np.linalg.norm(half);tangent=half/L
        x=mid+t[:,None]*half;r=np.linalg.norm(x,axis=1);s=x@tangent
        g=np.polynomial.polynomial.polyval(1-r,shifted)
        answer.append([w@(s**m*g) for m in range(10)])
        eligible.append(mid@mid<=half@half)
    return np.array(answer),np.array(eligible)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('k',[0,4,9])
@pytest.mark.parametrize('ray',[False,True],ids=['query','bernstein-ray'])
def test_w6_collected_edge_primitives(device,k,ray,record_property):
    p,q=endpoints();out=wp.empty(len(p)*10,dtype=wp.float32,device=device)
    wp.launch(edge_kernel(k,ray),len(p),inputs=[wp.array(p,dtype=wp.vec3,device=device),wp.array(q,dtype=wp.vec3,device=device),out],device=device,block_dim=64)
    actual=out.numpy().reshape(len(p),10)
    truth,long=oracle(p,q,k,ray,512);coarse,_=oracle(p,q,k,ray,256)
    assert abs(truth-coarse).max()<1e-12
    mask=np.ones_like(actual,dtype=bool);mask[~long,4:]=False
    error=abs(actual-truth)/(1+abs(truth))
    record_property('primitive_error',float(error[mask].max()))
    # Tight isolated budget; downstream physical actions retain their 1e-5 gate.
    assert error[mask].max()<3e-7,(k,ray,error)
    if k==4 and not ray:
        record_property('diagonal_mean_error',float(error[2,0]))
        assert error[2,0]<1e-8


@lru_cache(None)
def benchmark_witness_reference(precision):
    path=Path(__file__).resolve().parents[1]/'fixtures/fluxbridge/w6_regular_p3.json'
    data=json.loads(path.read_text())
    v,D,c,q,u=[np.asarray(data[key],dtype=precision).astype(float) for key in ('vertices','resistance','skeleton','queries','velocity')]
    mass=float(np.asarray(data['mass'],dtype=precision));truth=[]
    for point,velocity in zip(q,u):
        args=(v,D,c,point,velocity,np.zeros((2,2)),mass,'w6')
        lo=material_oracle(*args,360);hi=material_oracle(*args,512)
        assert max(float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(lo,hi))<1e-11
        truth.append(hi)
    return data,truth


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
@pytest.mark.parametrize('selection',['single','all32'])
def test_regular_w6_benchmark_witness(device,precision,budget,precompute,selection,record_property):
    """Retain the actual scaling element's single-query and 32-query failures.

    This is an ordinary input regression, not a new stress or thin-mesh gate.
    """
    data,refs=benchmark_witness_reference(precision)
    v,D,c,q,u=[np.asarray(data[key],dtype=precision) for key in ('vertices','resistance','skeleton','queries','velocity')]
    ids=[23] if selection=='single' else list(range(32));q=q[ids];u=u[ids]
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    geometry=Geometry(wp.array(v[None],dtype=real,device=device),2);search,_=search_for(geometry,q,np.ones(len(q),dtype=precision))
    owner=ResistanceMaterial(geometry,wp.array(D[None],dtype=real,device=device),wp.array(c[None],dtype=real,device=device),resistance_degree=3,velocity_degree=3,precompute=precompute).compile(kernel='w6',precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),wp.ones(len(q),dtype=real,device=device),pair_capacity=len(q)+1)
    b.apply_device(wp.array(u,dtype=real,device=device),wp.full(len(q),data['mass'],dtype=real,device=device));b.check()
    actual=(b.force.numpy(),b.reaction.numpy()[0],b.power.numpy())
    expected=(np.stack([refs[i][0] for i in ids]),sum(refs[i][2] for i in ids),np.array([refs[i][3] for i in ids]))
    errors={name:float(np.max(abs(a-z)/(1+abs(z)))) for name,a,z in zip(('force','reaction','power'),actual,expected)}
    for name,error in errors.items():record_property(name+'_error',error)
    assert max(errors.values())<=budget,errors


def test_cap_remainder_uniform_truncation_bound():
    """Absolute primitive bound on the stated chart, separate from rounding."""
    from warpSPHBoundaries.fluxbridge.triangle_plan import primitive
    bound=F(0);block=KERNELS['w6'].blocks[0]
    for degree in range(10):
        for ray in (False,True):
            for k in range(degree+1):
                beta=(lambda n:F(factorial(n+k+1)*factorial(degree-k),factorial(n+degree+2))) if ray else (lambda n:F(1,n+k+2))
                for m in (0,2):
                    _,c=primitive({n:a*beta(n) for n,a in enumerate(block.coeffs) if a},m)
                    bound=max(bound,sum(abs(a) for a in c.values()))
    assert bound==F(8627,16)
    # t^2<=1/4, r>=1/2 and opposite endpoint signs imply
    # (abs(t0)+abs(t1))/L<=4. Remainder starts at t^(2*(6+count)+1).
    assert 4*bound*F(1,4)**18/F(37)/F(3,4)<F(12,10**10)
    assert 4*bound*F(1,4)**30/F(61)/F(3,4)<F(41,10**18)
