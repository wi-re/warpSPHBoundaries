"""Exact tetrahedral cumulative profiles and host-prepared sample rules."""
from fractions import Fraction as F
from math import comb
import numpy as np
from ..edge.kernels import KERNELS
from ..curvbound.kernels import KERNELS as SHAPES
from ..edge.np2d import cheb_coeffs
from .contract import Request
from .quadrature_plan import gauss_rule

class QuadratureData:
    def __init__(self, dimension, requests, kernel, measure="volume", compact=False):
        if dimension != 3 or measure != "volume":
            raise ValueError("tet quadrature requires 3D volume tetrahedra")
        if kernel not in ("w2", "w4", "w6", "cubic"): raise ValueError("unsupported kernel")
        self.requests, self.kernel = tuple(requests), kernel
        self.profiles = []; self.metadata = []; self.coefficients = []; self.constants = []; self.inner_scaled=[]
        def term(alpha, order, sign):
            key = (sum(alpha), order)
            if key not in self.profiles: self.profiles.append(key)
            return [*alpha, self.profiles.index(key), sign]
        for req in self.requests:
            if not isinstance(req, Request) or len(req.alpha) != 3: raise ValueError("request dimension mismatch")
            a, ds = req.alpha, req.derivative
            if not ds: row = term(a, 0, 1) + [0,0,0,-1,0]
            elif len(ds) == 1:
                row = term(tuple(v+int(j == ds[0]) for j,v in enumerate(a)), 1, -1) + [0,0,0,-1,0]
            else:
                i,j = ds
                row = term(tuple(v+int(k == i)+int(k == j) for k,v in enumerate(a)), 2, 1)
                row += term(a, 1, 1) if i == j else [0,0,0,-1,0]
            self.metadata.append(row)
        pieces = KERNELS[kernel].pieces
        self.bounds = [(float(lo), float(hi)) for lo,hi,_ in pieces]
        ratio = SHAPES[kernel].c3_pi / SHAPES[kernel].c2_pi
        for degree, order in self.profiles:
            cumulative = F(0); polys = []
            for lo,hi,coeff in pieces:
                poly = {}
                for n,c in enumerate(coeff):
                    factor = 1 if order == 0 else n if order == 1 else n*(n-2)
                    if not c or not factor: continue
                    power = n-2*order+degree+3
                    assert power > 0
                    poly[power] = poly.get(power, F(0)) + c*factor*ratio/power
                poly[0] = cumulative-sum(c*lo**n for n,c in poly.items())
                cumulative = sum(c*hi**n for n,c in poly.items())
                if lo==0:
                    assert all(n>=3 or not c for n,c in poly.items())
                    regular={n-3:c for n,c in poly.items() if c}
                    self.inner_scaled.append([float(c)/np.pi for c in cheb_coeffs(regular,hi)])
                shifted = {j:sum(c*comb(n,j)*lo**(n-j) for n,c in poly.items() if n >= j)
                           for j in range(max(poly)+1)}
                polys.append([float(c)/np.pi for c in cheb_coeffs(shifted,hi-lo)])
            self.coefficients.append(polys); self.constants.append(float(cumulative)/np.pi)

    def arrays(self):
        return dict(f=np.empty((0,9),np.int32), dep=np.empty((0,9),np.int32), fr=np.empty(0),
            b=np.empty((0,5),np.int32), br=np.empty(0), v=np.empty((0,7),np.int32), vr=np.empty(0),
            terms=np.empty((0,3)), offsets=np.zeros(len(self.requests)+1,np.int32))

def angular_samples(facets,query,h,kernel,nodes):
    """Host panel preparation; no input-independent truncation of distant faces."""
    x,gw = gauss_rule(nodes).T
    uu=[]; rr=[]; ww=[]; total=0; knots=(.5,1.) if kernel == "cubic" else (1.,)
    for face in (facets-query)/h:
        normal=np.cross(face[1]-face[0],face[2]-face[0]); normal/=np.linalg.norm(normal)
        d=np.dot(normal,face[0]); c0=abs(d)
        if c0 == 0: continue
        sign0=np.sign(d)
        for av,bv in zip(face,np.roll(face,-1,axis=0)):
            tangent=(bv-av)/np.linalg.norm(bv-av); outward=np.cross(tangent,normal)
            z=np.dot(outward,av); c=abs(z)
            if c == 0: continue
            sign=np.sign(z); s0=np.dot(tangent,av); s1=np.dot(tangent,bv)
            for side in (-1,1):
                a=max(s0,0.) if side == 1 else max(-s1,0.)
                end=max(s1,0.) if side == 1 else max(-s0,0.)
                while a < end:
                    b=min(end,max(2*a,c))
                    for R in knots:
                        if R*R > c0*c0+c*c:
                            cut=np.sqrt(max(0.,R*R-c0*c0-c*c))
                            if a < cut < b: b=cut
                    left=np.arctan2(a,c); right=np.arctan2(b,c); half=(right-left)/2
                    phi=(left+right)/2+half*x
                    sn=np.sin(phi)*side; cs=np.cos(phi)
                    directions=sign*outward*cs[:,None]+tangent*sn[:,None]
                    maxrho=c/cs
                    # The radial breakpoints are common to every azimuth node;
                    # only the last interval is clipped by its edge radius.
                    # Vectorize the whole azimuth rule instead of a Python
                    # loop allocating one array per individual Gauss node.
                    rho=0.; last=float(max(maxrho))
                    exterior=np.sqrt((1-c0)*(1+c0)) if c0 < 1 else 0.
                    while rho < last:
                        outer=c0 >= 1 or rho >= exterior
                        high=last if outer else min(last,max(2*rho,c0))
                        for R in knots:
                            if R > c0:
                                cut=np.sqrt((R-c0)*(R+c0))
                                if rho < cut < high: high=cut
                        active=maxrho > rho
                        top=np.minimum(high,maxrho[active])
                        t0=np.arctan2(rho,c0); t1=np.arctan2(top,c0); dh=(t1-t0)/2
                        keep=dh > 0
                        if np.any(keep):
                            e=directions[active][keep]; pw=gw[active][keep]
                            dh=dh[keep]; t1=t1[keep]
                            total+=len(e)*nodes
                            if total > 2_000_000: raise ValueError("tet quadrature sample budget exceeded")
                            theta=(t0+t1[:,None])/2+dh[:,None]*x
                            st=np.sin(theta); ct=np.cos(theta)
                            uu.append((normal[None,None,:]*(sign0*ct[:,:,None])+e[:,None,:]*st[:,:,None]).reshape(-1,3))
                            rr.append((np.ones_like(ct) if outer else c0/ct).ravel())
                            ww.append((sign0*sign*half*pw[:,None]*dh[:,None]*gw[None,:]*st).ravel())
                        rho=high
                    a=b
    if not rr: return np.empty((0,3)),np.empty(0),np.empty(0)
    return np.concatenate(uu),np.concatenate(rr),np.concatenate(ww)

def prepared_samples(facets,query,h,kernel,nodes,*,angular_rule=None):
    """Use the regular potential directly on moderate near-plane triangles."""
    normalized=(facets-query)/h
    ab=normalized[:,1]-normalized[:,0];ac=normalized[:,2]-normalized[:,0]
    raw=np.cross(ab,ac);jacobian=np.linalg.norm(raw,axis=1);normal=raw/jacobian[:,None]
    distance=np.sum(normal*normalized[:,0],axis=1)
    span=np.maximum(np.maximum(np.linalg.norm(ab,axis=1),np.linalg.norm(ac,axis=1)),
                    np.linalg.norm(normalized[:,2]-normalized[:,1],axis=1))
    direct=(distance!=0)&(abs(distance)<=1e-12)&(span<=4)
    u,r,w=(angular_samples if angular_rule is None else angular_rule)(facets[~direct],query,h,kernel,nodes)
    if not np.any(direct):return u,r,w,np.zeros(len(r),np.int32)
    directions=[u];radii=[r];weights=[w];kinds=[np.zeros(len(r),np.int32)]
    x,gw=gauss_rule(nodes).T;a=(x[:,None]+1)/2;b=(x[None,:]+1)/2
    for i in np.flatnonzero(direct):
        y=normalized[i,0]+a[:,:,None]*ab[i]+((1-a)*b)[:,:,None]*ac[i]
        radius=np.linalg.norm(y,axis=2)
        directions.append((y/radius[:,:,None]).reshape(-1,3));radii.append(radius.ravel())
        weights.append((jacobian[i]*distance[i]*(1-a)*gw[:,None]*gw[None,:]/4).ravel())
        kinds.append(np.ones(radius.size,np.int32))
    return np.concatenate(directions),np.concatenate(radii),np.concatenate(weights),np.concatenate(kinds)

def disjoint(facets, query, h):
    vertices=facets.reshape(-1,3)
    gap=np.maximum(np.maximum(vertices.min(axis=0)-query,query-vertices.max(axis=0)),0)/h
    padding=64*np.finfo(float).eps*(np.max(abs((vertices-query)/h))+1)
    if np.linalg.norm(gap) > 1+padding: return True
    normalized=(facets-query)/h
    sides=[]; nearest=np.inf; condition=1.
    for a,b,c in normalized:
        ab,ac=b-a,c-a; matrix=np.stack([ab,ac],axis=-1)
        cond=np.linalg.cond(matrix); condition=max(condition,cond)
        n=np.cross(ab,ac); n/=np.linalg.norm(n); d=np.dot(n,a); sides.append(d)
        uv=np.linalg.lstsq(matrix,d*n-a,rcond=None)[0]
        bary_margin=64*np.finfo(float).eps*cond
        if np.min(uv) >= -bary_margin and sum(uv) <= 1+bary_margin:
            distance=abs(d)
        else:
            distance=np.inf
            for u,v in ((a,b),(b,c),(c,a)):
                edge=v-u;t=np.clip(-np.dot(u,edge)/np.dot(edge,edge),0,1)
                distance=min(distance,np.linalg.norm(u+t*edge))
        nearest=min(nearest,distance)
    padding*=condition
    if min(sides) >= -padding: return False
    return nearest > 1+padding

COMMON=r'''
using T=SCALAR;
#define FB_LOAD(...) (*wp::address(__VA_ARGS__))
auto power=[](T x,int n) {T value=1;for(int k=0;k<n;++k)value=value*x;return value;};
'''

INTEGRATE=r'''
T total=0,residual=0;
for(int k=first;k<last;++k) {
    auto u=FB_LOAD(plan.directions,k);T value=0;
    for(int t=0;t<2;++t) {
        int off=5*t,index=FB_LOAD(plan.requests,column,off+3);
        if(index>=0) {
            T weighted=FB_LOAD(plan.weights,k)*FB_LOAD(plan.profiles,FB_LOAD(plan.profile_index,k),index);
            value+=T(FB_LOAD(plan.requests,column,off+4))*power(u[0],FB_LOAD(plan.requests,column,off))*
                power(u[1],FB_LOAD(plan.requests,column,off+1))*power(u[2],FB_LOAD(plan.requests,column,off+2))*weighted;
        }
    }
    T next=total+value;
    residual+=(wp::abs(total)>=wp::abs(value))?((total-next)+value):((value-next)+total);
    total=next;
}
return total+residual;
#undef FB_LOAD
'''

def arrays(data):
    width=max((len(c) for profiles in data.coefficients for c in profiles),default=1)
    coefficients=np.zeros((len(data.profiles),len(data.bounds),width));lengths=np.zeros(coefficients.shape[:2],np.int32)
    for i,profiles in enumerate(data.coefficients):
        for j,c in enumerate(profiles):coefficients[i,j,:len(c)]=c;lengths[i,j]=len(c)
    inner=np.zeros((len(data.profiles),width));inner_lengths=[]
    for i,c in enumerate(data.inner_scaled):inner[i,:len(c)]=c;inner_lengths.append(len(c))
    return (np.array(data.metadata,np.int32).reshape(-1,10),coefficients,lengths,np.array(data.bounds),np.array(data.constants),inner,np.array(inner_lengths,np.int32))
