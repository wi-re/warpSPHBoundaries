"""Finite regularized Morris primitives, eta²=1/400 of squared support.

Polynomial division leaves only 1/(r²+eta²) and r/(r²+eta²).
Their scalar Green flux uses a region-reduced dilogarithm. The fixed Bernoulli
polynomial follows by integrating w/(exp(w)-1), not profile fitting or sampled
integration. Weighted anisotropic moments use elementary angular fluxes.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, pi, log1p, atan, sqrt
from types import SimpleNamespace
import warp as wp

ETA2=F(1,400)


@lru_cache(None)
def decomposition(kernel):
    from ..edge.kernels import KERNELS
    rows=[]
    for block in KERNELS[kernel].blocks:
        poly={};rem=[F(0),F(0)]
        for n,c in enumerate(block.coeffs):
            if not n or not c:continue
            value=n*c;k=n
            while k>=2:
                poly[k-2]=poly.get(k-2,F(0))+value
                value*=-ETA2;k-=2
            rem[k]+=value
        rows.append((block.R,tuple((n,c) for n,c in sorted(poly.items()) if c),*rem))
    return tuple(rows)


def full_moment(alpha,kernel):
    if any(x%2 for x in alpha):return 0.
    d=sum(alpha);e=sqrt(float(ETA2));result=0.
    for radius,poly,a,b in decomposition(kernel):
        R=float(radius)
        radial=sum(float(c)*R**(n+d+2)/(n+d+2) for n,c in poly)
        q0=.5*log1p(R*R/float(ETA2));q1=R-e*atan(R/e)
        if d==2:
            q0=R*R/2-float(ETA2)*q0
            q1=R**3/3-float(ETA2)*q1
        result+=radial+float(a)*q0+float(b)*q1
    return (2 if d==0 else 1)*result


def bernoulli_coefficients(count):
    # B_n from sum binom(n+1,k) B_k=0; only exact compiler integers/rationals.
    from math import comb
    B=[F(1)]
    for n in range(1,2*count+1):
        B.append(-sum((comb(n+1,k)*B[k] for k in range(n)),F(0))/F(n+1))
    return tuple(float(B[2*k]/F(factorial(2*k+1))) for k in range(1,count+1))


@lru_cache(None)
def functions(precision,requests,kernel,boundary_edges):
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    complex_t=wp.vec2 if precision=='float32' else wp.vec2d
    values_t=wp.types.vector(length=max(1,len(requests)),dtype=real)
    four=wp.types.vector(length=4,dtype=real)
    coefficients=bernoulli_coefficients(6 if precision=='float32' else 12)
    rows=tuple((float(R),float(a),float(b)) for R,poly,a,b in decomposition(kernel))
    from .wp_func import functions as common_functions
    asinh=common_functions(precision).asinh

    @wp.func
    def mul(a:complex_t,b:complex_t):
        return complex_t(a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])

    @wp.func
    def clog(z:complex_t):
        return complex_t(real(.5)*wp.log(wp.dot(z,z)),wp.atan2(z[1],z[0]))

    @wp.func
    def dilog(z:complex_t):
        # Reflection keeps |w|<=1.1; nearest Bernoulli singularity is 2*pi.
        # 6/12 exact series coefficients suffice for ordinary FP32/FP64.
        one=complex_t(real(1),real(0));v=z
        reflected=z[0]>real(.5)
        if reflected:v=one-z
        w=-clog(one-v);w2=mul(w,w)
        p=complex_t(real(0),real(0))
        for kk in range(wp.static(len(coefficients))):
            k=wp.static(len(coefficients)-1-kk)
            p=mul(p,w2)+complex_t(real(wp.static(coefficients[k])),real(0))
        result=w-real(.25)*w2+mul(mul(w,w2),p)
        if reflected:
            if wp.dot(v,v)==real(0):result=complex_t(real(wp.static(pi*pi/6)),real(0))
            else:result=complex_t(real(wp.static(pi*pi/6)),real(0))-mul(clog(z),clog(v))-result
        return result

    @wp.func
    def scalar_endpoint(s:real,c:real,R:real):
        e=real(.05);b=wp.sqrt(c*c+e*e);r=wp.sqrt(c*c+s*s)
        ct,st=c/r,s/r
        z=complex_t(ct*ct-st*st,real(2)*ct*st)
        theta=wp.atan2(s,c);q=(b-c)/(b+c);t=e/(b+c)
        logarithm=(real(2)*wp.log(b+c)-wp.log(R*R+e*e))*theta-dilog(-q*z)[1]+dilog(-z)[1]
        angle=real(wp.static(pi/2))*theta-dilog(complex_t(t*st,-t*ct))[0]+dilog(complex_t(-t*st,-t*ct))[0]
        # Return c times the scalar flux to avoid division by a small c.
        return complex_t(real(.5)*logarithm,c*asinh(s/c)-e*angle-(R-e*wp.atan(R/e))*theta)

    @wp.func
    def rational_radical(s:real,c:real,B:real):
        e=real(.05);r=wp.sqrt(c*c+s*s);u=wp.abs(s)
        # Algebraically rationalized asinh-e/B*atanh, including c->0.
        p=B*r+e*u;v=wp.sqrt(r*r+e*e)
        value=real(.5)*wp.log(real(1)+s*s/(e*e))
        if c>real(0):
            value=wp.log((u+r)*v/p)+c*c/(B*(B+e))*wp.log(p/(c*v))
        return wp.sign(s)*value

    @wp.func
    def edge(lower:real,upper:real,height:real,tangent:vec,offset:vec):
        result=values_t();c=wp.abs(height);e=real(.05);e2=real(.0025)
        for row in range(wp.static(len(rows))):
            R=real(wp.static(rows[row][0]));a=real(wp.static(rows[row][1]));b=real(wp.static(rows[row][2]))
            lo=lower;hi=upper
            if c<R:
                cut=wp.sqrt((R-c)*(R+c));lo=wp.max(lo,-cut);hi=wp.min(hi,cut)
            else:hi=lo
            scalar=real(0);moments=four()
            if c>real(0):
                if hi>lo:
                    ends=scalar_endpoint(hi,c,R)-scalar_endpoint(lo,c,R)
                    scalar=height/c*(a*ends[0]+b*ends[1])
                if wp.static(not boundary_edges):
                    theta=wp.atan2(c*(upper-lower),c*c+lower*upper)
                    scalar+=height/c*theta*(a*real(.5)*wp.log(real(1)+R*R/e2)+b*(R-e*wp.atan(R/e)))
            if hi>lo:
                B=wp.sqrt(c*c+e2);rl=wp.sqrt(lo*lo+c*c);ru=wp.sqrt(hi*hi+c*c)
                I0=wp.atan2(B*(hi-lo),B*B+lo*hi)/B
                I1=real(.5)*wp.log((hi*hi+B*B)/(lo*lo+B*B))
                I2=hi-lo-B*B*I0
                I3=real(.5)*(hi-lo)*(hi+lo)-B*B*I1
                J0=rational_radical(hi,c,B)-rational_radical(lo,c,B)
                J1=ru-rl-e*(wp.atan(ru/e)-wp.atan(rl/e))
                radial=real(.5)*(hi*ru-lo*rl)
                if c>real(0):radial+=real(.5)*c*c*(asinh(hi/c)-asinh(lo/c))
                J2=radial-B*B*J0
                J3=(ru*ru*ru-rl*rl*rl)/real(3)-B*B*J1
                moments=four(a*I0+b*J0,a*I1+b*J1,a*I2+b*J2,a*I3+b*J3)
            xx=-real(.5)*(offset[0]*offset[1]*moments[1]+(offset[0]*tangent[1]+offset[1]*tangent[0])*moments[2]+tangent[0]*tangent[1]*moments[3])
            xy=-real(.25)*((offset[1]*offset[1]-offset[0]*offset[0])*moments[1]+real(2)*(offset[1]*tangent[1]-offset[0]*tangent[0])*moments[2]+(tangent[1]*tangent[1]-tangent[0]*tangent[0])*moments[3])
            for col in range(wp.static(len(requests))):
                if wp.static(requests[col].profile=='viscosity_morris'):
                    value=scalar
                    if wp.static(requests[col].alpha==(1,0)):value=-offset[1]*moments[1]-tangent[1]*moments[2]
                    if wp.static(requests[col].alpha==(0,1)):value=offset[0]*moments[1]+tangent[0]*moments[2]
                    if wp.static(requests[col].alpha==(2,0)):value=xx-real(.5)*e2*scalar
                    if wp.static(requests[col].alpha==(1,1)):value=xy
                    if wp.static(requests[col].alpha==(0,2)):value=-xx-real(.5)*e2*scalar
                    result[wp.static(col)]+=value/real(pi)
        return result
    return SimpleNamespace(edge=edge,dilog=dilog)
