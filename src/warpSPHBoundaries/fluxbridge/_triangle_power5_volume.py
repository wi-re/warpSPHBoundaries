"""Regular radial flux for weighted fifth-power derivatives."""
from functools import lru_cache
from fractions import Fraction as F
from math import comb,pi
import warp as wp
from ._triangle_power5_terms import line_source,prepare_source,multiply_radius,polynomial,specialize
from ..curvbound.kernels import KERNELS

def polynomial_product(a,b):
    result=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):result[i+j]+=x*y
    return result

def shifted_derivative(poly,m):
    """Power coefficients after applying −(d/dr)/r to (1−r)^m times poly."""
    result=[F(0)]*len(poly)
    for i,v in enumerate(poly):
        result[i]+=(m+i)*v
        if i:result[i-1]-=i*v
    assert result[0]==0
    return result[1:]

def coefficients(kernel,degree,second):
    # The low profile is −f′/r. The high profile is (f′/r)′/r.
    shape=KERNELS[kernel];m=5*shape.n
    a=[F(0)]*(1+max(i for i,c in shape.poly))
    for i,c in shape.poly:a[i]=c
    p=[F(1)]
    for _ in range(5):p=polynomial_product(p,a)
    p=shifted_derivative(p,m);m-=1
    if second:
        p=shifted_derivative(p,m)
        m-=1
    n=m+len(p)-1
    f=tuple(sum(p[i]*F(comb(len(p)-1-i,k-i),comb(n,k))
                for i in range(k+1)) if k<len(p) else F(0) for k in range(n+1))
    assert min(f)>=0
    # The regular flux for degree d has (r d/dr + d + 2) H = F.
    green=[]
    prev=F(0)
    for i,v in enumerate(f):
        prev=(v+i*prev)/(i+degree+2)
        green.append(prev)
    return multiply_radius(green,1)


@lru_cache(None)
def regular_derivative_function(precision,kernel,active,local_output):
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    seed=wp.types.vector(length=3,dtype=real)
    degree=sum(active[0][1].alpha)
    derivative_order=len(active[0][1].derivative)
    gradient=derivative_order==1
    order=degree+derivative_order
    high=coefficients(kernel,order,not gradient)
    count=len(active)
    moments=wp.types.vector(length=count,dtype=real)
    need_low=not gradient and any(r.derivative[0]==r.derivative[1] for _,r in active)
    low_vector=wp.types.vector(length=degree+1,dtype=real)
    high_vector=wp.types.vector(length=order+1,dtype=real)
    n=len(high)-1
    limit=n+2*(order//2)
    normalizer=(float(KERNELS[kernel].c2_pi)/pi)**5
    cols=tuple(col for col,_ in active)

    @wp.func_native(prepare_source(precision,limit))
    def prepare(s:real,c:real,rational:bool)->seed: ...

    if need_low:
        low=coefficients(kernel,degree,False)
        low_degree=len(low)-1
        # Both profiles consume the same two endpoint seed values.
        assert low_degree+2*(degree//2)==limit
        @wp.func_native(line_source(precision,{0:low},low_degree,degree,limit))
        def low_prefix(s:real,c:real,left:real,right:real,kind:int)->low_vector: ...

    @wp.func_native(line_source(precision,{0:high},n,order,limit))
    def high_prefix(s:real,c:real,left:real,right:real,kind:int)->high_vector: ...

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    code='using T=SCALAR;auto power=[](T x,int n){T r=T(1);for(int i=0;i<n;++i)r*=x;return r;};\n'
    code+='T ox=height*ty,oy=-height*tx;\n'
    code+='wp::vec_t<'+str(count)+',T> result;\n'
    for col,(_,r) in enumerate(active):
        a=list(r.alpha)
        for axis in r.derivative:
            a[axis]+=1
        expression=polynomial(tuple(a),'high')
        if not gradient and r.derivative[0]==r.derivative[1]:
            expression+='-'+polynomial(r.alpha,'low')
        code+=f'result[{col}]=height*({expression});\n'

    @wp.func_native(specialize(code+'return result;',precision))
    def contract(low:low_vector,high:high_vector,height:real,tx:real,ty:real)->moments: ...

    @wp.func
    def admissible(q:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int):
        # The regular field also conditions a near wall on its exterior side
        # when the complete triangle lies within support.
        valid=last-first==3
        contains=bool(True)
        near=bool(False)
        for face in range(first,last):
            p=(facets[face,0]-q)/h
            v=(facets[face,1]-facets[face,0])/h
            radius2=wp.length_sq(p)
            cross=fma(v[1],p[0],-v[0]*p[1])
            valid=valid and radius2<=real(1)
            contains=contains and cross>=real(0)
            if wp.static(precision=='float32'):
                length2=wp.length_sq(v)
                projection=-wp.dot(p,v)
                near=near or radius2<=real(1)/real(64) or (
                    real(0)<=projection and projection<=length2 and cross*cross<=length2/real(64))
        return valid and (contains or near)

    @wp.func
    def element(q:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,
                out:wp.array2d(dtype=real),target:int):
        sums=moments()
        for face in range(first,last):
            p0=facets[face,0];p1=facets[face,1]
            p=(p0-q)/h
            z=(p1-q)/h
            direction=wp.normalize(p1-p0)
            height=fma(direction[1],p[0],-direction[0]*p[1])
            if wp.length_sq(z)<wp.length_sq(p):
                height=fma(direction[1],z[0],-direction[0]*z[1])
            perpendicular=wp.abs(height)
            lo=fma(direction[0],p[0],direction[1]*p[1])
            hi=fma(direction[0],z[0],direction[1]*z[1])
            # Roundoff in a tangent projection can move an endpoint across
            # the support even when its Cartesian radius passed the test.
            cap=wp.sqrt(wp.max(real(0),(real(1)-perpendicular)*(real(1)+perpendicular)))
            lo=wp.max(lo,-cap);hi=wp.min(hi,cap)
            if hi>lo:
                sl=prepare(lo,perpendicular,False);sh=prepare(hi,perpendicular,False)
                high_value=high_prefix(hi,perpendicular,sh[0],sh[1],0)-high_prefix(lo,perpendicular,sl[0],sl[1],0)
                low_value=low_vector()
                if wp.static(need_low):
                    low_value=low_prefix(hi,perpendicular,sh[0],sh[1],0)-low_prefix(lo,perpendicular,sl[0],sl[1],0)
                sums+=contract(low_value,high_value,height,direction[0],direction[1])
        if wp.static(local_output):
            return sums*real(wp.static(normalizer))
        else:
            for col in range(wp.static(count)):
                out[target,wp.static(cols[col])]=real(wp.static(normalizer))*sums[wp.static(col)]
    return admissible,element
