"""Finite-edge analytic moment collections in physical or reference coordinates.

Endpoint geometry and each radial recurrence are shared by all requested moments.
Only exact polynomial/index algebra runs at compilation. This is the same
finite long-edge/short-edge formulation as _triangle_interval, extended through
all material degrees and radial kernel powers; no sampled integral profiles.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,factorial
from types import SimpleNamespace
import warp as wp
from .contract import monomials
from ..edge.kernels import KERNELS

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


def _specialize(suffix):
    def decorate(func):
        func.__qualname__+='_'+suffix
        return func
    return decorate


def _t_legendre(degree):
    """Exact coefficients of t**k in the Legendre basis."""
    rows=[[F(1)]]
    for k in range(1,degree+1):
        row=[F(0)]*(k+1)
        for j,c in enumerate(rows[-1]):
            row[j+1]+=c*F(j+1,2*j+1)
            if j:row[j-1]+=c*F(j,2*j+1)
        rows.append(row)
    return rows


def _literal(x):
    x=F(x)
    return f'(T({x.numerator})/T({x.denominator}))'


def _short(n,degree):
    s='T un=T(0),vn=T(0),unn=T(0),vnn=T(0);\n'
    for i in range(1,degree+1):s+=f'T u{i}=T(0),v{i}=T(0);\n'
    for i in range(20,0,-1):
        s+='{\n'
        s+=f'T a=A*{_literal(F((i-1)*(i-n-2),(2*i-1)*(2*i+1)))};\n'
        s+=f'T b=B*{_literal(F(2*i-n-2,2*(2*i+1)))};\n'
        s+=f'T c=T(1)+A*{_literal(F(2*i*(i+1)-n-3,(2*i-1)*(2*i+3)))};\n'
        s+=f'T d=B*{_literal(F(2*i+n+4,2*(2*i+1)))};\n'
        s+=f'T e=A*{_literal(F((i+2)*(i+n+3),(2*i+1)*(2*i+3)))};\n'
        s+='T z=d+e*unn,inv=T(1)/(c+z*un+e*vnn);T u=-(b+z*vn)*inv,v=-a*inv;\n'
        if i<=degree:s+=f'u{i}=u;v{i}=v;\n'
        s+='unn=un;vnn=vn;un=u;vn=v;\n}\n'
    s+='mu[0]=mean;\n'
    for i in range(1,degree+1):
        s+=f'mu[{i}]=u{i}*mu[{i-1}]'+(f'+v{i}*mu[{i-2}]' if i>1 else '')+';\n'
    return s


def _double_factorial(n):
    result=1
    for k in range(n,0,-2):result*=k
    return result


def _near_endpoint_source(n,degree):
    """Finite residual recurrence, not a zero-tail solve near a branch point.

    Reflect the edge so its midpoint projection M is positive. Integrate s**n
    exactly and recur only on r**n-s**n, whose seeds retain the factor c**2.
    See docs/derivations/fluxbridge-edge-residual.md. All compiler algebra is
    exact; emitted arithmetic uses only the selected runtime scalar type.
    """
    def power(name,k):return '*'.join([name]*k) if k else 'T(1)'
    def polynomial(j):
        if j>n:return 'T(0)'
        return '('+'+'.join(
            _literal(F(2*comb(n,k)*factorial(k),
                       _double_factorial(k-j)*_double_factorial(k+j+1)))+
            '*'+power('M',n-k)+'*'+power('L',k)
            for k in range(j,n+1,2))+')'

    source='T M=wp::abs(T(.5)*(sl+su)),lo=M-L,hi=M+L;bool reflect=B<T(0);T rl=reflect?r1:r0,rh=reflect?r0:r1;\n'
    # D_n=(r**n-s**n)/c**2: D_1=1/(r+s), D_(n+2)=r*r*D_n+s**n.
    source+='T dl=T(1)/(rl+lo),dh=T(1)/(rh+hi),pl=lo,ph=hi;\n'
    for _ in range(1,n,2):
        source+='dl=FMA(rl*rl,dl,pl);dh=FMA(rh*rh,dh,ph);pl*=lo*lo;ph*=hi*hi;\n'
    source+='T nl=FMA(rl*rl,dl,pl),nh=FMA(rh*rh,dh,ph);\n'
    lower='logarithm' if n==1 else f'I{n-2}'
    source+=f'T j0=(c2/T({n+1}))*(FMA(hi,dh,-lo*dl)+T({n})*{lower});\n'
    source+=f'T j1=(c2/T({n+2}))*(nh-nl);T j2=(c2/T({n+3}))*(FMA(hi,nh,-lo*nl)-I{n});\n'
    source+='mu[0]=j0/L;\n'
    if degree>=1:source+='mu[1]=FMA(-M,j0,j1)/A;\n'
    if degree>=2:source+='mu[2]=FMA(T(1.5)/(A*L),FMA(M*M,j0,FMA(-T(2)*M,j1,j2)),-T(.5)*mu[0]);\n'
    for i in range(1,degree-1):
        a=F((i-1)*(i-n-2),(2*i-1)*(2*i+1))
        b=F(2*i-n-2,2*(2*i+1))
        c=F(2*i*(i+1)-n-3,(2*i-1)*(2*i+3))
        d=F(2*i+n+4,2*(2*i+1))
        e=F((i+2)*(i+n+3),(2*i+1)*(2*i+3))
        expression='-(c2/A)*'+polynomial(i)
        if i>=2:expression+='-'+_literal(a)+f'*mu[{i-2}]'
        expression+='-'+_literal(b)+f'*(wp::abs(B)/A)*mu[{i-1}]-(C/A+{_literal(c)})*mu[{i}]-{_literal(d)}*(wp::abs(B)/A)*mu[{i+1}]'
        source+=f'mu[{i+2}]=({expression})/{_literal(e)};\n'
    for j in range(degree+1):
        source+=f'mu[{j}]=(mu[{j}]+{polynomial(j)})'+('*(reflect?T(-1):T(1))' if j%2 else '')+';\n'
    return source


def radial_source(precision,degree,odd,shared_width=128):
    """Shared elementary seeds and finite Legendre recurrences for an edge."""
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt';log='logf' if precision=='float32' else 'log'
    maximum=max(odd,default=1)
    source=f'''using T={scalar};
T flux=(q[1]-p[1])*p[0]-(q[0]-p[0])*p[1];
if(flux==T(0)) return;
T hx=(q[0]-p[0])*T(.5),hy=(q[1]-p[1])*T(.5);
T mx=(q[0]+p[0])*T(.5),my=(q[1]+p[1])*T(.5);
T A=hx*hx+hy*hy,B=T(2)*(mx*hx+my*hy),C=mx*mx+my*my;
T L={sqrt}(A),tx=hx/L,ty=hy/L;
T sl=tx*p[0]+ty*p[1],su=tx*q[0]+ty*q[1];
T r0={sqrt}(p[0]*p[0]+p[1]*p[1]),r1={sqrt}(q[0]*q[0]+q[1]*q[1]);
T dr=T(4)*(mx*hx+my*hy)/(r0+r1),ds=T(2)*L;
T height=ty*p[0]-tx*p[1],c2=height*height;
T logarithm=T(0);
if(c2>T(0)) {{
    if(C<=A) logarithm={log}((r0-sl)*(r1+su)/c2);
    else {{
        auto log_plus_one=[](T z){{T u=T(1)+z;return u==T(1)?z:{log}(u)*(z/(u-T(1)));}};
        logarithm=sl>=T(0)?log_plus_one((dr+ds)/(r0+sl)):-log_plus_one((dr-ds)/(r0-sl));
    }}
}}
T I1=((C<=A?su*r1-sl*r0:ds*r1+sl*dr)+c2*logarithm)/T(2);
'''
    shared=precision=='float64'
    if shared:
        source+=f"""
#if defined(__CUDA_ARCH__)
__shared__ T radial_values[{len(odd)*(degree+1)}][128];
auto read_radial=[&](int i){{return ((volatile T*)radial_values)[i*{shared_width}+threadIdx.x];}};
auto write_radial=[&](int i,T v){{((volatile T*)radial_values)[i*{shared_width}+threadIdx.x]=v;}};
#else
T radial_values[{len(odd)*(degree+1)}];
auto read_radial=[&](int i){{return ((volatile T*)radial_values)[i];}};
auto write_radial=[&](int i,T v){{((volatile T*)radial_values)[i]=v;}};
#endif
"""
    for endpoint in ('r0','r1'):
        source+=f'T {endpoint}p0=T(1),{endpoint}p1={endpoint};\n'
        for k in range(2,maximum+3):source+=f'T {endpoint}p{k}={endpoint}p{k-1}*{endpoint};\n'
    for n in range(3,maximum+1,2):
        diff='+'.join(f'r1p{k}*r0p{n-1-k}' for k in range(n))
        source+=f'T I{n}=((C<=A?su*r1p{n}-sl*r0p{n}:ds*r1p{n}+sl*dr*({diff}))+T({n})*c2*I{n-2})/T({n+1});\n'
    for n in odd:
        source+=f'wp::vec_t<{degree+1},T> mu{n};\n{{\nauto &mu=mu{n};T mean=I{n}/L;\nif(C<=A) {{\nmu[0]=mean;\n'
        if degree>=1:
            diff='+'.join(f'r1p{k}*r0p{n+1-k}' for k in range(n+2))
            source+=f'mu[1]=(T(2)/T({n+2})*dr*({diff})-B*mean)/(T(2)*A);\n'
        if degree>=2:
            source+=f'mu[2]=(r1p{n+2}+r0p{n+2}-({_literal(F(n+3,3))}*A+C)*mean-{_literal(F(n+4,2))}*B*mu[1])*{_literal(F(3,2*(n+3)))}/A;\n'
        for i in range(1,degree-1):
            coeff=[F((i-1)*(i-n-2),(2*i-1)*(2*i+1)),F(2*i-n-2,2*(2*i+1)),F(2*i*(i+1)-n-3,(2*i-1)*(2*i+3)),F(2*i+n+4,2*(2*i+1)),F((i+2)*(i+n+3),(2*i+1)*(2*i+3))]
            source+=f'mu[{i+2}]=-('+ (f'{_literal(coeff[0])}*mu[{i-2}]+' if i>=2 else '')+f'{_literal(coeff[1])}*(B/A)*mu[{i-1}]+(T(1)+{_literal(coeff[2])}*(C/A))*mu[{i}]+{_literal(coeff[3])}*(B/A)*mu[{i+1}])/{_literal(coeff[4])};\n'
            # The recurrence is normalized by A: its centre coefficient is
            # C/A + c_i, rather than 1+c_i*C/A.
            source=source.replace(f'(T(1)+{_literal(coeff[2])}*(C/A))',f'((C/A)+{_literal(coeff[2])})')
        # The zero-tail closure is used only beyond the root ellipse rho=2.
        # Nearer endpoints use a finite analytic residual, with no extra rows.
        source+='} else if(r0+r1<=T(2.5)*L) {\n'
        source+=_near_endpoint_source(n,degree).replace('FMA','::fmaf' if precision=='float32' else '::fma')
        source+='} else {\nT A0=A/C,B0=B/C;\n{T A=A0,B=B0;\n'+_short(n,degree)+'}\n}\n}\n'
        if shared:
            for j in range(degree+1):source+=f'write_radial({odd.index(n)*(degree+1)+j},mu{n}[{j}]);\n'

    return source.replace('[128]','['+str(shared_width)+']')


@lru_cache(None)
def functions(precision,degree,kernel):
    if precision not in ('float32','float64'):raise ValueError('ordinary float32/float64 required')
    alphas=monomials(2,degree)
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    moments=wp.types.vector(length=len(alphas),dtype=real)
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt';log='logf' if precision=='float32' else 'log'
    # Cubic's inner polynomial is valid only below its existing half-support
    # knot. Other interactions retain the canonical conditioned clipped path.
    profile=KERNELS[kernel].pieces[0][2]
    odd=[n for n,c in enumerate(profile) if c and n%2]
    even=[n for n,c in enumerate(profile) if c and not n%2]
    maximum=max(odd,default=1)
    radius=.5 if kernel=='cubic' else 1.

    @wp.func
    @_specialize(f"{kernel}_{degree}")
    def eligible(p:vec,q:vec):
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        A=wp.dot(half,half);C=wp.dot(mid,mid)
        return (wp.dot(p,p)<real(radius*radius) and wp.dot(q,q)<real(radius*radius) and A>real(0) and
            (C<=A or (wp.dot(p,p)<real(.25) and wp.dot(q,q)<real(.25) and real(5)*wp.dot(p,q)>wp.dot(p,p)+wp.dot(q,q))))

    source=radial_source(precision,degree,odd)
    shared=precision=='float64'
    tleg=_t_legendre(max(degree,max(even,default=0)))
    # Exact polynomial powers of Q(t)=C+B*t+A*t*t, for even radial powers.
    qpowers={0:{(0,0,0):F(1)}}
    for k in range(1,max(even,default=0)//2+1):
        row={}
        for powers,c in qpowers[k-1].items():
            for axis in range(3):
                nxt=list(powers);nxt[axis]+=1;nxt=tuple(nxt);row[nxt]=row.get(nxt,F(0))+c
        qpowers[k]=row
    def power(name,n):return '*'.join([name]*n) if n else 'T(1)'
    source+='T ux=(up[0]+uq[0])*T(.5),uy=(up[1]+uq[1])*T(.5),vx=(uq[0]-up[0])*T(.5),vy=(uq[1]-up[1])*T(.5);\n'
    for d in range(degree+1):
        source+='{\n'
        for k in range(d+1):
            contributions=[]
            for n in even:
                terms=[]
                for (cc,bb,aa),c in qpowers[n//2].items():
                    order=k+bb+2*aa
                    if order%2==0:terms.append(_literal(c/F(order+1))+'*'+power('C',cc)+'*'+power('B',bb)+'*'+power('A',aa))
                if terms:contributions.append(_literal(profile[n]/F(d+n+2))+'*('+ '+'.join(terms)+')')
            for n in odd:
                terms=[_literal(c/F(2)) + ('*read_radial('+str(odd.index(n)*(degree+1)+j)+')' if shared else f'*mu{n}[{j}]') for j,c in enumerate(tleg[k]) if c]
                contributions.append(_literal(profile[n]/F(d+n+2))+'*('+ '+'.join(terms)+')')
            source+=f'T w{k}='+ '+'.join(contributions)+';\n'
        constraint='f' if precision=='float32' else 'd'
        # Recompute the cheap powers for this degree instead of keeping cross-
        # degree common subexpressions live through all 55 contractions.
        source+=f'\n#if defined(__CUDA_ARCH__)\nasm volatile ("" : "+{constraint}"(ux), "+{constraint}"(uy), "+{constraint}"(vx), "+{constraint}"(vy));\n#endif\n'
        for index,(a,b) in enumerate(alphas):
            if a+b!=d:continue
            source+='{T value=T(0);\n'
            for i in range(a+1):
                source+='{T inner=T(0);\n'
                for j in range(b+1):
                    source+=f'inner=inner*uy+T({comb(b,j)})*'+power('vy',j)+f'*w{i+j};\n'
                source+=f'value=value*ux+T({comb(a,i)})*'+power('vx',i)+'*inner;}\n'
            source+=f'T* target=(T*)((char*)out.data+slot*out.strides[0]+{index}*out.strides[1]);*target+=flux*value/T({wp.pi!r});}}\n'
        source+='}\n'
    source+='return;'

    # Distinct symbols keep degree/profile specializations independent.
    @wp.func_native(source)
    @_specialize(f"{kernel}_{degree}")
    def accumulate(p:vec,q:vec,up:vec,uq:vec,out:wp.array2d(dtype=real),slot:int): ...

    return SimpleNamespace(real=real,vec=vec,moments=moments,eligible=eligible,accumulate=accumulate)
