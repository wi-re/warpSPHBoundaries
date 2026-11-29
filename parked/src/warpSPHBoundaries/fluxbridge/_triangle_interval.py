"""Shared finite-edge W2 moments through degree three, in selected precision.

Ten live consumers for the existing cubic-resistance/constant-velocity action.
No sampled profiles, host physical arithmetic or per-interaction global scratch.
This internal formula covers whole-support edges in two explicit interval charts;
the caller retains the canonical conditioned evaluator for other interactions.
"""
from functools import lru_cache
from math import comb
from types import SimpleNamespace
import warp as wp

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


def _backward(n):
    # The same 20-row, zero-tail band system as the scalar experiment.
    # Eliminate from the tail as mu_i=u_i*mu_(i-1)+v_i*mu_(i-2).
    # Only two adjacent elimination rows and the first three pairs survive.
    s='T un=T(0),vn=T(0),unn=T(0),vnn=T(0);\n'
    s+='T u1=T(0),v1=T(0),u2=T(0),v2=T(0),u3=T(0),v3=T(0);\n'
    for i in range(20,0,-1):
        s+='{\n'
        s+=f'T a=A*(T({(i-1)*(i-n-2)})/T({(2*i-1)*(2*i+1)}));\n'
        s+=f'T b=B*(T({2*i-n-2})/T({2*(2*i+1)}));\n'
        s+=f'T c=T(1)+A*(T({2*i*(i+1)-n-3})/T({(2*i-1)*(2*i+3)}));\n'
        s+=f'T d=B*(T({2*i+n+4})/T({2*(2*i+1)}));\n'
        s+=f'T e=A*(T({(i+2)*(i+n+3)})/T({(2*i+1)*(2*i+3)}));\n'
        s+='T z=d+e*unn,inv=T(1)/(c+z*un+e*vnn);\n'
        s+='T u=-(b+z*vn)*inv,v=-a*inv;\n'
        if i<=3:s+=f'u{i}=u;v{i}=v;\n'
        s+='unn=un;vnn=vn;un=u;vn=v;\n}\n'
    s+='T m1=u1*mean,m2=u2*m1+v2*mean,m3=u3*m2+v3*m1;\n'
    s+='return wp::vec_t<4,T>(mean,m1,m2,m3);'
    return s


@lru_cache(None)
def functions(precision):
    if precision not in ('float32','float64'):raise ValueError('ordinary float32/float64 required')
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    moments=wp.types.vector(length=10,dtype=real)
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt'
    log='logf' if precision=='float32' else 'log'

    @wp.func
    def eligible(p:vec,q:vec):
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        A=wp.dot(half,half);C=wp.dot(mid,mid)
        return (wp.dot(p,p)<real(1.0) and wp.dot(q,q)<real(1.0) and A>real(0.0) and
            (C<=A or (wp.dot(p,p)<real(.25) and wp.dot(q,q)<real(.25) and real(5.0)*wp.dot(p,q)>wp.dot(p,p)+wp.dot(q,q))))

    # Native scalar functions are compiled by Warp for its CPU/CUDA targets;
    # this is not another backend. All constants/arithmetic use the selected T.
    source=f'''
using T={scalar};
T flux=(q[1]-p[1])*p[0]-(q[0]-p[0])*p[1];
wp::vec_t<10,T> out(T(0));
if(flux==T(0)) return out;
T hx=(q[0]-p[0])*T(.5),hy=(q[1]-p[1])*T(.5);
T mx=(q[0]+p[0])*T(.5),my=(q[1]+p[1])*T(.5);
T A=hx*hx+hy*hy,B=T(2)*(mx*hx+my*hy),C=mx*mx+my*my;
T L={sqrt}(A),tx=hx/L,ty=hy/L;
T sl=tx*p[0]+ty*p[1],su=tx*q[0]+ty*q[1];
T r0={sqrt}(p[0]*p[0]+p[1]*p[1]),r1={sqrt}(q[0]*q[0]+q[1]*q[1]);
T dr=T(4)*(mx*hx+my*hy)/(r0+r1),ds=T(2)*L;
T height=ty*p[0]-tx*p[1],c2=height*height;
T I1,I3,I5;
if(C<=A) {{
    T logarithm=T(0);
    if(c2>T(0)) logarithm={log}((r0-sl)*(r1+su)/c2);
    I1=(su*r1-sl*r0+c2*logarithm)/T(2);
    I3=(su*r1*r1*r1-sl*r0*r0*r0+T(3)*c2*I1)/T(4);
    I5=(su*r1*r1*r1*r1*r1-sl*r0*r0*r0*r0*r0+T(5)*c2*I3)/T(6);
}} else {{
    auto log_plus_one=[](T z){{T u=T(1)+z;return u==T(1)?z:{log}(u)*(z/(u-T(1)));}};
    T logarithm=sl>=T(0)?log_plus_one((dr+ds)/(r0+sl)):-log_plus_one((dr-ds)/(r0-sl));
    T d1=ds*r1+sl*dr;
    I1=(d1+c2*logarithm)/T(2);
    T d3=ds*r1*r1*r1+sl*dr*(r1*r1+r1*r0+r0*r0);
    I3=(d3+T(3)*c2*I1)/T(4);
    T d5=ds*r1*r1*r1*r1*r1+sl*dr*(r1*r1*r1*r1+r1*r1*r1*r0+r1*r1*r0*r0+r1*r0*r0*r0+r0*r0*r0*r0);
    I5=(d5+T(5)*c2*I3)/T(6);
}}
T mean3=I3/L,mean5=I5/L;
wp::vec_t<4,T> mu3,mu5;
if(C<=A) {{
    T invA=T(1)/A,r02=r0*r0,r12=r1*r1,r04=r02*r02,r14=r12*r12;
    T diff5=dr*(r14+r12*r1*r0+r12*r02+r1*r02*r0+r04);
    T diff7=dr*(r14*r12+r14*r1*r0+r14*r02+r12*r1*r02*r0+r12*r04+r1*r04*r0+r04*r02);
    T m13=((T(2)/T(5))*diff5-B*mean3)*(T(.5)*invA);
    T m15=((T(2)/T(7))*diff7-B*mean5)*(T(.5)*invA);
    T m23=(r14*r1+r04*r0-(T(2)*A+C)*mean3-(T(7)/T(2))*B*m13)*(T(.25)*invA);
    T m25=(r14*r12*r1+r04*r02*r0-((T(8)/T(3))*A+C)*mean5-(T(9)/T(2))*B*m15)*((T(3)/T(16))*invA);
    T b=B*invA,c=C*invA;
    T m33=-(-(T(1)/T(2))*b*mean3+(c-T(2)/T(5))*m13+(T(3)/T(2))*b*m23)*(T(5)/T(7));
    T m35=-(-(T(5)/T(6))*b*mean5+(c-T(4)/T(5))*m15+(T(11)/T(6))*b*m25)*(T(5)/T(9));
    mu3=wp::vec_t<4,T>(mean3,m13,m23,m33);
    mu5=wp::vec_t<4,T>(mean5,m15,m25,m35);
}} else {{
    BACKWARD3
    BACKWARD5
}}
'''
    # Inline the finite scalar solver into the shared edge preparation.
    source=source.replace('BACKWARD3',
        '{T mean=mean3;T A0=A/C,B0=B/C;auto solve=[](T A,T B,T mean){'+_backward(3)+'};mu3=solve(A0,B0,mean);}')
    source=source.replace('BACKWARD5',
        '{T mean=mean5;T A0=A/C,B0=B/C;auto solve=[](T A,T B,T mean){'+_backward(5)+'};mu5=solve(A0,B0,mean);}')
    source+='''
T e20=C+A/T(3),e21=B/T(3),e22=C/T(3)+A/T(5),e23=B/T(5);
T D=B*B+T(2)*A*C;
T e40=C*C+D/T(3)+A*A/T(5),e41=T(2)*B*C/T(3)+T(2)*A*B/T(5);
T e42=C*C/T(3)+D/T(5)+A*A/T(7),e43=T(2)*B*C/T(5)+T(2)*A*B/T(7);
T r30=mu3[0]/T(2),r31=mu3[1]/T(2),r32=(mu3[0]+T(2)*mu3[2])/T(6),r33=(T(3)*mu3[1]+T(2)*mu3[3])/T(10);
T r50=mu5[0]/T(2),r51=mu5[1]/T(2),r52=(mu5[0]+T(2)*mu5[2])/T(6),r53=(T(3)*mu5[1]+T(2)*mu5[3])/T(10);
'''
    for d in range(4):
        for k in range(d+1):
            even0=f'T(1)/T({k+1})' if k%2==0 else 'T(0)'
            source+=f'T w{d}{k}=(T(7)/T({d+2}))*({even0})-(T(70)/T({d+4}))*e2{k}+(T(140)/T({d+5}))*r3{k}-(T(105)/T({d+6}))*e4{k}+(T(28)/T({d+7}))*r5{k};\n'
    from .contract import monomials
    for index,(a,b) in enumerate(monomials(2,3)):
        terms=[]
        for i in range(a+1):
            for j in range(b+1):
                factors=[f'T({comb(a,i)*comb(b,j)})']
                factors+=['mx']*(a-i)+['hx']*i+['my']*(b-j)+['hy']*j+[f'w{a+b}{i+j}']
                terms.append('*'.join(factors))
        source+=f'out[{index}]=flux*(T(1)/T({wp.pi!r}))*('+ '+'.join(terms)+');\n'
    source+='return out;'

    @wp.func_native(source)
    def edge(p:vec,q:vec)->moments: ...

    return SimpleNamespace(real=real,vec=vec,moments=moments,eligible=eligible,edge=edge)
