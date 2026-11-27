"""Single-moment experiment, outside canonical runtime dependencies.

Finite-edge preparation/20-row radial recurrence copied from the frozen
2026-11-16 device-final _interval_trial.py; provenance is recorded by the driver.
Only y^9 is evaluated. The alternate chart is experimental, not accepted support.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
wp.set_module_options({'enable_backward': False, 'fuse_fp': False})

@lru_cache(None)
def kernels(precision,edge_index=2):
    from warpSPHBoundaries.fluxbridge.triangle_func import functions
    api=functions(precision); real,vec,Plan=api.real,api.vec,api.Plan
    degree=9
    count=degree+1
    moments=wp.types.vector(length=count,dtype=real)
    polynomial=moments
    scalar='float' if precision=='float32' else 'double'
    logname='log_plus_one'
    logbase='logf' if precision=='float32' else 'log'
    sqrtname='sqrtf' if precision=='float32' else 'sqrt'
    prepared=wp.types.vector(length=4,dtype=real)
    preparation=f"""
using T={scalar};
T hx=(q[0]-p[0])*T(.5),hy=(q[1]-p[1])*T(.5);
T mx=(q[0]+p[0])*T(.5),my=(q[1]+p[1])*T(.5);
T L={sqrtname}(hx*hx+hy*hy),tx=hx/L,ty=hy/L;
T sl=tx*p[0]+ty*p[1];
T r0={sqrtname}(p[0]*p[0]+p[1]*p[1]),r1={sqrtname}(q[0]*q[0]+q[1]*q[1]);
T dr=T(4)*(mx*hx+my*hy)/(r0+r1),ds=T(2)*L;
T height=ty*p[0]-tx*p[1],c2=height*height;
auto log_plus_one=[](T z){{T u=T(1)+z;return u==T(1)?z:{logbase}(u)*(z/(u-T(1)));}};
T logarithm=sl>=T(0)?{logname}((dr+ds)/(r0+sl)):-{logname}((dr-ds)/(r0-sl));
T d1=ds*r1+sl*dr;
T I1=(d1+c2*logarithm)/T(2);
T d3=ds*r1*r1*r1+sl*dr*(r1*r1+r1*r0+r0*r0);
T I3=(d3+T(3)*c2*I1)/T(4);
T d5=ds*r1*r1*r1*r1*r1+sl*dr*(r1*r1*r1*r1+r1*r1*r1*r0+r1*r1*r0*r0+r1*r0*r0*r0+r0*r0*r0*r0);
T I5=(d5+T(5)*c2*I3)/T(6);
T C=mx*mx+my*my,A=(hx*hx+hy*hy)/C,B=T(2)*(mx*hx+my*hy)/C;
wp::vec_t<4,T> out;
out[0]=A;out[1]=B;out[2]=I3/L;out[3]=I5/L;
return out;
"""
    @wp.func_native(preparation)
    def prepare(p:vec,q:vec)->prepared: ...

    # Long-edge chart: three exact analytic seeds, then a finite forward
    # recurrence only through the requested degree. No tail truncation.
    forward_seed=wp.types.vector(length=8,dtype=real)
    forward_preparation=preparation.split('T C=mx*mx')[0]+f'''
T A=hx*hx+hy*hy,B=T(2)*(mx*hx+my*hy),C=mx*mx+my*my;
T invA=T(1)/A;
T r02=r0*r0,r12=r1*r1,r04=r02*r02,r14=r12*r12;
T diff5=dr*(r14+r12*r1*r0+r12*r02+r1*r02*r0+r04);
T diff7=dr*(r14*r12+r14*r1*r0+r14*r02+r12*r1*r02*r0+r12*r04+r1*r04*r0+r04*r02);
T m03=I3/L,m05=I5/L;
T m13=((T(2)/T(5))*diff5-B*m03)*(T(.5)*invA);
T m15=((T(2)/T(7))*diff7-B*m05)*(T(.5)*invA);
T m23=(r14*r1+r04*r0-(T(2)*A+C)*m03-(T(7)/T(2))*B*m13)*(T(.25)*invA);
T m25=(r14*r12*r1+r04*r02*r0-((T(8)/T(3))*A+C)*m05-(T(9)/T(2))*B*m15)*((T(3)/T(16))*invA);
wp::vec_t<8,T> out;
out[0]=B*invA;out[1]=C*invA;
out[2]=m03;out[3]=m13;out[4]=m23;
out[5]=m05;out[6]=m15;out[7]=m25;
return out;
'''
    @wp.func_native(forward_preparation)
    def prepare_forward(p:vec,q:vec)->forward_seed: ...

    def forward_source(n):
        first=2 if n==3 else 5
        s=f'using T={scalar};\nT B=seed[0],C=seed[1];\n'
        s+=f'T m0=seed[{first}],m1=seed[{first+1}],m2=seed[{first+2}];\n'
        s+='T result=(P[0]*m0+P[1]*m1+P[2]*m2)*T(.5);\n'
        for i in range(1,8):
            s+=f'T m{i+2};\n{{\n'
            s+=f'T a=T({(i-1)*(i-n-2)})/T({(2*i-1)*(2*i+1)}),b=B*(T({2*i-n-2})/T({2*(2*i+1)}));\n'
            s+=f'T c=C+(T({2*i*(i+1)-n-3})/T({(2*i-1)*(2*i+3)})),d=B*(T({2*i+n+4})/T({2*(2*i+1)}));\n'
            s+='T value='
            terms=[]
            if i>1:terms.append(f'a*m{i-2}')
            terms.extend([f'b*m{i-1}',f'c*m{i}',f'd*m{i+1}'])
            s+='-('+'+'.join(terms)+f')*(T({(2*i+1)*(2*i+3)})/T({(i+2)*(i+n+3)}));\n'
            s+=f'm{i+2}=value;result+=P[{i+2}]*value*T(.5);\n}}\n'
        return s+'return result;'

    @wp.func_native(forward_source(3))
    def forward3(seed:forward_seed,P:polynomial)->real: ...
    @wp.func_native(forward_source(5))
    def forward5(seed:forward_seed,P:polynomial)->real: ...

    def source(n,contract=False,weighted=False,folded=False,reciprocal=False):
        s=f"""
using T={scalar};
T A=seed[0],B=seed[1];
T u0=T(0),v0=T(0),z0=seed[{2 if n==3 else 3}];
"""
        if weighted:
            # Contract the requested functional during elimination. If
            # x_i=z_i-u_i*x_(i+1)-v_i*x_(i+2), transfer its coefficient to
            # the next two rows and accumulate coefficient*z_i. Only the
            # last two elimination rows and two pending loads stay live;
            # the fixed 20-row tail condition is unchanged.
            s+='T result=P[0]*z0*T(.5),load1=P[1]*T(.5),load2=P[2]*T(.5);\n'
        for i in range(1,21):
            s+=f'T u{i},v{i},z{i};\n{{\n'
            if folded:
                s+=f'T a=A*(T({(i-1)*(i-n-2)})/T({(2*i-1)*(2*i+1)})),b=B*(T({2*i-n-2})/T({2*(2*i+1)}));\n'
                s+=f'T c=T(1)+A*(T({2*i*(i+1)-n-3})/T({(2*i-1)*(2*i+3)})),d=B*(T({2*i+n+4})/T({2*(2*i+1)})),e=A*(T({(i+2)*(i+n+3)})/T({(2*i+1)*(2*i+3)})),f=T(0);\n'
            else:
                s+=f'T a=A*T({(i-1)*(i-n-2)})/T({(2*i-1)*(2*i+1)}),b=B*T({2*i-n-2})/T({2*(2*i+1)});\n'
                s+=f'T c=T(1)+A*T({2*i*(i+1)-n-3})/T({(2*i-1)*(2*i+3)}),d=B*T({2*i+n+4})/T({2*(2*i+1)}),e=A*T({(i+2)*(i+n+3)})/T({(2*i+1)*(2*i+3)}),f=T(0);\n'
            if i>1:s+=f'b-=a*u{i-2};c-=a*v{i-2};f-=a*z{i-2};\n'
            s+=f'c-=b*u{i-1};d-=b*v{i-1};f-=b*z{i-1};'
            if reciprocal:s+=f'T inverse=T(1)/c;u{i}=d*inverse;v{i}=e*inverse;z{i}=f*inverse;\n}}\n'
            else:s+=f'u{i}=d/c;v{i}=e/c;z{i}=f/c;\n}}\n'
            if weighted:
                next_load=f'P[{i+2}]*T(.5)' if i+2<count else 'T(0)'
                s+=f'{{T current=load1;result+=current*z{i};load1=load2-current*u{i};load2={next_load}-current*v{i};}}\n'
        if weighted:return s+'return result;'
        for i in range(20,-1,-1):
            if i<20:s+=f'z{i}-=u{i}*z{i+1};\n'
            if i<19:s+=f'z{i}-=v{i}*z{i+2};\n'
        if contract:
            s+='T out=T(0);\n'
            for i in range(count):s+=f'out+=P[{i}]*z{i}*T(.5);\n'
            return s+'return out;'
        s+=f'wp::vec_t<{count},T> out;\n'
        for i in range(count):s+=f'out[{i}]=z{i};\n'
        return s+'return out;'

    @wp.func_native(source(3))
    def radial3(seed:prepared)->moments: ...
    @wp.func_native(source(5))
    def radial5(seed:prepared)->moments: ...

    @wp.func_native(source(3,True))
    def contract3(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(5,True))
    def contract5(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(3,weighted=True))
    def weighted3(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(5,weighted=True))
    def weighted5(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(3,weighted=True,folded=True))
    def folded3(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(5,weighted=True,folded=True))
    def folded5(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(3,weighted=True,folded=True,reciprocal=True))
    def reciprocal3(seed:prepared,P:polynomial)->real: ...
    @wp.func_native(source(5,weighted=True,folded=True,reciprocal=True))
    def reciprocal5(seed:prepared,P:polynomial)->real: ...

    constraint='f' if precision=='float32' else 'd'
    renew_source=f'''
#if defined(__CUDA_ARCH__)
    asm volatile ("" : "+{constraint}"(value));
#endif
    return value;
'''
    @wp.func_native(renew_source)
    def renew(value:real)->real: ...

    @wp.func
    def legendre(p:vec,q:vec,a:int,b:int,folded:bool):
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        out=polynomial();out[0]=real(1.0)
        for axis in range(2):
            exponent=a
            if axis==1:exponent=b
            for factor in range(exponent):
                previous=real(0.0)
                for jj in range(wp.static(count)):
                    j=wp.static(count-1)-jj;old=out[j]
                    value=real(0.0)
                    if folded:
                        value=mid[axis]*old+half[axis]*(real(j+1)/real(2*j+3))*previous
                        if j>0:value=value+half[axis]*(real(j)/real(2*j-1))*out[j-1]
                    else:
                        value=mid[axis]*old+half[axis]*real(j+1)/real(2*j+3)*previous
                        if j>0:value=value+half[axis]*real(j)/real(2*j-1)*out[j-1]
                    previous=old;out[j]=value
        return out

    prepare_line,endpoint,line=api.prepare_line,api.endpoint,api.line
    poly=wp.types.vector(length=12,dtype=real)

    @wp.func
    def existing_edge(p:vec,q:vec,plan:Plan):
        tangent=wp.normalize(q-p)
        lower=wp.dot(tangent,p);upper=wp.dot(tangent,q)
        off=p-lower*tangent
        height=tangent[1]*p[0]-tangent[0]*p[1]
        prepared_line=prepare_line(real(-1.0),lower,upper,off,2)
        group=plan.interior_start[0]
        first=plan.groups[group,2]
        integrals=poly()
        for j in range(12):
            if j<=9:
                integrals[j]=endpoint(plan,first+j,j,prepared_line.hi,prepared_line.ru,prepared_line.c2,prepared_line.tail_u,prepared_line.log_u)-endpoint(plan,first+j,j,prepared_line.lo,prepared_line.rl,prepared_line.c2,prepared_line.tail_l,prepared_line.log_l)
        return height*line(plan,group,tangent,prepared_line,integrals)*plan.factors[plan.offsets[1]]

    @wp.func
    def eligible(p:vec,q:vec):
        return wp.dot(p,p)<real(.25) and wp.dot(q,q)<real(.25) and real(5.0)*wp.dot(p,q)>wp.dot(p,p)+wp.dot(q,q)

    @wp.func
    def forward_eligible(p:vec,q:vec):
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        return wp.dot(half,half)>real(0.0) and wp.dot(mid,mid)<=wp.dot(half,half)

    @wp.func
    def finite_edge(p:vec,q:vec):
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        A=wp.dot(half,half);C=wp.dot(mid,mid);B=real(2.0)*wp.dot(mid,half)
        seed=prepare(p,q);mu3=radial3(seed)
        for k in range(4):seed[k]=renew(seed[k])
        mu5=radial5(seed)
        P=legendre(p,q,0,9,False)
        q20=C+A/real(3.0);q21=B;q22=real(2.0)*A/real(3.0)
        q40=C*C+(B*B+real(2.0)*A*C)/real(3.0)+A*A/real(5.0)
        q41=real(2.0)*B*C+real(6.0)*A*B/real(5.0)
        q42=real(2.0)*(B*B+real(2.0)*A*C)/real(3.0)+real(4.0)*A*A/real(7.0)
        q43=real(4.0)*A*B/real(5.0);q44=real(8.0)*A*A/real(35.0)
        i2=P[0]*q20+P[1]*q21/real(3.0)+P[2]*q22/real(5.0)
        i4=P[0]*q40+P[1]*q41/real(3.0)+P[2]*q42/real(5.0)+P[3]*q43/real(7.0)+P[4]*q44/real(9.0)
        i3=real(0.0);i5=real(0.0)
        for j in range(10):
            i3=i3+P[j]*mu3[j]*real(.5)
            i5=i5+P[j]*mu5[j]*real(.5)
        value=real(7.0)/real(11.0)*P[0]-real(70.0)/real(13.0)*i2+real(140.0)/real(14.0)*i3-real(105.0)/real(15.0)*i4+real(28.0)/real(16.0)*i5
        flux=(q[1]-p[1])*p[0]-(q[0]-p[0])*p[1]
        return flux*value/real(wp.pi)

    @wp.func
    def stream_edge(p:vec,q:vec,weighted:bool,folded:bool,reciprocal:bool,forward:bool):
        # Consume one radial contribution at a time. The short-edge variants
        # use the same 20-row system; the long-edge chart stops at degree nine.
        # Changed summation orders are checked against the independent oracle.
        mid=(p+q)*real(.5);half=(q-p)*real(.5)
        A=wp.dot(half,half);C=wp.dot(mid,mid);B=real(2.0)*wp.dot(mid,half)
        P=legendre(p,q,0,9,folded)
        q20=C+A/real(3.0);q21=B;q22=real(2.0)*A/real(3.0)
        q40=C*C+(B*B+real(2.0)*A*C)/real(3.0)+A*A/real(5.0)
        q41=real(2.0)*B*C+real(6.0)*A*B/real(5.0)
        q42=real(2.0)*(B*B+real(2.0)*A*C)/real(3.0)+real(4.0)*A*A/real(7.0)
        q43=real(4.0)*A*B/real(5.0);q44=real(8.0)*A*A/real(35.0)
        i2=P[0]*q20+P[1]*q21/real(3.0)+P[2]*q22/real(5.0)
        i4=P[0]*q40+P[1]*q41/real(3.0)+P[2]*q42/real(5.0)+P[3]*q43/real(7.0)+P[4]*q44/real(9.0)
        even=real(7.0)/real(11.0)*P[0]-real(70.0)/real(13.0)*i2
        i3=real(0.0);i5=real(0.0)
        if forward:
            seed_forward=prepare_forward(p,q)
            i3=forward3(seed_forward,P);i5=forward5(seed_forward,P)
        else:
            seed=prepare(p,q)
            if reciprocal:i3=reciprocal3(seed,P)
            elif folded:i3=folded3(seed,P)
            elif weighted:i3=weighted3(seed,P)
            else:i3=contract3(seed,P)
            for k in range(4):seed[k]=renew(seed[k])
            if reciprocal:i5=reciprocal5(seed,P)
            elif folded:i5=folded5(seed,P)
            elif weighted:i5=weighted5(seed,P)
            else:i5=contract5(seed,P)
        value=even+real(140.0)/real(14.0)*i3-real(105.0)/real(15.0)*i4+real(28.0)/real(16.0)*i5
        flux=(q[1]-p[1])*p[0]-(q[0]-p[0])*p[1]
        return flux*value/real(wp.pi)

    # Separate kernels permit instruction/resource attribution for each formula.
    def build(alternative,edge_only,stream=False,weighted=False,folded=False,reciprocal=False,long_edge=False):
        @wp.kernel(module='unique',enable_backward=False)
        def evaluate(vertices:wp.array2d(dtype=vec),queries:wp.array(dtype=vec),plan:Plan,out:wp.array(dtype=real)):
            row=wp.tid();total=real(0.0)
            for edge in range(wp.static(1 if edge_only else 3)):
                face=edge
                if wp.static(edge_only):face=wp.static(edge_index)
                p=vertices[row,face]-queries[row]
                q=vertices[row,(face+1)%3]-queries[row]
                value=real(0.0)
                if wp.static(alternative):
                    if eligible(p,q):
                        if wp.static(stream):value=stream_edge(p,q,wp.static(weighted),wp.static(folded),wp.static(reciprocal),False)
                        else:value=finite_edge(p,q)
                    else:
                        if wp.static(long_edge):
                            if forward_eligible(p,q):value=stream_edge(p,q,True,True,True,True)
                            else:value=existing_edge(p,q,plan)
                        else:value=existing_edge(p,q,plan)
                else:value=existing_edge(p,q,plan)
                total=total+value
            out[row]=total
        return evaluate

    @wp.kernel(module='unique',enable_backward=False)
    def canonical_control(facets:wp.array2d(dtype=vec),queries:wp.array(dtype=vec),plan:Plan,
                          work:wp.array2d(dtype=real),out:wp.array(dtype=real)):
        row=wp.tid()
        api.element(queries[row],real(1.0),facets,0,3,plan,work,row)
        out[row]=api.output(plan,work,row,0)

    return SimpleNamespace(real=real,vec=vec,Plan=Plan,canonical_control=canonical_control,
        existing_edge=build(False,True),finite_edge=build(True,True),
        existing_triangle=build(False,False),finite_triangle=build(True,False),
        stream_edge=build(True,True,True),stream_triangle=build(True,False,True),
        weighted_edge=build(True,True,True,True),weighted_triangle=build(True,False,True,True),
        folded_edge=build(True,True,True,True,True),folded_triangle=build(True,False,True,True,True),
        reciprocal_edge=build(True,True,True,True,True,True),reciprocal_triangle=build(True,False,True,True,True,True),
        long_edge=build(True,True,True,True,True,True,True),long_triangle=build(True,False,True,True,True,True,True))
