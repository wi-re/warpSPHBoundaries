"""Fixed-profile solid-simplex native code generation.

The regular 3D flux seeds come from the validated shared-edge research body.
Only occupancy, gradient and first-gradient moment reductions are generated.
There is no request interpreter, FEM coefficient input or runtime moment DAG.
"""
from fractions import Fraction as F
from math import pi

TET_TEMPLATE = r'''
using T=SCALAR;
#define LD(...) (*wp::address(__VA_ARGS__))
struct V {T x,y,z;};
auto add=[](V a,V b){return V{a.x+b.x,a.y+b.y,a.z+b.z};};
auto sub=[](V a,V b){return V{a.x-b.x,a.y-b.y,a.z-b.z};};
auto mul=[](V a,T b){return V{a.x*b,a.y*b,a.z*b};};
auto dot=[](V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;};
auto cv=[](auto a){return V{a[0],a[1],a[2]};};
// Compensated log(1+z), also available in Warp's restricted CPU math runtime.
auto log_one_plus=[](T z){T y=T(1)+z;return y==T(1)?z:logSUFFIX(y)*(z/(y-T(1)));};
T ih=T(1)/h;





// Regular flux: retain the exterior r^-3 tail on every face. No winding
// classification, separately subtracted solid angle, or face pruning.
ACCUMULATORS
auto angle=[](T lo,T hi,T b){
    return hi>lo?atan2SUFFIX(b*(hi-lo),b*b+lo*hi)/b:T(0);
};
FACE_STRUCT
CONSUMER
for(int edge=0;edge<6;++edge){
    auto ids=LD(g.edges,edge);V v=mul(sub(cv(LD(g.data,tet,ids[0])),cv(x)),ih),uvec=mul(sub(cv(LD(g.data,tet,ids[1])),cv(x)),ih);
    V tangent=cv(LD(g.data,tet,8+edge));
    T s0=dot(tangent,v),s1=dot(tangent,uvec);
    V off=sub(v,mul(tangent,s0)); T c2=dot(off,off);
    SINGULAR // Particle exactly on this edge line: w=0 limits.
    T l=0,u=0,rl=T(1),ru=T(1);bool inside=false;
    if(c2<T(1)){
        T cut=sqrtSUFFIX(T(1)-c2);
        l=s0>-cut?s0:-cut;u=s1<cut?s1:cut;inside=u>l;
        // Use the same projected geometry in every seed, including vertices
        // whose exact radius is zero but whose edge projection rounded.
        if(inside){rl=sqrtSUFFIX(l*l+c2);ru=sqrtSUFFIX(u*u+c2);}
    }
    if(!inside){l=T(0);u=T(0);}
    auto theta=[&](T lo,T hi,T rlo,T rhi,T a,T b){
        if(hi<=lo || a==T(0))return T(0);
        T D=hi*rlo-lo*rhi;
        if(lo*hi>T(0))D=c2*(hi-lo)*(hi+lo)/(hi*rlo+lo*rhi);
        T c=sqrtSUFFIX(c2),an=a/c,bn=b/c;
        return atan2SUFFIX(an*bn*D,bn*bn*rhi*rlo+an*an*lo*hi);
    };
    auto face_data=[&](int face,int incidence){
        Face f{};V normal=cv(LD(g.data,tet,4+face));
        f.d=dot(normal,off); f.a=fabsSUFFIX(f.d);f.a2=f.a*f.a;
        f.w=dot(cv(LD(g.data,tet,14+incidence)),off);f.apow=T(1);
        if(f.w==T(0)){f.a=T(0);f.a2=T(0);f.d=T(0);return f;}
        T b=fabsSUFFIX(f.w),k0=inside?angle(l,u,b):T(0),E=0;
        f.outside=inside?angle(s0,l,b)+angle(u,s1,b):angle(s0,s1,b);
        T tail_theta=inside?theta(s0,l,sqrtSUFFIX(s0*s0+c2),rl,f.a,b)+theta(u,s1,ru,sqrtSUFFIX(s1*s1+c2),f.a,b):
            theta(s0,s1,sqrtSUFFIX(s0*s0+c2),sqrtSUFFIX(s1*s1+c2),f.a,b);
        T sign=f.d>T(0)?T(1):f.d<T(0)?T(-1):T(0);
        // Faces outside the ball have S_-3,1=0. Their regular full-face
        // flux therefore uses coefficient 1 here, rather than a.
        m0-=A0*sign*f.w*(tail_theta/b-(f.a<T(1)?f.a:T(1))*f.outside);
        if(f.a>=T(1)){f.w=T(0);f.a=T(0);f.a2=T(0);f.d=T(0);return f;}
        if(inside)E=theta(l,u,rl,ru,f.a,b)/b-k0;
        f.c_odd=f.a*E; // J_-1 is added after computing it once for both faces.
        return f;
    };
    Face f0=face_data(ids[2],2*edge),f1=face_data(ids[3],2*edge+1);
    if(f0.w==T(0) && f1.w==T(0))continue;
    T j_even=inside?u-l:T(0),j_odd=0;
    if(inside){
        T c=sqrtSUFFIX(c2);
        if(l>=T(0))j_odd=log_one_plus(((u-l)+(u-l)*(u+l)/(ru+rl))/(l+rl));
        else if(u<=T(0))j_odd=log_one_plus(((u-l)-(u-l)*(u+l)/(ru+rl))/(-u+ru));
        else j_odd=log_one_plus((u+u*u/(ru+c))/c)+log_one_plus((-l+l*l/(rl+c))/c);
    }
    // C_1=J_-1+a E; begin the parity recurrence with C_-1=E/a.
    // Its first update is handled explicitly to avoid the division by a.
    POTENTIAL
T rlpow=T(1),rupow=T(1);
    STEPS
    m0+=f0.d*f0.w*f0.p+f1.d*f1.w*f1.p;
    CONSUME
}
'''


def polynomial(kernel):
    if kernel not in ('w2','w4'):raise ValueError('solid kernels support w2/w4')
    power,poly=(4,[F(1),F(4)]) if kernel=='w2' else (6,[F(1),F(6),F(35,3)])
    from math import comb
    out=[F(0)]*(power+len(poly))
    for i in range(power+1):
        for j,c in enumerate(poly):out[i+j]+=(-1)**i*comb(power,i)*c
    return {i:c for i,c in enumerate(out) if c}


def normalizer(dimension,phi):
    radial=sum(c/F(n+dimension) for n,c in phi.items())
    return float(1/((2 if dimension==2 else 4)*radial))/pi


def literal(value):return f'T({float(value):.17g})'


def common(precision):
    real,suffix=('float','f') if precision=='float32' else ('double','')
    return f'''using T={real};
#define LD(...) (*wp::address(__VA_ARGS__))
struct V {{T x,y,z;}};
auto add=[](V a,V b){{return V{{a.x+b.x,a.y+b.y,a.z+b.z}};}};
auto sub=[](V a,V b){{return V{{a.x-b.x,a.y-b.y,a.z-b.z}};}};
auto mul=[](V a,T b){{return V{{a.x*b,a.y*b,a.z*b}};}};
auto dot=[](V a,V b){{return a.x*b.x+a.y*b.y+a.z*b.z;}};
auto cv=[](auto a){{return V{{a[0],a[1],a[2]}};}};
auto log_one_plus=[](T z){{T y=T(1)+z;return y==T(1)?z:log{suffix}(y)*(z/(y-T(1)));}};
'''


def auxiliary(phi):
    # ell'(r)=r phi(r); ell(1)=0.  lap is phi'(r)/r.
    ell={n+2:c/F(n+2) for n,c in phi.items()}
    ell[0]=-sum(ell.values())
    lap={n-2:n*c for n,c in phi.items() if n>=2}
    return {'lap':lap,'first':ell,'cover':{0:F(-1),1:F(1)}}


def outputs(dimension,bundle,C,cover_mode='area'):
    values=['C*m0']
    if bundle!='density':values += ['-C*ih*G.'+a for a in 'xyz'[:dimension]]
    if bundle in ('lean','wcsph','wcsph_extended'):
        values += ['C*(m0-vxx)','-C*vxy']
        if dimension==2:values+=['C*(m0-vyy)']
        else:values+=['-C*vxz','C*(m0-vyy)','-C*vyz','C*(m0-vzz)']
    if bundle in ('wcsph','wcsph_extended'):values+=['C*ih*ih*lap']
    if bundle=='wcsph_extended':
        values+=['C*h*first.'+a for a in 'xyz'[:dimension]]
        if cover_mode=='gradient':
            if dimension!=2:raise ValueError('Normalized cone gradient requires a 2D polygon')
            values += [literal(3/pi)+'*ih*cover.'+a for a in 'xy']
        else:values+=['-'+('*'.join(['h']*dimension))+'*cover.'+a for a in 'xyz'[:dimension]]
    return f'T C={literal(C)};\n'+''.join(f'LD(output,{i},row)={v};\n' for i,v in enumerate(values))+'#undef LD\nreturn T(0);\n'


def tetrahedron(kernel,bundle,precision):
    phi=polynomial(kernel)
    aux=auxiliary(phi) if bundle=='wcsph_extended' else ({'lap':auxiliary(phi)['lap']} if bundle=='wcsph' else {})
    coeff={name:{n+2:c/F(n+2) for n,c in profile.items()} for name,profile in aux.items()}
    last=max([max(phi)+2]+[max(c) for c in coeff.values()])
    p={n+2:c/F((n+3)*(n+2)) for n,c in phi.items()}
    S={n+2:c/F(n+2) for n,c in phi.items()}
    A0=sum(c/F(n+3) for n,c in phi.items());A1=sum(S.values())
    code=TET_TEMPLATE.replace('SCALAR','float' if precision=='float32' else 'double').replace('SUFFIX','f' if precision=='float32' else '')
    acc='T m0=0;'
    if bundle!='density':acc+='V G{0,0,0};'
    if bundle in ('lean','wcsph','wcsph_extended'):acc+='T vxx=0,vxy=0,vxz=0,vyy=0,vyz=0,vzz=0;'
    for name in aux:acc+=('T lap=0;' if name=='lap' else f'V {name}{{0,0,0}};')
    code=code.replace('ACCUMULATORS',acc)
    code=code.replace('FACE_STRUCT','struct Face {T d,a,a2,w,outside,apow,c_even,c_odd,p'+(',S' if bundle!='density' else '')+''.join(','+n for n in aux)+';};')
    code=code.replace('A0',literal(A0));consumer='';consume=''
    if bundle!='density':
        consumer='''auto consume=[&](int face,int incidence,T d,T S,T L AUXARGS){
 V n=cv(LD(g.data,tet,4+face));G=add(G,mul(n,S));
'''
        if bundle in ('lean','wcsph','wcsph_extended'):consumer+='''V mu=cv(LD(g.data,tet,14+incidence));V U=add(mul(n,d*S),mul(mu,L));
 vxx+=U.x*n.x;vyy+=U.y*n.y;vzz+=U.z*n.z;
 vxy+=T(.5)*(U.x*n.y+U.y*n.x);vxz+=T(.5)*(U.x*n.z+U.z*n.x);vyz+=T(.5)*(U.y*n.z+U.z*n.y);
'''
        consumer=consumer.replace(' AUXARGS',''.join(',T '+n+'_value' for n in aux))
        for name in aux:
            consumer+=('lap+=d*lap_value;\n' if name=='lap' else f'{name}=add({name},mul(n,{name}_value));\n')
        consumer+='};\n'
        consume='\n'.join(f'consume(ids[{2+i}],2*edge+{i},f{i}.d,f{i}.w*f{i}.S,'+('L' if bundle in ('lean','wcsph','wcsph_extended') else 'T(0)')+''.join(f',f{i}.w*f{i}.{n}' for n in aux)+');' for i in (0,1))
    code=code.replace('CONSUMER',consumer).replace('CONSUME',consume)
    if bundle in ('lean','wcsph','wcsph_extended'):
        singular='''if(c2==T(0)){
 T lo=s0>T(-1)?s0:T(-1),hi=s1<T(1)?s1:T(1);
 if(hi>lo){T L=-'''+literal(A1)+'''*(hi-lo);T pl=1,pu=1;
'''
        for m in range(1,last+1):
            singular+='pl*=fabs'+('f' if precision=='float32' else '')+'(lo);pu*=fabs'+('f' if precision=='float32' else '')+'(hi);\n'
            if m in S:singular+='L+='+literal(S[m]/F(m+1))+'*(hi*pu-lo*pl);\n'
        singular+='consume(ids[2],2*edge,0,0,L'+',0'*len(aux)+');consume(ids[3],2*edge+1,0,0,L'+',0'*len(aux)+');}\ncontinue;} '
    else:singular='if(c2==T(0))continue;'
    code=code.replace('SINGULAR',singular)
    code=code.replace('POTENTIAL','T L=-'+literal(A1)+'*j_even;' if bundle in ('lean','wcsph','wcsph_extended') else '')
    steps=[]
    for m in range(1,last+1):
        parity='odd' if m%2 else 'even';steps.append('{T jm2=j_'+parity+';')
        for f in (0,1):
            recurrence=f'jm2+f{f}.c_odd' if m==1 else f'jm2+f{f}.a2*f{f}.c_{parity}'
            steps.append(f'f{f}.c_{parity}={recurrence};f{f}.apow*=f{f}.a;T t{f}=f{f}.c_{parity}+(T(1)-f{f}.apow)*f{f}.outside;')
            if m in p:steps.append(f'f{f}.p+={literal(p[m])}*t{f};')
            if bundle!='density' and m in S:steps.append(f'f{f}.S+={literal(S[m])}*t{f};')
            for name,c in coeff.items():
                if m in c:steps.append(f'f{f}.{name}+={literal(c[m])}*t{f};')
        if m<last or bundle in ('lean','wcsph','wcsph_extended'):
            steps.append(f'rlpow*=rl;rupow*=ru;j_{parity}=(u*rupow-l*rlpow+T({m})*c2*jm2)*{literal(F(1,m+1))};')
        if bundle in ('lean','wcsph','wcsph_extended') and m in S:steps.append(f'L+={literal(S[m])}*j_{parity};')
        steps.append('}')
    return code.replace('STEPS','\n'.join(steps))+outputs(3,bundle,normalizer(3,phi))


def triangle(kernel,bundle,precision,compact_edge=False,derivatives=False,activity=False,cover_mode='area'):
    if cover_mode not in ('area','gradient') or (cover_mode=='gradient' and (not compact_edge or bundle!='wcsph_extended')):
        raise ValueError('Normalized cone gradient requires the compact extended polygon')
    phi=polynomial(kernel);suffix='f' if precision=='float32' else ''
    aux=auxiliary(phi) if bundle=='wcsph_extended' else ({'lap':auxiliary(phi)['lap']} if bundle=='wcsph' else {})
    if derivatives is True:
        if not compact_edge or bundle!='lean':raise ValueError('Moment products require the compact lean polygon')
        aux={'lap':auxiliary(phi)['lap']}
    elif derivatives == 'laplacian':
        if not compact_edge or bundle!='wcsph':raise ValueError('Laplacian products require the compact wcsph polygon')
        lap=auxiliary(phi)['lap']
        aux={'lap':lap,'dlap':{n-2:n*c for n,c in lap.items() if n},'hlap':{n:n*c for n,c in lap.items() if n}}
    elif derivatives == 'extras':
        if not compact_edge or bundle!='wcsph_extended':raise ValueError('Extra products require the compact extended polygon')
        base=auxiliary(phi)
        aux={'first':base['first'],'cover':base['cover'],'invq':{-1:F(1)},'mh':{n+2:c for n,c in phi.items()}}
    elif derivatives is not False:raise ValueError('Invalid polygon derivative product')
    if activity and (not compact_edge or bundle not in ('wcsph','wcsph_extended') or derivatives):
        raise ValueError('Laplacian activity requires a primal compact wcsph polygon')
    last=max([max(phi)]+[max(c) for c in aux.values()])
    code=common(precision)+'''T ih=T(1)/h,m0=0;
 V G{0,0,0};T vxx=0,vxy=0,vyy=0;
 for(int edge=0;edge<3;++edge){
 V v=mul(sub(cv(LD(g.data,tet,edge)),cv(x)),ih);
 V end=mul(sub(cv(LD(g.data,tet,(edge+1)%3)),cv(x)),ih);
 V n=cv(LD(g.data,tet,3+edge)),t=cv(LD(g.data,tet,6+edge));
 T s0=dot(v,t),s1=dot(end,t),w=dot(v,n),c2=w*w;
 T l=0,u=0,rl=1,ru=1;bool inside=false;
 if(c2<T(1)){T cut=SQRT(T(1)-c2);l=s0>-cut?s0:-cut;u=s1<cut?s1:cut;inside=u>l;
 if(inside){rl=SQRT(l*l+c2);ru=SQRT(u*u+c2);}}
 auto angle=[](T lo,T hi,T b){return hi>lo?ATAN2(b*(hi-lo),b*b+lo*hi)/b:T(0);};
 T E=0,F=0,B=0;
 if(inside){
  if(c2==T(0)){
'''
    if derivatives is True:
        code=code.replace('for(int edge=0;', _moment_product_accumulators()+'for(int edge=0;')
    elif derivatives == 'laplacian':
        code=code.replace('for(int edge=0;', 'T Jlx=0,Jly=0,Jlh=0;for(int edge=0;')
    if derivatives == 'extras':code=code.replace('for(int edge=0;', 'T Kxx=0,Kxy=0,Kyx=0,Kyy=0,Khx=0,Khy=0;for(int edge=0;')
    code=code.replace('for(int edge=0;', ''.join('T lap=0;' if n=='lap' else f'V {n}{{0,0,0}};' for n in aux)+'for(int edge=0;')
    if compact_edge:
        # One directed polygon edge: endpoints, outward normal and tangent.
        # The caller's indicator supplies the exterior angular flux separately.
        code=code.replace('edge<3','edge<1').replace('(edge+1)%3','1')
        code=code.replace('3+edge','2').replace('6+edge','3')
        code=code.replace('T l=0,u=0', 'w=side==0?T(0):(side>0?ABS(w):-ABS(w));c2=w*w;\n T l=0,u=0')
    code=code.replace('T E=0,F=0,B=0;', 'T E=0,F=0,B=0;'+''.join(f'T E_{n}=0;' for n in aux))
    code+='T pl0=1,pu0=1;\n'
    for n in range(last+1):
        if n:code+='pl0*=ABS(l);pu0*=ABS(u);\n'
        j=f'(u*pu0-l*pl0)*{literal(F(1,n+1))}'
        if n in phi:
            if bundle!='density':code+=f'E+={literal(phi[n])}*{j};\n'
            code+=f'F+={literal(phi[n]/F(n+2))}*{j};\n'
        for name,c in aux.items():
            if n in c:code+=f'E_{name}+={literal(c[n])}*{j};\n'
    code+='''}else{
 T j_even=u-l,j_odd=0,c=SQRT(c2);
 if(l>=T(0))j_odd=log_one_plus(((u-l)+(u-l)*(u+l)/(ru+rl))/(l+rl));
 else if(u<=T(0))j_odd=log_one_plus(((u-l)-(u-l)*(u+l)/(ru+rl))/(-u+ru));
 else j_odd=log_one_plus((u+u*u/(ru+c))/c)+log_one_plus((-l+l*l/(rl+c))/c);
 T pl=1,pu=1;
'''
    for name,c in aux.items():
        if -1 in c:code+=f'E_{name}+={literal(c[-1])}*j_odd;\n'
    for m in range(last+1):
        parity='even' if m%2==0 else 'odd'
        if m:
            code+='pl*=rl;pu*=ru;\n'
            code+=f'j_{parity}=(u*pu-l*pl+T({m})*c2*j_{parity})*{literal(F(1,m+1))};\n'
        if m in phi:
            if bundle!='density':code+=f'E+={literal(phi[m])}*j_{parity};\n'
            code+=f'F+={literal(phi[m]/F(m+2))}*j_{parity};\n'
        for name,c in aux.items():
            if m in c:code+=f'E_{name}+={literal(c[m])}*j_{parity};\n'
    code+='}\n'
    if bundle in ('lean','wcsph','wcsph_extended'):
        code+='T bl=rl,bu=ru;\n'
        for m in range(2,last+3):
            code+='bl*=rl;bu*=ru;\n'
            if m-2 in phi:code+=f'B+={literal(phi[m-2]/F(m))}*(bu-bl);\n'
    code+='}\n'
    A1=sum(c/F(n+2) for n,c in phi.items())
    if compact_edge:
        code+='''if(w!=T(0) && inside){
 T b=ABS(w);
 m0+=w*(F-(unsplit?T(0):'''+literal(A1)+''')*angle(l,u,b));
 }
'''
    else:
        code+='''if(w!=T(0)){
 T b=ABS(w),outside=inside?angle(s0,l,b)+angle(u,s1,b):angle(s0,s1,b);
 m0+=w*(F+'''+literal(A1)+'''*outside);
 }
'''
    if bundle!='density':code+='G=add(G,mul(n,E));\n'
    if bundle in ('lean','wcsph','wcsph_extended'):code+='''V U=add(mul(n,w*E),mul(t,B));
 vxx+=U.x*n.x;vyy+=U.y*n.y;vxy+=T(.5)*(U.x*n.y+U.y*n.x);
'''
    for name in aux:
        code+=('lap+=w*E_lap;\n' if name=='lap' else f'{name}=add({name},mul(n,E_{name}));\n')
    if derivatives is True:code+=_moment_product_edge(phi)
    elif derivatives == 'laplacian':code+=_laplacian_product_edge(aux['lap'])
    elif derivatives == 'extras':
        code+='if(inside){V Vq=add(mul(n,w*E_invq),mul(t,ru-rl));\nKxx+=n.x*Vq.x;Kxy+=n.x*Vq.y;Kyx+=n.y*Vq.x;Kyy+=n.y*Vq.y;Khx+=n.x*(u-l);Khy+=n.y*(u-l);\n}\n'
    code+='}\n'
    for name,fun in [('SQRT','sqrt'),('ABS','fabs'),('ATAN2','atan2'),('POW','pow')]:code=code.replace(name,fun+suffix)
    if derivatives is True:return code+_moment_product_outputs(normalizer(2,phi))
    if derivatives == 'laplacian':
        return code+'T C='+literal(normalizer(2,phi))+';\n'+''.join(f'LD(output,{i},row)=-C*ih*ih*ih*Jl{v};\n' for i,v in enumerate('xyh'))+'#undef LD\nreturn T(0);\n'
    if derivatives == 'extras':
        values=['-C*vxx','-C*vxy','-C*mh.x','-C*vxy','-C*vyy','-C*mh.y','h*Kxx','h*Kxy','h*Khx','h*Kyx','h*Kyy','h*Khy']
        if cover_mode=='gradient':
            K=literal(-3/pi)+'*ih*ih*'
            values[6:]=[K+'Kxx',K+'Kxy',K+'(Khx+T(3)*cover.x)',K+'Kyx',K+'Kyy',K+'(Khy+T(3)*cover.y)']
        return code+'T C='+literal(normalizer(2,phi))+';\n'+''.join(f'LD(output,{i},row)={v};\n' for i,v in enumerate(values))+'#undef LD\nreturn T(0);\n'
    result=outputs(2,bundle,normalizer(2,phi),cover_mode=cover_mode)
    if activity:result=result.replace('#undef LD','LD(activity,0,row)=FB_RAW_LAPLACIAN;\n#undef LD')
    return code+result


def _moment_product_accumulators():
    # Boundary identities for d/dx, d/dy and d/dh of lambda, G and Cov.
    return 'T '+','.join('J'+str(i)+'=0' for i in range(15))+';\n'


def _moment_product_edge(phi):
    # r/h = n*w + t*s along a clipped edge. D_j = int s^j phi'(q)/q ds.
    # D1..D3 follow integration by parts, so no new profile compiler is needed.
    def value(r):
        result='T(0)'
        for n in range(max(phi),-1,-1):result='('+result+'*'+r+'+'+literal(phi.get(n,F(0)))+')'
        return result
    code='if(inside){\nT fl='+value('rl')+',fu='+value('ru')+';\n'
    code+='T D0=E_lap,D1=fu-fl,D2=u*fu-l*fl-E,D3=u*u*fu-l*l*fl-T(2)*B;\n'
    code+='V V1=add(mul(n,w*D0),mul(t,D1));\n'
    code+='V R=add(mul(U,T(2)),add(mul(n,w*(w*w*D0+D2)),mul(t,w*w*D1+D3)));\n'
    def q(a,b):return f'(n.{a}*n.{b}*w*w*D0+(n.{a}*t.{b}+t.{a}*n.{b})*w*D1+t.{a}*t.{b}*D2)'
    j=0
    for a in 'xy':
        for b in 'xy':code+=f'J{j}+=n.{a}*V1.{b};\n';j+=1
        code+=f'J{j}+=n.{a}*(T(2)*E+w*w*D0+D2);\n';j+=1
    for a,b in [('x','x'),('x','y'),('y','y')]:
        for k in 'xy':
            left=f'n.{b}*'+q(a,k)+(f'+n.{b}*E' if a==k else '')
            right=f'n.{a}*'+q(b,k)+(f'+n.{a}*E' if b==k else '')
            code+=f'J{j}+=T(.5)*({left}+{right});\n';j+=1
        code+=f'J{j}+=T(.5)*(n.{b}*R.{a}+n.{a}*R.{b});\n';j+=1
    assert j==15
    return code+'}\n'


def _moment_product_outputs(C):
    values=['-C*ih*G.x','-C*ih*G.y','-C*ih*(vxx+vyy)']
    values += [f'C*ih*ih*J{i}' for i in range(6)]
    for offset,(a,b) in zip((6,9,12),[('x','x'),('x','y'),('y','y')]):
        for k in range(3):
            correction=('-G.'+'xy'[k] if k<2 else '-(vxx+vyy)') if a==b else ''
            values.append(f'C*ih*(J{offset+k}{correction})')
    return 'T C='+literal(C)+';\n'+''.join(f'LD(output,{i},row)={v};\n' for i,v in enumerate(values))+'#undef LD\nreturn T(0);\n'


def _laplacian_product_edge(lap):
    # Differentiate w*int L(sqrt(w*w+s*s)) ds in physical x/y/h.
    # Kernel-endpoint terms vanish. M=L'/q includes a q^-1 term for C2;
    # its existing log recurrence is used only when w!=0, where it is finite.
    def value(r):
        result='T(0)'
        for n in range(max(lap),-1,-1):result='('+result+'*'+r+'+'+literal(lap.get(n,F(0)))+')'
        return result
    return ('if(inside){T delta='+value('ru')+'-'+value('rl')+';\n'
            'Jlx+=n.x*E_lap+w*(n.x*w*E_dlap+t.x*delta);\n'
            'Jly+=n.y*E_lap+w*(n.y*w*E_dlap+t.y*delta);\n'
            'Jlh+=w*(T(4)*E_lap+E_hlap);\n}\n')
