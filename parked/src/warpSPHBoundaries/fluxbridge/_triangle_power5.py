"""Scalar W2^5 triangle primitive, using positive Bernstein line contractions.

No sampled integration, profile tables or global/local arrays. Exact compiler
algebra supplies positive Bernstein literals. Regular/tail Green charts and
finite recurrences consume at most 28 named polynomial scalars. This is a P0 candidate,
not qualification of full tensile jets, weighted requests or other kernel powers.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, log, pi
from types import SimpleNamespace
import warp as wp

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


def _coefficients(differential=False):
    # (r F' + 2 F) = f, f=(1-r)^20*(1+4r)^5; all Bernstein
    # coefficients of F in degree 25 are nonnegative. g=r*F has degree 26.
    previous=F(0); values=[F(0)]
    for i in range(26):
        f=F(comb(5,i)*5**i,comb(25,i)) if i<=5 else F(0)
        previous=f if differential else (f+i*previous)/(i+2)
        values.append(F(i+1,26)*previous)
    return tuple(values),previous


def _seed_source(precision,degree=26,*,positive_kappa=.08,positive_tolerance=None):
    threshold='.08' if positive_kappa==.08 else repr(positive_kappa)
    logarithm='logf' if precision=='float32' else 'log'
    harmonic=sum(F(1,j) for j in range(1,degree+1))
    epsilon=2.**(-28 if precision=='float32' else -58) if positive_tolerance is None else positive_tolerance
    cap=256 if precision=='float32' else 640
    continuation=36 if precision=='float32' else 64
    prefactors=[]
    for i in range(degree+1):
        pref=F(2,2*i+1)
        for j in range(i+1,degree+1):pref*=F(2*j,2*j+1)
        prefactors.append(pref)
    selected=f'T({float(prefactors[-1])!r})'
    for i in range(degree-1,-1,-1):selected=f'(i=={i}?T({float(prefactors[i])!r}):{selected})'
    return f'''auto seed=[](int i,T kappa) {{
    T z=T(1)-kappa;
    if(kappa>=T({threshold})) {{
        T pref={selected};
        T term=T(1),sum=T(1),residual=T(0);
        bool bounded=false;
        for(int k=0;k<{cap};++k) {{
            term*=z*(T((2*k+1)*({degree+1}-i+k))/T((k+1)*({2*degree+3}+2*k)));
            T value=term-residual,next=sum+value;
            residual=(next-sum)-value;sum=next;
            if(term<=T({epsilon!r})*kappa*sum) {{bounded=true;break;}}
        }}
        if(!bounded) return T(NAN);
        return pref*sum;
    }}
    // Integer-difference continuation at 1-z=kappa. Up to i=5
    // occurs through degree 66; the finite part has at most five terms.
    T finite=T(0);
    if(i>0) {{
        T term=T(1);finite=term;
        for(int k=0;k<i-1;++k) {{
            term*=kappa*((T(k)+T(.5))/T(k+1))*(T({degree+1}-i+k)/T(1-i+k));
            finite+=term;
        }}
        finite/=T(i);
    }}
    T pref=T(1),D=T({float(-harmonic)+2*log(2)!r})-{logarithm}(kappa);
    for(int j=0;j<i;++j) {{
        pref*=kappa*(T({degree}-j)*(T(j)+T(.5)))/T((j+1)*(j+1));
        D+=T(1)/T(j+1)-T(2)/T(2*j+1);
    }}
    T term=T(1),sum=T(0),residual=T(0);
    for(int k=0;k<{continuation};++k) {{
        T value=term*D-residual,next=sum+value;
        residual=(next-sum)-value;sum=next;
        term*=kappa*(T((2*(i+k)+1)*({degree+1}+k))/T(2*(k+1)*(i+1+k)));
        D+=T(1)/T(k+1)+T(1)/T(k+i+1)-T(1)/(T(k+i)+T(.5))-T(1)/T(k+{degree+1});
    }}
    return finite+(i%2?-pref:pref)*sum;
}};
'''


def _source(precision,differential=False):
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt'
    logarithm='logf' if precision=='float32' else 'log'
    fma='fmaf' if precision=='float32' else 'fma'
    coefficients,_=_coefficients(differential)
    source=f'''using T={scalar};
T a=wp::abs(s);
if(a==T(0)) return T(0);
T R={sqrt}({fma}(c,c,a*a)),span=a*a/(R+c);
T kappa=T(2)*c/(R+c),z=T(1)-kappa;
'''+_seed_source(precision)
    for i,value in enumerate(coefficients):source+=f'T v{i}=T({float(value)!r});\n'
    # Restrict g from [0,1] to [c,R] in place, using only named scalars.
    # The saved right/left sides of the de Casteljau triangles fit the same
    # 27 live variables. There is no indexed private polynomial array.
    for level in range(1,27):
        for j in range(27-level):
            source+=f'v{j}={fma}(T(1)-c,v{j},c*v{j+1});\n'
    source+='T t=span/(T(1)-c);\n'
    for level in range(1,27):
        for j in range(26,level-1,-1):
            source+=f'v{j}={fma}(T(1)-t,v{j-1},t*v{j});\n'
    source+='if(c==T(0)) return (s<T(0)?T(-1):T(1))*('+ '+'.join(f'v{i}/T({i})' for i in range(1,27))+');\n'
    source+='''int center=0;
for(int i=0;i<26;++i) if(T(i+1)+kappa*(T(i-26)+T(.5))<T(0)) center=i+1;
T left=seed(center,kappa),right=seed(center+1,kappa),total=T(0);
'''
    for i in range(26):source+=f'if(center=={i}) total={fma}(v{i},left,v{i+1}*right);\n'
    source+='T low=left,high=right;\n'
    for i in range(24,-1,-1):
        source+=f'''if({i}<center) {{
T A=kappa*T({(26-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-26!r}));
T value={fma}(-B,low,T({(i+1)*(i+2)})*high)/A;
total={fma}(v{i},value,total);high=low;low=value;
}}
'''
    source+='low=left;high=right;\n'
    for i in range(25):
        source+=f'''if({i}>=center) {{
T A=kappa*T({(26-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-26!r}));
T value={fma}(A,low,B*high)/T({(i+1)*(i+2)});
total={fma}(v{i+2},value,total);low=high;high=value;
}}
'''
    source+='return (s<T(0)?-total:total)*a/(R+c);'
    return source


def _tail_coefficients():
    # Q(r)=integral_r^1 t*f(t)dt, degree 27. Only coefficients 0..6
    # are nonzero; Q=(1-r)^21*P_6(r), with positive degree-six P.
    f=tuple(F(comb(5,i)*5**i,comb(25,i)) if i<=5 else F(0) for i in range(26))
    rf=(F(0),)+tuple(F(i+1,26)*x for i,x in enumerate(f))
    return tuple(sum(rf[j:],F(0))/27 for j in range(28))


def _tail_prefix_source(precision):
    # Used only in the near-closest chart c>4/9. No small-c rational seed
    # or new profile table is necessary. The existing degree-26 moments
    # drive degree-27 rational moments, consumed into Q immediately.
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt'
    fma='fmaf' if precision=='float32' else 'fma'
    eps=2.**(-28 if precision=='float32' else -58)
    cap=96 if precision=='float32' else 192
    source=f'''using T={scalar};
T a=wp::abs(s);if(a==T(0))return T(0);
T R={sqrt}({fma}(c,c,a*a)),span=a*a/(R+c),kappa=T(2)*c/(R+c);
'''+_seed_source(precision)
    for i,value in enumerate(_tail_coefficients()):source+=f'T v{i}=T({float(value)!r});\n'
    for level in range(1,28):
        for j in range(28-level):source+=f'v{j}={fma}(T(1)-c,v{j},c*v{j+1});\n'
    source+='T fraction=span/(T(1)-c);\n'
    for level in range(1,28):
        for j in range(27,level-1,-1):source+=f'v{j}={fma}(T(1)-fraction,v{j-1},fraction*v{j});\n'
    source+=f'''
int center=0;
for(int i=0;i<26;++i) if(T(i+1)+kappa*(T(i-26)+T(.5))<T(0))center=i+1;
T left=seed(center,kappa),right=seed(center+1,kappa);
T pref=T(1)/(T(center)+T(.5));
for(int j=center+1;j<=27;++j)pref*=T(j)/(T(j)+T(.5));
T z=span/(R+c),t=span/R,coefficient=T(1),binomial=T(1),beta=T(1),sum=T(1),residual=T(0);
bool bounded=false;
for(int k=0;k<{cap};++k){{
    binomial*=z*(T(k)+T(.5))/T(k+1);
    coefficient={fma}(t,coefficient,binomial);
    beta*=T(28-center+k)/(T(28+k)+T(.5));
    T term=coefficient*beta,value=term-residual,next=sum+value;
    residual=(next-sum)-value;sum=next;
    T ratio=t*(T(k)+T(2.5))/T(k+2);
    if(ratio<T(1)&&term*ratio<=T({eps!r})*(T(1)-ratio)*sum){{bounded=true;break;}}
}}
if(!bounded)return T(NAN);
T rational=pref*sum/R,total=T(0);
'''
    for i in range(26):source+=f'if(center=={i})total=v{i}*rational;\n'
    source+='T low=left,high=right,lam=rational;\n'
    for i in range(24,-1,-1):
        source+=f'''if({i}<center){{
T A=kappa*T({(26-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-26!r}));
T nu={fma}(-B,low,T({(i+1)*(i+2)})*high)/A;
lam={fma}(T(27),nu,-R*T({i+1})*lam)/(c*T({27-i}));
total={fma}(v{i},lam,total);high=low;low=nu;
}}
'''
    source+='low=left;high=right;lam=rational;\n'
    for i in range(27):
        source+=f'''if({i}>=center){{
lam={fma}(T(27),low,-c*T({27-i})*lam)/(R*T({i+1}));
total={fma}(v{i+1},lam,total);
'''
        if i<26:
            source+=f'''T A=kappa*T({(26-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-26!r}));
T nu={fma}(A,low,B*high)/T({(i+1)*(i+2)});low=high;high=nu;
'''
        source+='}\n'
    return source+'return total*a/(R+c);'


def _tail_support_source(precision):
    # Support-anchored, positive series. Only seven P_6 coefficients and
    # seven beta moments survive; all series updates are nonnegative.
    scalar='float' if precision=='float32' else 'double'
    sqrt='sqrtf' if precision=='float32' else 'sqrt'
    fma='fmaf' if precision=='float32' else 'fma'
    eps=2.**(-28 if precision=='float32' else -58)
    cap=256 if precision=='float32' else 576
    source=f'using T={scalar};T R=T(1)-d;\n'
    for i,value in enumerate(_tail_coefficients()[:7]):source+=f'T v{i}=T({float(value*F(comb(27,i),comb(6,i)))!r});\n'
    for level in range(1,7):
        for j in range(7-level):source+=f'v{j}={fma}(T(1)-R,v{j},R*v{j+1});\n'
    # Integral v^(21+k) P(1-d*v): exact beta moments, no samples.
    for i in range(7):
        beta=F(1,28*comb(27,6-i))*comb(6,i)
        source+=f'T m{i}=v{6-i}*T({float(beta)!r});\n'
    source+=f'''
T den=(T(1)-c)*(T(1)+c),A=d/den,gap=(A*c)*(A*c),alpha=d/(T(1)-c);
T binomial=T(1),previous=T(0),increment=T(0),coefficient=T(1),total=T(0),residual=T(0);
bool bounded=false;
for(int k=0;k<{cap};++k){{
T moment=m0+m1+m2+m3+m4+m5+m6,term=coefficient*moment;
T value=term-residual,next=total+value;residual=(next-total)-value;total=next;
T ratio=alpha*T(k+2)/T(k+1);
if(ratio<T(1)&&term*ratio<=T({eps!r})*(T(1)-ratio)*total){{bounded=true;break;}}
increment=(T(k)/T(k+1))*{fma}(A,increment,gap*previous);
T next_binomial={fma}(A,binomial,increment);previous=binomial;binomial=next_binomial;
coefficient={fma}(d,coefficient,binomial);
'''
    for i in range(7):source+=f'm{i}*=T(k+{22+i})/T(k+29);\n'
    source+='}\nif(!bounded)return T(NAN);\nT power=d;for(int i=1;i<22;++i)power*=d;\n'
    return source+f'return power*total/{sqrt}(den);'


@lru_cache(None)
def functions(precision,differential=False):
    if precision not in ('float32','float64'):raise ValueError('ordinary FP32/FP64 required')
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d

    @wp.func_native(_source(precision,differential))
    def primitive(s:real,c:real)->real: ...

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def multiply_add(a:real,b:real,c:real)->real: ...

    @wp.func_native(_tail_prefix_source(precision))
    def tail_prefix(s:real,c:real)->real: ...

    @wp.func_native(_tail_support_source(precision))
    def tail_support(d:real,c:real)->real: ...

    @wp.func
    def tail(s:real,c:real):
        # Integral from |s| to the support endpoint, not from the closest
        # point to |s|. The far chart therefore never subtracts full mass.
        radius=wp.sqrt(multiply_add(c,c,s*s))
        deficit=multiply_add(-s,s,(real(1)-c)*(real(1)+c))/(real(1)+radius)
        value=real(0)
        if deficit>real(0):
            if deficit<=real(.9)*(real(1)-c):
                value=tail_support(deficit,c)
            else:
                cut=wp.sqrt((real(1)-c)*(real(1)+c))
                value=tail_prefix(cut,c)-tail_prefix(s,c)
        return value

    @wp.func
    def tail_edge(p:vec,q:vec,tangent:vec):
        lower=multiply_add(tangent[0],p[0],tangent[1]*p[1]);upper=multiply_add(tangent[0],q[0],tangent[1]*q[1])
        base=p
        if wp.dot(q,q)<wp.dot(p,p):base=q
        height=multiply_add(tangent[1],base[0],-tangent[0]*base[1]);c=wp.abs(height)
        value=real(0)
        if c>real(0) and c<real(1):
            cut=wp.sqrt((real(1)-c)*(real(1)+c))
            lo=wp.max(lower,-cut);hi=wp.min(upper,cut)
            if hi>lo:
                if lo>=real(0):value=tail(lo,c)-tail(hi,c)
                elif hi<=real(0):value=tail(-hi,c)-tail(-lo,c)
                else:value=real(2)*tail(real(0),c)-tail(-lo,c)-tail(hi,c)
                value=-height*value
        return value

    _,radial_mass=_coefficients()
    mass=float(radial_mass);normalizer=(7/pi)**5

    @wp.func
    def angle(height:real,lower:real,upper:real):
        return wp.atan2(height*(upper-lower),height*height+lower*upper)

    @wp.func
    def edge(p:vec,q:vec,tangent:vec):
        lower=multiply_add(tangent[0],p[0],tangent[1]*p[1]);upper=multiply_add(tangent[0],q[0],tangent[1]*q[1])
        base=p
        if wp.dot(q,q)<wp.dot(p,p):base=q
        height=multiply_add(tangent[1],base[0],-tangent[0]*base[1])
        c=wp.abs(height)
        value=real(0)
        if wp.static(differential):
            if c<real(1):
                cut=wp.sqrt((real(1)-c)*(real(1)+c))
                lo=wp.max(lower,-cut);hi=wp.min(upper,cut)
                if hi>lo:value=-tangent[1]*(primitive(hi,c)-primitive(lo,c))
        else:
            if c>real(0):
                if c<real(1):
                    cut=wp.sqrt((real(1)-c)*(real(1)+c))
                    lo=wp.max(lower,-cut);hi=wp.min(upper,cut)
                    if hi>lo:
                        value=height*(primitive(hi,c)-primitive(lo,c))
                        if lo>lower:value+=real(mass)*angle(height,lower,lo)
                        if hi<upper:value+=real(mass)*angle(height,hi,upper)
                    else:value=real(mass)*angle(height,lower,upper)
                else:value=real(mass)*angle(height,lower,upper)
        return value

    @wp.func
    def element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int):
        # Regular and tail Green fields differ by a zero-winding mass field
        # outside the triangle. Use the tail chart only when every point is
        # at least half a support away; the regular chart remains conditioned
        # around the profile's centre and for queries inside/on the triangle.
        outside=bool(False);minimum=real(1)
        if wp.static(not differential):
            for face in range(first,last):
                p=(facets[face,0]-query)/h;q=(facets[face,1]-query)/h
                tangent=wp.normalize(facets[face,1]-facets[face,0])
                lower=multiply_add(tangent[0],p[0],tangent[1]*p[1]);upper=multiply_add(tangent[0],q[0],tangent[1]*q[1])
                base=p
                if wp.dot(q,q)<wp.dot(p,p):base=q
                height=multiply_add(tangent[1],base[0],-tangent[0]*base[1])
                outside=outside or height<real(0)
                closest=wp.clamp(real(0),lower,upper)
                minimum=wp.min(minimum,multiply_add(height,height,closest*closest))
        use_tail=outside and minimum>=real(.25)
        total=real(0);residual=real(0)
        for face in range(first,last):
            p=(facets[face,0]-query)/h;q=(facets[face,1]-query)/h
            tangent=wp.normalize(facets[face,1]-facets[face,0])
            value=real(0)
            if wp.static(differential):value=edge(p,q,tangent)
            else:
                if use_tail:value=tail_edge(p,q,tangent)
                else:value=edge(p,q,tangent)
            term=value-residual;new=total+term
            residual=(new-total)-term;total=new
        return real(normalizer)*total

    return SimpleNamespace(real=real,vec=vec,primitive=primitive,edge=edge,element=element,tail=tail,tail_edge=tail_edge)
