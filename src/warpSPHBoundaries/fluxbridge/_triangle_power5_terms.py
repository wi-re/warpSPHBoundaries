"""Requested W^5 triangle terms, with local shared analytic line contractions.

The angular derivative removes nonradial volume moments. Only the requested
axisymmetric radial moments survive; no Cartesian moment/translation pack.
All polynomial preparation is exact compiler algebra. No runtime host numerics.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb,pi,sqrt
from types import SimpleNamespace
import warp as wp
from ..curvbound.kernels import KERNELS
from ._triangle_power5 import _seed_source

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


def product(a,b):
    n=len(a)-1;m=len(b)-1
    return tuple(sum((a[i]*b[k-i]*F(comb(n,i)*comb(m,k-i),comb(n+m,k))
        for i in range(max(0,k-m),min(n,k)+1)),F(0)) for k in range(n+m+1))


def elevate(values,degree):
    n=len(values)-1
    assert n<=degree
    return tuple(sum((values[i]*F(comb(n,i)*comb(degree-n,k-i),comb(degree,k))
        for i in range(max(0,k-degree+n),min(n,k)+1)),F(0)) for k in range(degree+1))


def multiply_radius(values,power):
    n=len(values)-1
    return tuple(F(0) if i<power else values[i-power]*F(comb(n,i-power),comb(n+power,i)) for i in range(n+power+1))


@lru_cache(None)
def profiles(kernel,power=5):
    shape=KERNELS[kernel]
    if kernel=='cubic':
        base=(F(1,2),F(1,2),F(1,4),F(1,8));outer=(F(1),F(0),F(0),F(0));knot=F(1,2);vanish=3*power
    else:
        degree=shape.n+max(p for p,c in shape.poly)
        # r^i(1-r)^n is not Bernstein at degree n+p unless elevated.
        base=tuple(sum((c*F(comb(max(p for p,c in shape.poly)-p,i-p),comb(degree,i))
            for p,c in shape.poly if p<=i<=max(q for q,c in shape.poly)),F(0)) for i in range(degree+1))
        outer=base;knot=F(1);vanish=power*shape.n
    inner=(F(1),);outside=(F(1),)
    for _ in range(power):inner=product(inner,base);outside=product(outside,outer)
    assert all(x>=0 for x in inner+outside)
    return inner,outside,knot,vanish,(float(shape.c2_pi)/pi)**power


@lru_cache(None)
def first_tail_profiles(kernel,power=5):
    return _tail_profiles(*profiles(kernel,power))


def _tail_profiles(inner,outer,knot,vanish,normalizer):
    """Exact remaining mass on each chart, including the cubic outer mass."""
    q_outer=tail_coefficients(outer,0)
    if knot==1:
        return q_outer,q_outer,knot,vanish+1,normalizer
    degree=len(q_outer)-1
    outer_mass=sum(value*comb(degree,i)*knot**i*(1-knot)**(degree-i)
                   for i,value in enumerate(q_outer))
    q_inner=tuple(knot**2*value+outer_mass for value in tail_coefficients(inner,0))
    return q_inner,q_outer,knot,vanish+1,normalizer


def green(values,degree):
    f=multiply_radius(values,degree);previous=F(0);out=[F(0)];n=len(f)-1
    for i,x in enumerate(f):
        previous=(x+i*previous)/(i+2);out.append(previous*F(i+1,n+1))
    return tuple(out)


def tail_coefficients(values,degree):
    rf=multiply_radius(values,degree+1);n=len(rf)
    return tuple(sum(rf[i:],F(0))/n for i in range(n+1))


@lru_cache(None)
def angular(alpha):
    """D_theta A = y^alpha - mean(y^alpha on unit circle)*r^degree."""
    a,b=alpha;d=a+b
    def df(n):
        v=1
        while n>1:v*=n;n-=2
        return v
    mean=F(df(a-1)*df(b-1),df(d)) if a%2==b%2==0 else F(0)
    if not d:return mean,()
    matrix=[[F(0) for j in range(d+2)] for i in range(d+1)]
    for i in range(d+1):
        if i:matrix[i-1][i]=F(i)
        if i<d:matrix[i+1][i]=-F(d-i)
    matrix[b][-1]=F(1)
    if mean:
        for i in range(d//2+1):matrix[2*i][-1]-=mean*comb(d//2,i)
    pivots=[];row=0
    for column in range(d+1):
        pivot=next((i for i in range(row,d+1) if matrix[i][column]),None)
        if pivot is None:continue
        matrix[row],matrix[pivot]=matrix[pivot],matrix[row];scale=matrix[row][column]
        matrix[row]=[x/scale for x in matrix[row]]
        for i in range(d+1):
            if i!=row and matrix[i][column]:
                scale=matrix[i][column];matrix[i]=[x-scale*y for x,y in zip(matrix[i],matrix[row])]
        pivots.append(column);row+=1
    assert all(any(r[:-1]) or not r[-1] for r in matrix)
    coefficients=[F(0)]*(d+1)
    for i,p in enumerate(pivots):coefficients[p]=matrix[i][-1]
    return mean,tuple((d-i,i,c) for i,c in enumerate(coefficients) if c)


def inventory(requests,part="all"):
    moments=set();fdegree=-1;sdegree=-1
    for r in requests:
        a=r.alpha;ds=tuple(sorted(r.derivative))
        if not ds:moments.add(a)
        elif len(ds)==1:
            fdegree=max(fdegree,sum(a))
            if a[ds[0]]:
                b=list(a);b[ds[0]]-=1;moments.add(tuple(b))
        else:
            i,j=ds
            if part!="field":sdegree=max(sdegree,sum(a)+1)
            if part!="slope" and a[i]:fdegree=max(fdegree,sum(a)-1)
            if part!="slope" and a[i] and a[j]-(i==j)>0:
                b=list(a);b[i]-=1;b[j]-=1;moments.add(tuple(b))
    radial=set()
    for a in moments:
        mean,poly=angular(a)
        if mean:radial.add(sum(a))
        if poly:fdegree=max(fdegree,sum(a)+1)
    return tuple(sorted(moments)),tuple(sorted(radial)),max(fdegree,sdegree,0),fdegree>=0,sdegree>=0


def literal(value):return f'T({float(value)!r})'


def initializer(profiles,index):
    items=list(profiles.items());out=literal(items[-1][1][index])
    for key,values in reversed(items[:-1]):out=f'(kind=={key}?{literal(values[index])}:{out})'
    return out


def restrict_source(n):
    s=''
    for level in range(1,n+1):
        for j in range(n+1-level):s+=f'v{j}=LERP(v{j},v{j+1},c);\n'
    s+='T t=span/(T(1)-c);\n'
    for level in range(1,n+1):
        for j in range(n,level-1,-1):s+=f'v{j}=LERP(v{j-1},v{j},t);\n'
    return s


def nu_sweep(n,consume):
    s='T low=left,high=right;\n'
    for i in range(n):s+=f'if(center=={i}){{'+consume(i,'left')+consume(i+1,'right')+'}\n'
    for i in range(n-2,-1,-1):
        s+=f'''if({i}<center){{T A=kappa*T({(n-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-n!r}));
T value=FMA(-B,low,T({(i+1)*(i+2)})*high)/A;
'''+consume(i,'value')+'high=low;low=value;}\n'
    s+='low=left;high=right;\n'
    for i in range(n-1):
        s+=f'''if({i}>=center){{T A=kappa*T({(n-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-n!r}));
T value=FMA(A,low,B*high)/T({(i+1)*(i+2)});
'''+consume(i+2,'value')+'low=high;high=value;}\n'
    return s


def specialize(source,precision):
    source=source.replace('using T=SCALAR;','using T=SCALAR;auto LERP=[](T a,T b,T t){return t<=T(.5)?FMA(t,b-a,a):FMA(T(1)-t,a-b,b);};')
    return source.replace('SCALAR','float' if precision=='float32' else 'double').replace('FMA','fmaf' if precision=='float32' else 'fma').replace('SQRT','sqrtf' if precision=='float32' else 'sqrt').replace('LOG1P','log1pf' if precision=='float32' else 'log1p').replace('EXP','expf' if precision=='float32' else 'exp').replace('LOG','logf' if precision=='float32' else 'log')


def line_source(precision,coefficients,n,jmax,nu_degree,*,complete=False,physical_deficit=False,scaled_output=False):
    assert not scaled_output or physical_deficit
    K=nu_degree;outsize=jmax+1
    source=f'''using T=SCALAR;wp::vec_t<{outsize},T> out(T(0));
T a=wp::abs(s);if(a==T(0))return out;
T R=SQRT(FMA(c,c,a*a)),span=a*a/(R+c),kappa=T(2)*c/(R+c),z=T(1)-kappa;
'''
    if physical_deficit:
        assert complete and jmax==0 and len(coefficients)==1
        source=source.replace('T R=SQRT(FMA(c,c,a*a))','T R=T(1)')
    if complete:
        # At the exact support endpoint the vanishing factor is algebraic:
        # g(c+(1-c)u)=(1-c)^B (1-u)^B P(c+(1-c)u).
        # Restrict only P, whose degree is at most 16 for W^5 traces. In
        # particular, do not accumulate 40 rounded lerps for a C6 endpoint.
        for i in range(n+1):source+=f'T v{i}=T(0);\n'
        for kind,g in coefficients.items():
            B=0
            for value in reversed(g):
                if value:break
                B+=1
            L=n-B
            p=tuple(g[i]*F(comb(n,i),comb(L,i)) for i in range(L+1))
            source+=f'if(kind=={kind}){{\n'
            for i in range(L+1):source+=f'T p{i}={literal(p[i])};\n'
            for level in range(1,L+1):
                for i in range(L+1-level):source+=f'p{i}=LERP(p{i},p{i+1},c);\n'
            if not physical_deficit:
                source+='T u=T(1)-c,logu=(u==T(1)?-c:LOG(u)*(-c)/(u-T(1)));\n' if B else ''
            source+=f'T factor=EXP(T({B})*logu);\n' if B and not physical_deficit else 'T factor=T(1);\n'
            for i in range(L+1):source+=f'v{i}=factor*p{i}*{literal(F(comb(L,i),comb(n,i)))};\n'
            source+='}\n'
    else:
        for i in range(n+1):source+=f'T v{i}={initializer(coefficients,i)};\n'
        source+=restrict_source(n)
    # The c=0 finite part also covers the cubic outer slope on intervals
    # excluding the origin. Its logarithmic constants cancel between endpoints.
    source+='if(c==T(0)){\n'
    source+='out[0]=v0*LOG(a)'+''.join(f'+(v{i}-v0)/T({i})' for i in range(1,n+1))+';\n'
    for j in range(1,jmax+1):
        weights=[F(comb(n,i),(n+j)*comb(n+j-1,i+j-1)) for i in range(n+1)]
        source+=f'out[{j}]=power(a,{j})*('+ '+'.join(literal(w)+f'*v{i}' for i,w in enumerate(weights))+');\n'
    for j in range(0,jmax+1,2):source+=f'if(s<T(0))out[{j}]=-out[{j}];\n'
    if scaled_output:
        source+='out[0]*=physical_scale;'
    source+='return out;}\n'
    for j in range(1,jmax+1,2):
        k=j//2;terms=[]
        for i in range(n+1):
            w=[]
            for p in range(k+1):
                beta=F(comb(n,i)*comb(k,p),(n+k+p+1)*comb(n+k+p,i+k+p))
                w.append(literal(beta)+f'*power(kappa,{k-p})*power(z,{p})')
            terms.append(f'v{i}*('+ '+'.join(w)+')')
        source+='{T sum=T(0),residual=T(0);\n'
        for term in terms:source+=f'{{T v=({term})-residual,next=sum+v;residual=(next-sum)-v;sum=next;}}\n'
        source+=f'out[{j}]=span*power(a,{2*k})*sum;}}\n'
    source+=f'int center=0;for(int i=0;i<{K};++i)if(T(i+1)+kappa*(T(i-{K})+T(.5))<T(0))center=i+1;\n'
    for j in range(0,jmax+1,2):source+=f'T residual{j}=T(0);\n'
    def consume(m,value):
        result=''
        for j in range(0,jmax+1,2):
            k=j//2;terms=[]
            for i in range(max(0,m-K+n),min(n,m-k)+1):
                pol=[]
                for p in range(k+1):
                    shift=m-i-k-p;rem=K-n-k-p
                    if 0<=shift<=rem:
                        coefficient=F(comb(n,i)*comb(k,p)*comb(rem,shift),comb(K,m))
                        pol.append(literal(coefficient)+f'*power(kappa,{k-p})*power(z,{p})')
                if pol:terms.append(f'v{i}*('+ '+'.join(pol)+')')
            if terms:result+=f'{{T v=('+ '+'.join(terms)+f')*{value}-residual{j},next=out[{j}]+v;residual{j}=(next-out[{j}])-v;out[{j}]=next;}}\n'
        return result
    source+=nu_sweep(K,consume)
    for j in range(0,jmax+1,2):source+=f'out[{j}]*=(s<T(0)?T(-1):T(1))*a/(R+c)*power(a,{j});\n'
    if physical_deficit:
        # Scale after the positive contraction to preserve small normal depths.
        if scaled_output:
            source+='out[0]=[&](){'+physical_power_source('out[0]','normal_deficit',B)+'}();'
        else:
            source+=f'for(int i=0;i<{B};++i)out[0]*=normal_deficit;\n'
    source+='return out;'
    source=source.replace(f'using T=SCALAR;', 'using T=SCALAR;auto power=[](T x,int n){T r=T(1);for(int i=0;i<n;++i)r*=x;return r;};')
    return specialize(source,precision)


def rational_source(precision,n):
    eps=2.**(-28 if precision=='float32' else -58);cap=96 if precision=='float32' else 192
    return f'''
T pref=T(1)/(T(center)+T(.5));for(int j=center+1;j<={n+1};++j)pref*=T(j)/(T(j)+T(.5));
T z=span/(R+c),t=span/R,coefficient=T(1),binomial=T(1),beta=T(1),sum=T(1),residual=T(0);
bool bounded=false;
for(int k=0;k<{cap};++k){{
binomial*=z*(T(k)+T(.5))/T(k+1);coefficient=FMA(t,coefficient,binomial);
beta*=T({n+2}-center+k)/(T({n+2}+k)+T(.5));
T term=coefficient*beta,value=term-residual,next=sum+value;residual=(next-sum)-value;sum=next;
T ratio=t*(T(k)+T(2.5))/T(k+2);
if(ratio<T(1)&&term*ratio<=T({eps!r})*(T(1)-ratio)*sum){{bounded=true;break;}}
}}
out[2]=bounded?pref*sum/R:T(NAN);
'''


def prepare_source(precision,n,*,positive_kappa=.08,positive_tolerance=None):
    source='''using T=SCALAR;wp::vec_t<3,T> out(T(0));T a=wp::abs(s);
if(a==T(0)||c==T(0))return out;
T R=SQRT(FMA(c,c,a*a)),span=a*a/(R+c),kappa=T(2)*c/(R+c);
'''+_seed_source(precision,n,positive_kappa=positive_kappa,positive_tolerance=positive_tolerance)
    source+=f'int center=0;for(int i=0;i<{n};++i)if(T(i+1)+kappa*(T(i-{n})+T(.5))<T(0))center=i+1;\n'
    source+='out[0]=seed(center,kappa);out[1]=seed(center+1,kappa);\nif(rational){'+rational_source(precision,n)+'}\nreturn out;'
    return specialize(source,precision)


def physical_power_source(coefficient,deficit,exponent):
    # Scale before the vanishing power to preserve representable tails.
    # If that product would overflow, consume just enough powers first.
    return f"""
T scalar={coefficient},out=scalar*physical_scale;
int i=0;
while(!wp::isfinite(out)&&i<{exponent}){{
    scalar*={deficit};out=scalar*physical_scale;++i;
}}
for(;i<{exponent};++i)out*={deficit};
return out;
"""


def prefix_source(precision,coefficients,n,*,physical_deficit=False):
    source='''using T=SCALAR;T a=wp::abs(s);if(a==T(0))return T(0);
T R=SQRT(FMA(c,c,a*a)),span=a*a/(R+c),kappa=T(2)*c/(R+c);
'''
    if physical_deficit:
        assert len(coefficients)==1
        g=next(iter(coefficients.values()))
        vanish=next(i for i,value in enumerate(reversed(g)) if value)
        degree=n+1-vanish
        source+='if(clipped) {R=T(1);span=normal_deficit;kappa=T(2)*c/(R+c);}'
        for i in range(degree+1):
            source+=f'T p{i}={literal(g[i]*F(comb(n+1,i),comb(degree,i)))};\n'
        for level in range(1,degree+1):
            for i in range(degree+1-level):
                source+=f'p{i}=LERP(p{i},p{i+1},c);\n'
        for i in range(n+2):
            term=f'p{i}*{literal(F(comb(degree,i),comb(n+1,i)))}' if i<=degree else 'T(0)'
            source+=f'T v{i}={term};\n'
        source+='if(!clipped){T fraction=wp::min(T(1),span/normal_deficit);\n'
        for level in range(1,n+2):
            for i in range(n+1,level-1,-1):
                source+=f'v{i}=LERP(v{i-1},v{i},fraction);\n'
        source+='}\n'
    else:
        for i in range(n+2):source+=f'T v{i}={initializer(coefficients,i)};\n'
        source+=restrict_source(n+1)
    source+=f'''int center=0;for(int i=0;i<{n};++i)if(T(i+1)+kappa*(T(i-{n})+T(.5))<T(0))center=i+1;
T total=T(0),low=left,high=right,lam=rational;
'''
    for i in range(n):source+=f'if(center=={i})total=v{i}*lam;\n'
    for i in range(n-2,-1,-1):
        source+=f'''if({i}<center){{T A=kappa*T({(n-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-n!r}));
T nu=FMA(-B,low,T({(i+1)*(i+2)})*high)/A;
lam=FMA(T({n+1}),nu,-R*T({i+1})*lam)/(c*T({n+1-i}));
total=FMA(v{i},lam,total);high=low;low=nu;}}\n'''
    source+='low=left;high=right;lam=rational;\n'
    for i in range(n+1):
        source+=f'''if({i}>=center){{lam=FMA(T({n+1}),low,-c*T({n+1-i})*lam)/(R*T({i+1}));total=FMA(v{i+1},lam,total);
'''
        if i<n:source+=f'''T A=kappa*T({(n-i)*(i+.5)!r}),B=T({i+1})*(T({i+1})+kappa*T({i+.5-n!r}));
T nu=FMA(A,low,B*high)/T({(i+1)*(i+2)});low=high;high=nu;\n'''
        source+='}\n'
    if physical_deficit:
        source+=physical_power_source('(total*a/(R+c))*amplitude','normal_deficit',vanish)
    else:
        source+='return total*a/(R+c);'
    return specialize(source,precision)


def support_source(precision,coefficients,vanish,*,physical_deficit=False,late_scale=False,reciprocal_orders=(1,)):
    """Generate support-anchored moments, optionally sharing both reciprocal orders."""
    assert len(reciprocal_orders) in (1,2) and (len(reciprocal_orders)==1 or physical_deficit)
    assert all(1<=order<=4 for order in reciprocal_orders)
    paired = len(reciprocal_orders)==2
    names = ('binomial','coefficient','coefficient2','coefficient3','coefficient4')
    highest = max(reciprocal_orders)
    primary = names[reciprocal_orders[0]]
    secondary = names[reciprocal_orders[-1]]
    N=len(next(iter(coefficients.values())))-1;L=N-vanish
    poly={k:tuple(q[i]*F(comb(N,i),comb(L,i)) for i in range(L+1)) for k,q in coefficients.items()}
    source='using T=SCALAR;T R=T(1)-deficit;\n'
    for i in range(L+1):source+=f'T v{i}={initializer(poly,i)};\n'
    for level in range(1,L+1):
        for j in range(L+1-level):source+=f'v{j}=LERP(v{j},v{j+1},R);\n'
    for i in range(L+1):
        beta=F(comb(L,i),(N+1)*comb(N,vanish+i))
        source+=f'T m{i}=v{L-i}*{literal(beta)};\n'
    eps=2.**(-28 if precision=='float32' else -58);cap=256 if precision=='float32' else 576
    extra_state = ''.join(f'T {names[i]}=T(1);\n' for i in range(2,highest+1))
    if paired:
        extra_state += 'T total_extra=T(0),residual_extra=T(0);\n'
    extra_sum = (f'T term_extra={secondary}*moment,value_extra=term_extra-residual_extra,next_extra=total_extra+value_extra;\n'
                 'residual_extra=(next_extra-total_extra)-value_extra;total_extra=next_extra;\n'
                 if paired else '')
    extra_bound = f'&&term_extra*ratio<=T({eps!r})*(T(1)-ratio)*total_extra' if paired else ''
    extra_step = ''.join(f'{names[i]}=FMA(deficit,{names[i]},{names[i-1]});\n'
                         for i in range(2,highest+1))
    order_bound = highest+1
    source+=f'''
T den=(T(1)-c)*(T(1)+c),A=deficit/den,gap=(A*c)*(A*c),alpha=deficit/(T(1)-c);
T binomial=T(1),previous=T(0),increment=T(0),coefficient=T(1),total=T(0),residual=T(0);
{extra_state}bool bounded=false;
for(int k=0;k<{cap};++k){{
T moment='''+'+'.join(f'm{i}' for i in range(L+1))+f''',term={primary}*moment;
T value=term-residual,next=total+value;residual=(next-total)-value;total=next;
{extra_sum}T ratio=alpha*T(k+{order_bound})/T(k+1);
if(ratio<T(1)&&term*ratio<=T({eps!r})*(T(1)-ratio)*total{extra_bound}){{bounded=true;break;}}
increment=(T(k)/T(k+1))*FMA(A,increment,gap*previous);
T next_binomial=FMA(A,binomial,increment);previous=binomial;binomial=next_binomial;
coefficient=FMA(deficit,coefficient,binomial);
{extra_step}'''
    for i in range(L+1):source+=f'm{i}*=T(k+{vanish+1+i})/T(k+{N+2});\n'
    if physical_deficit:
        source=source.replace('(T(1)-c)*(T(1)+c)','normal_deficit*(T(1)+c)')
        source=source.replace('alpha=deficit/(T(1)-c)','alpha=deficit/normal_deficit')
        if paired:
            source += '''}
if(!bounded)return wp::vec_t<2,T>(T(NAN));
auto scaled=[&](T sum){'''+physical_power_source('(sum/SQRT(den))*amplitude','deficit',vanish+1)
            source += '}; return wp::vec_t<2,T>(scaled(total),scaled(total_extra));'
        else:
            source+='}\nif(!bounded)return T(NAN);'
            source+=physical_power_source('(total/SQRT(den))*amplitude','deficit',vanish+1)
    elif late_scale:
        source+=f'''}}\nif(!bounded)return T(NAN);
T scale=total/SQRT(den);
for(int i=0;i<{vanish+1};++i)scale*=deficit;
return scale;'''
    else:
        source+=f'''}}
if(!bounded)return T(NAN);T power=deficit;for(int i=1;i<{vanish+1};++i)power*=deficit;
return power*total/SQRT(den);'''
    return specialize(source,precision)


def line_support_source(precision,coefficients,n,jmax,*,physical_deficit=False,late_scale=False,scaled_output=False):
    # A support-anchored line primitive. Each even tangential order consumes
    # one positive analytic seed; odd orders are finite beta contractions.
    # The temporary polynomial is reused between orders, never retained.
    assert not scaled_output or (physical_deficit and jmax==0)
    blocks=[];eps=2.**(-28 if precision=='float32' else -58);cap=256 if precision=='float32' else 576
    for kind,g in coefficients.items():
        B=0
        for v in reversed(g):
            if v:break
            B+=1
        L=n-B;p=tuple(g[i]*F(comb(n,i),comb(L,i)) for i in range(L+1))
        code=f'if(kind=={kind}){{\n'
        for j in range(jmax+1):
            k=j//2;D=L+2*k;code+=(' if(even){\n' if j%2==0 else ' {\n')
            for i in range(D+1):code+=f'T v{i}={literal(p[i]) if i<=L else "T(0)"};\n'
            for level in range(1,L+1):
                for i in range(L+1-level):code+=f'v{i}=LERP(v{i},v{i+1},R);\n'
            degree=L
            for step in range(2*k):
                lo='R-c' if step%2==0 else 'R+c';hi='T(1)-c' if step%2==0 else 'T(1)+c'
                for i in range(degree+1,-1,-1):
                    terms=[]
                    if i<=degree:terms.append(literal(F(degree+1-i,degree+1))+f'*({lo})*v{i}')
                    if i:terms.append(literal(F(i,degree+1))+f'*({hi})*v{i-1}')
                    code+=f'v{i}='+ '+'.join(terms)+';\n'
                degree+=1
            for i in range(D+1):code+=f'T m{i}=v{D-i}*'+literal(F(comb(D,i),(B+D+1)*comb(B+D,B+i)))+';\n'
            total='+'.join(f'm{i}' for i in range(D+1))
            if j%2:
                code+=(f'T scaled=({total});for(int i=0;i<{B+1};++i)scaled*=deficit;out[{j}]=scaled;\n'
                       if late_scale else f'out[{j}]=power(deficit,{B+1})*({total});\n')
            else:
                code+=f'''T A=deficit/den,gap=(A*c)*(A*c),binomial=T(1),previous=T(0),increment=T(0),sum=T(0),residual=T(0);bool bounded=false;
for(int k=0;k<{cap};++k){{T term=binomial*('''+total+f'''),value=term-residual,next=sum+value;residual=(next-sum)-value;sum=next;
if(term*alpha<=T({eps!r})*(T(1)-alpha)*sum){{bounded=true;break;}}
increment=(T(k)/T(k+1))*FMA(A,increment,gap*previous);T nb=FMA(A,binomial,increment);previous=binomial;binomial=nb;
'''
                for i in range(D+1):code+=f'm{i}*=T(k+{B+1+i})/T(k+{B+D+2});\n'
                if scaled_output:
                    scaled=physical_power_source('sum/SQRT(den)','deficit',B+1)
                    code+=f'}}out[{j}]=bounded?[&](){{{scaled}}}():T(NAN);\n'
                elif physical_deficit or late_scale:
                    code+=f'}}T scaled=sum/SQRT(den);for(int i=0;i<{B+1};++i)scaled*=deficit;out[{j}]=bounded?scaled:T(NAN);\n'
                else:
                    code+=f'}}out[{j}]=bounded?power(deficit,{B+1})*sum/SQRT(den):T(NAN);\n'
            code+='}\n'
        code+='return out;}\n';blocks.append(code)
    source=f'''using T=SCALAR;auto power=[](T x,int n){{T r=T(1);for(int i=0;i<n;++i)r*=x;return r;}};
wp::vec_t<{jmax+1},T> out(T(0));if(deficit<=T(0))return out;
T R=T(1)-deficit,den=(T(1)-c)*(T(1)+c),alpha=deficit/(T(1)-c);
'''+''.join(blocks)+'return out;'
    if physical_deficit:
        source=source.replace('(T(1)-c)*(T(1)+c)','normal_deficit*(T(1)+c)')
        source=source.replace('alpha=deficit/(T(1)-c)','alpha=deficit/normal_deficit')
    return specialize(source,precision)


def ratio_tail_source(precision,g,n,jmax):
    """Positive line tails with v=(r-c)/(r+c) scaled to its support value."""
    vanish=0
    for value in reversed(g):
        if value:break
        vanish+=1
    degree=n-vanish
    bernstein=tuple(g[i]*F(comb(n,i),comb(degree,i)) for i in range(degree+1))
    poly=tuple(F(comb(degree,i))*sum((-1)**(i-k)*comb(i,k)*bernstein[k] for k in range(i+1))
               for i in range(degree+1))
    assert all(x>=0 for x in poly)
    # c>=1/2 bounds tau by 1/3. Together with this degree constraint,
    # the remainder test has headroom within the fixed 160-term cap.
    assert vanish+1+jmax+2*degree<=90
    source=f'''using T=SCALAR;
auto power=[](T x,int n){{T r=T(1);for(int i=0;i<n;++i)r*=x;return r;}};
wp::vec_t<{jmax+1},T> out(T(0));
if(deficit<=T(0))return out;
T normal_deficit=T(1)-c,tau=normal_deficit/(T(1)+c),R=T(1)-deficit;
T v=(normal_deficit-deficit)*(T(1)+c)/(normal_deficit*(R+c));
v=wp::max(T(0),wp::min(T(1),v));
T slope=SQRT(tau),root=SQRT(v),base=T(2)*c*slope;
T v_deficit=deficit*T(2)*c/(normal_deficit*(R+c)),scaled_gap=normal_deficit*v_deficit;
T even_seed=T(1)/T({2*vanish+1}),even_term=even_seed,even_base=T(2)/(T(1)+root);
for(int j=0;j<{vanish};++j){{
    even_term*=even_base*T({vanish}-j)/T({2*vanish}-j);
    even_seed+=even_term;
}}
even_seed*=even_base;
T odd_seed=T(1)/T({vanish+1});
'''
    indices=tuple(i for i,x in enumerate(poly) if x)
    for j in range(jmax+1):
        base=1. if j%2 else .5
        boundary='v' if j%2 else 'root'
        seed='odd_seed' if j%2 else 'even_seed'
        source+=f'{{T a=T({(j+1)/2!r}),boundary={boundary},moment={seed};\n'
        for step in range(j//2):
            a=step+base
            source+=f'moment=(T({a!r})*moment+boundary)/T({a+vanish+1!r});boundary*=v;\n'
        N=vanish+1+j
        for i in indices:
            source+=f'T b{i}={literal(poly[i])}*power(c,{i}),previous{i}=T(0);\n'
        terms='+'.join(f'b{i}' for i in indices)
        source+=f'''T sum=T(0),error=T(0);bool bounded=false;
for(int k=0;k<160;++k){{
    T value=moment*({terms});
    T term=value-error,next=sum+term;error=(next-sum)-term;sum=next;
    T ratio=tau*T({N+2*degree}+k)/T(k+1);
    if(ratio<T(1)&&value*ratio<=T({2.**-28!r})*(T(1)-ratio)*sum){{bounded=true;break;}}
    moment=FMA(a,moment,boundary)/(a+T({vanish+1}));
    boundary*=v;a+=T(1);
'''
        for i in indices:
            source+=f'T next{i}=tau*FMA(T({N+2*i}),b{i},tau*T({N}+k-1)*previous{i})/T(k+1);previous{i}=b{i};b{i}=next{i};\n'
        source+=f'''}}T value=sum*slope*power(base,{j})*v_deficit;
for(int k=0;k<{vanish};++k)value*=scaled_gap;
out[{j}]=bounded?value:T(NAN);}}
'''
    return specialize(source+'return out;',precision)


def conditioned_scalar_interval(precision,primitive,support,size,ratio=None):
    """Split a weighted exterior edge where the two analytic charts meet."""
    real=getattr(wp,precision)
    seedvec=wp.types.vector(length=3,dtype=real)
    tracevec=wp.types.vector(length=size,dtype=real)

    @wp.func
    def interval(lo:real,hi:real,c:real,ls:seedvec,hs:seedvec,dl:real,dh:real,
                 middle:real,ms:seedvec,kind:int):
        if wp.static(ratio is not None):
            if lo*hi>real(0) and c>=real(.5):
                a=ratio(dl,c)
                b=ratio(dh,c)
                if lo>real(0):
                    return a-b
                result=tracevec()
                for j in range(wp.static(size)):
                    if wp.static(j%2==0):
                        result[j]=b[j]-a[j]
                    else:
                        result[j]=a[j]-b[j]
                return result
        chart=real(.9)*(real(1)-c)
        tail_only=lo*hi>real(0) and wp.max(dl,dh)<=chart
        if middle>real(0):
            hi=middle
            hs=ms
            dl=chart
        elif middle<real(0):
            lo=middle
            ls=ms
            dh=chart

        result=tracevec()
        if not tail_only:
            result=primitive(hi,c,hs[0],hs[1],kind)-primitive(lo,c,ls[0],ls[1],kind)
        if tail_only or middle!=real(0):
            a=support(dl,c,kind,True)
            b=support(dh,c,kind,True)
            if lo>real(0):
                result+=a-b
            else:
                for j in range(wp.static(size)):
                    if wp.static(j%2==0):
                        result[j]+=b[j]-a[j]
                    else:
                        result[j]+=a[j]-b[j]
        return result
    return interval


def polynomial(alpha,integral,shift=0):
    a,b=alpha;terms=[]
    for i in range(a+1):
        for j in range(b+1):
            factors=[literal(comb(a,i)*comb(b,j))]
            for x,n in (('ox',a-i),('oy',b-j),('tx',i),('ty',j)):
                if n:factors.append(f'power({x},{n})')
            factors.append(f'{integral}[{i+j+shift}]');terms.append('*'.join(factors))
    return '('+'+'.join(terms)+')'


def pure_polynomial(weight,integral,shift):
    axis=0 if weight[0] else 1
    n=weight[axis]
    if n==0:
        return f'{integral}[{shift}]'
    offset,tangent=('ox','tx') if axis==0 else ('oy','ty')
    return f'pure_trace({n},{offset},{tangent},{integral},{shift})'


def conditioned_cross_scalar(precision,kernel,request):
    if (precision!='float32' or request.profile!='kernel_power5' or request.derivative
            or min(request.alpha)!=1):
        return False
    degree=sum(request.alpha)
    return (degree==8 and kernel in ('w2','cubic')) or (degree==9 and kernel in ('w2','w6'))


def conditioned_ninth_min_two(precision,kernel,request):
    return (precision=='float32' and kernel=='w2' and request.profile=='kernel_power5'
            and not request.derivative and sum(request.alpha)==9 and min(request.alpha)==2)


def local_kind(request,kernel,precision):
    if request.profile!='kernel_power5':
        return None
    if kernel=='w6' and not any(request.alpha) and len(request.derivative)==1:
        return 'power5_gradient'
    if kernel in ('w2','w4','w6','cubic') and sum(request.alpha)==1 and not request.derivative:
        return 'power5_first'
    return None


@lru_cache(None)
def local_weight(precision,kernel,kind):
    """Vector of unit-support components; callers apply the request's length scale."""
    if kind=='power5_first':
        from ._triangle_power5_first import first_moment_function
        return first_moment_function(precision,kernel)
    from ._triangle_tensile import functions as tensile_functions
    tensile=tensile_functions(precision,8)
    real,vec=tensile.real,tensile.vec
    normalizer=(float(KERNELS[kernel].c2_pi)/pi)**5

    @wp.func
    def unit_gradient(a:vec,b:vec,c:vec,query:vec,h:real):
        return tensile.boundary_gradient(a,b,c,query,h,tensile.polynomial(1.,8.,25.,32.),real(normalizer))
    return unit_gradient


@lru_cache(None)
def functions(precision,requests,kernel,columns=(),part="all",initialize=True,finalize=True,compact_edge=False,local_output=False):
    """Internal specialization of canonical requests; no separate frontend."""
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    active=tuple((col,r) for col,r in enumerate(requests) if r.profile=='kernel_power5' and (not columns or col in columns))
    active_columns=tuple(col for col,r in active)
    kind=local_kind(active[0][1],kernel,precision) if active and not compact_edge else None
    if kind and all(local_kind(r,kernel,precision)==kind for _,r in active):
        weight=local_weight(precision,kernel,kind)
        axes=tuple(r.derivative[0] if r.derivative else (0 if r.alpha[0] else 1) for _,r in active)
        planar=wp.vec2 if precision=='float32' else wp.vec2d
        packed=wp.types.vector(length=len(active_columns),dtype=real)

        @wp.func
        def local_element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,out:wp.array2d(dtype=real),target:int):
            a=facets[first,0];b=facets[first,1];c=facets[first+1,1]
            result=weight(planar(a[0],a[1]),planar(b[0],b[1]),planar(c[0],c[1]),planar(query[0],query[1]),h)
            if wp.static(local_output):
                values=packed()
                for index in range(wp.static(len(active_columns))):
                    values[index]=result[wp.static(axes[index])]
                return values
            else:
                for index in range(wp.static(len(active_columns))):
                    out[target,wp.static(active_columns[index])]=result[wp.static(axes[index])]
        return SimpleNamespace(element=local_element,nu_degree=0,line_degree=0,radial_degrees=())
    quadratic=not compact_edge and bool(active) and all(sum(r.alpha)==2 and not r.derivative for _,r in active)
    cubic_weight=not compact_edge and bool(active) and all(sum(r.alpha)==3 and not r.derivative for _,r in active)
    quartic=not compact_edge and bool(active) and all(sum(r.alpha)==4 and not r.derivative for _,r in active)
    quintic=not compact_edge and bool(active) and all(sum(r.alpha)==5 and not r.derivative for _,r in active)
    sextic=not compact_edge and bool(active) and all(sum(r.alpha)==6 and not r.derivative for _,r in active)
    septic=not compact_edge and bool(active) and all(sum(r.alpha)==7 and not r.derivative for _,r in active)
    octic=not compact_edge and bool(active) and all(sum(r.alpha)==8 and not r.derivative for _,r in active)
    ninth=not compact_edge and bool(active) and all(sum(r.alpha)==9 and not r.derivative for _,r in active)
    octic_radial=octic and any(r.alpha[0]%2==0 for _,r in active)
    sextic_radial=sextic and any(r.alpha[0]%2==0 for _,r in active)
    further_tail=((sextic or septic or octic or ninth) and any(1 not in r.alpha for _,r in active)
                  or cubic_weight and any(max(r.alpha)==3 for _,r in active)
                  or (quartic or quintic) and any(1 not in r.alpha for _,r in active))
    third_tail=(ninth and any(any(k in (5,7,9) for k in r.alpha) for _,r in active)
                or octic and any(1 not in r.alpha and 3 not in r.alpha for _,r in active)
                or sextic_radial or quintic and any(max(r.alpha)==5 for _,r in active)
                or septic and any(5 in r.alpha or 7 in r.alpha for _,r in active))
    fourth_tail=(octic_radial or septic and any(7 in r.alpha for _,r in active)
                 or ninth and any(7 in r.alpha or 9 in r.alpha for _,r in active))
    cubic_even_gauge=(precision=='float32' and kernel=='cubic' and ninth
                      and all(min(r.alpha)==2 for _,r in active))
    fifth_tail=ninth and (cubic_even_gauge or any(9 in r.alpha for _,r in active))
    physical_trace=quadratic or cubic_weight or quartic or quintic or sextic or septic or octic or ninth
    inner,outer,knot,vanish,normalizer=first_tail_profiles(kernel) if physical_trace else profiles(kernel)
    N=len(inner)-1
    orders=(1,2) if precision=='float32' else (2,)
    c6_fp32=precision=='float32' and kernel=='w6'
    conditioned_sextic=c6_fp32 and sextic
    c2_septic=precision=='float32' and kernel=='w2' and septic and all(0 in r.alpha for _,r in active)
    conditioned_septic=(c6_fp32 or c2_septic) and septic and any(0 in r.alpha for _,r in active)
    c4_pure_columns=tuple(min(r.alpha)==0 for _,r in active)
    c4_octic=precision=='float32' and kernel=='w4' and octic and any(c4_pure_columns)
    c4_octic_mask=c4_octic and part=='octic_pure_regular' and not all(c4_pure_columns)
    local_octic=precision=='float32' and kernel in ('w2','cubic') and octic and all(c4_pure_columns)
    local_ninth=precision=='float32' and kernel in ('w2','cubic') and ninth and all(c4_pure_columns)
    split_ninth=(precision=='float32' and kernel in ('w4','w6') and ninth and all(c4_pure_columns)
                 and part in ('ninth_pure_regular','ninth_pure_lower','ninth_pure_upper'))
    cubic_septic=precision=='float32' and kernel=='cubic' and septic and all(c4_pure_columns)
    split_octic=c4_octic and part in ('octic_pure_lower','octic_pure_upper')
    radial_part=(split_ninth or split_octic or cubic_septic and part in ('septic_regular','septic_radial')
                 or local_ninth and part in ('ninth_pure_regular','ninth_pure_radial')
                 or (c4_octic or local_octic) and part in ('octic_pure_regular','octic_pure_radial')
                 or c2_septic and part in ('septic_regular','septic_radial')
                 or cubic_even_gauge and part in ('ninth_min_two_regular','ninth_min_two_radial'))
    if radial_part:
        from ._triangle_power5_radial_positive import functions as radial_functions
        axes=tuple(0 if request.alpha[0]>request.alpha[1] else 1 for _,request in active)
        selected_axis=axes[0] if min(axes)==max(axes) else None
        alphas=((7,0),(0,7)) if c2_septic or cubic_septic else ((7,2),(2,7))
        if c4_octic or local_octic:
            alphas=((8,0),(0,8))
        if c4_octic or (local_octic and kernel=='cubic'):
            # Both traces are separate on the radial chart. The regular
            # chart uses their common geometry test.
            selected_axis=axes[0]
        if local_ninth:
            alphas=((9,0),(0,9))
            if kernel=='cubic':
                selected_axis=axes[0]
        if split_ninth:
            alphas=((9,0),(0,9))
            selected_axis=axes[0]
            radial=radial_functions(kernel,alphas,selected_axis,'upper' if part=='ninth_pure_upper' else 'lower')
        elif split_octic:
            radial=radial_functions(kernel,alphas,selected_axis,'upper' if part=='octic_pure_upper' else 'lower')
        else:
            radial=radial_functions(kernel,alphas,selected_axis)
        radial_eligible=radial.admissible
        radial_weights=radial.weights
        radial_values=wp.types.vector(length=len(active_columns),dtype=real)
        if part not in ('septic_regular','ninth_min_two_regular','octic_pure_regular','ninth_pure_regular'):
            assert local_output
            @wp.func
            def radial_element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,
                               out:wp.array2d(dtype=real),target:int):
                values=radial_values()
                if radial_eligible(facets,first,last,query,h):
                    pair=radial_weights(facets,first,last,query,h)
                    for i in range(wp.static(len(active_columns))):
                        values[i]=pair[wp.static(axes[i])]
                return values
            return SimpleNamespace(element=radial_element,nu_degree=0,line_degree=0,radial_degrees=())
    positive_columns=tuple(min(r.alpha)==1 for _,r in active)
    cubic_ninth=precision=='float32' and kernel=='cubic' and ninth and any(positive_columns)
    cubic_only=cubic_ninth and all(positive_columns)
    cubic_mixed=cubic_ninth and not cubic_only
    if cubic_ninth:
        from ._triangle_power5_positive_first_trace import functions as positive_functions
        positive_trace=positive_functions(kernel)
        admissible=positive_trace.admissible
        positive_weights=positive_trace.weights
        positive_axes=tuple(0 if r.alpha[0] in (7,8) else 1 for _,r in active)
        positive_pack=wp.types.vector(length=len(active),dtype=real)
    conditioned_octic=(precision=='float32' and kernel in ('w4','w6') and octic
                        and any(0 in r.alpha for _,r in active))
    conditioned_cross=(octic or ninth) and all(
        conditioned_cross_scalar(precision,kernel,r) for _,r in active)
    conditioned_min_two=ninth and any(
        conditioned_ninth_min_two(precision,kernel,r) for _,r in active)
    conditioned_pure_trace=conditioned_septic or conditioned_octic or conditioned_cross or conditioned_min_two
    conditioned_radial=conditioned_sextic or conditioned_octic
    conditioned_scalar=(c6_fp32 and quintic) or conditioned_radial or conditioned_pure_trace
    radial_minimum2=.125 if conditioned_radial else .25
    radial_minimum=sqrt(radial_minimum2)
    # A prefix seed for the complete chord is needed only where an
    # endpoint at r >= radial_minimum could fall outside the positive tail.
    radial_cut_height=(radial_minimum-.1)/.9 if conditioned_radial else 4/9
    if conditioned_scalar:
        # Carry a binary scale in the trace to preserve physical values
        # whose unnormalized radial intermediates would be subnormal.
        trace_scale=2**16
        inner=tuple(trace_scale*x for x in inner)
        outer=inner if knot==1 else tuple(trace_scale*x for x in outer)
        normalizer/=trace_scale
    minimum_volume_degree=0 if c6_fp32 else 1
    volume_degree=5 if c6_fp32 else 1
    volume_derivative=(part=="all" and initialize and finalize and not compact_edge
                       and kernel in ('w4','w6') and bool(active)
                       and len({(sum(r.alpha),len(r.derivative)) for _,r in active})==1
                       and all(minimum_volume_degree<=sum(r.alpha)<=volume_degree and len(r.derivative) in orders for _,r in active))
    if volume_derivative:
        from ._triangle_power5_volume import regular_derivative_function
        volume_admissible,volume_element=regular_derivative_function(precision,kernel,active,local_output)
    moments,radials,J,need_f,need_slope=inventory(tuple(r for col,r in active),part)
    if quadratic:
        radials=(0,) if any(max(r.alpha)==2 for _,r in active) else ()
        moments=()
        J,need_f,need_slope=1,True,False
    if cubic_weight:
        radials=()
        moments=()
        J,need_f,need_slope=2,True,False
    if quartic:
        radials=(0,) if further_tail else ()
        moments=()
        J,need_f,need_slope=3,True,False
    if quintic:
        radials=()
        moments=()
        J,need_f,need_slope=4,True,False
    if sextic:
        radials=(0,) if sextic_radial else ()
        moments=()
        J,need_f,need_slope=5,True,False
    if septic:
        radials=()
        moments=()
        J,need_f,need_slope=6,True,False
    if octic:
        radials=(0,) if octic_radial else ()
        moments=()
        J,need_f,need_slope=7,True,False
    if ninth:
        radials=()
        moments=()
        J,need_f,need_slope=8,True,False
    if not local_output and part=="all" and radials and need_f and need_slope and all(sum(r.alpha)>0 and len(r.derivative)==2 for col,r in active):
        # Split only the radial-dependent family: the measured odd-degree
        # unsplit path already has lower register use and no spills.
        # These linear contributions share actual output columns, not a
        # scratch pack. End each local producer's lifetime before the next;
        # normalize only after the raw sum is complete.
        fields=functions(precision,requests,kernel,columns,"field",initialize,False,compact_edge)
        slopes=functions(precision,requests,kernel,columns,"slope",False,finalize,compact_edge)

        @wp.func
        def split_element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,out:wp.array2d(dtype=real),target:int):
            fields.element(query,h,facets,first,last,out,target)
            slopes.element(query,h,facets,first,last,out,target)
        return SimpleNamespace(element=split_element,nu_degree=max(fields.nu_degree,slopes.nu_degree),
                               line_degree=max(fields.line_degree,slopes.line_degree),radial_degrees=fields.radial_degrees)
    n=N+1 if need_f else N-1
    K=max(n+2*(J//2),N+1+max(radials,default=0) if radials else 0)
    linevec=wp.types.vector(length=J+1,dtype=real);seedvec=wp.types.vector(length=3,dtype=real)
    # A quintic trace uses the otherwise empty radial slot for Q3.
    radialvec=wp.types.vector(length=max(1,len(radials)),dtype=real)
    fcoeff={}
    if need_f:fcoeff.update({0:elevate(multiply_radius(inner,1),n),2:elevate(multiply_radius(outer,1),n)})
    if need_slope:fcoeff.update({1:elevate(tuple(N*(inner[i]-inner[i+1]) for i in range(N)),n),
                               3:elevate(tuple(N*(outer[i]-outer[i+1]) for i in range(N)),n)})
    second_order=6 if ninth else 5 if octic else 4 if septic else 3 if sextic else 2 if quintic else 1 if quartic else 0
    second_line=wp.types.vector(length=second_order+1,dtype=real)
    if further_tail:
        # The radial degree rises by two as the tangential order falls by
        # two. Both tail profiles use the same endpoint seeds.
        twice_inner,twice_outer,_,_,_=_tail_profiles(inner,outer,knot,vanish,normalizer)
        high_degree=len(twice_inner)
        assert high_degree+2*(second_order//2)==K
        second_coeff={4:multiply_radius(twice_inner,1)}
        if kernel=='cubic':
            second_coeff[6]=multiply_radius(twice_outer,1)
        @wp.func_native(line_source(precision,second_coeff,high_degree,second_order,K))
        def twice_primitive(s:real,c:real,left:real,right:real,kind:int)->second_line: ...
        @wp.func_native(line_support_source(precision,second_coeff,high_degree,second_order,late_scale=conditioned_scalar))
        def twice_support(deficit:real,c:real,kind:int,even:bool)->second_line: ...
        if conditioned_scalar:
            twice_ratio=None
            if conditioned_octic:
                @wp.func_native(ratio_tail_source(precision,second_coeff[4],high_degree,second_order))
                def twice_ratio(deficit:real,c:real)->second_line: ...
            twice_conditioned=conditioned_scalar_interval(precision,twice_primitive,twice_support,second_order+1,
                                                         twice_ratio)
    third_order=4 if ninth else 3 if octic else 2 if septic else 1 if sextic else 0
    third_line=wp.types.vector(length=third_order+1,dtype=real)
    if third_tail:
        third_inner,third_outer,_,_,_=_tail_profiles(twice_inner,twice_outer,knot,vanish+1,normalizer)
        third_degree=len(third_inner)
        assert third_degree+2*(third_order//2)==K
        third_coeff={8:multiply_radius(third_inner,1)}
        if kernel=='cubic':
            third_coeff[10]=multiply_radius(third_outer,1)
        @wp.func_native(line_source(precision,third_coeff,third_degree,third_order,K))
        def third_primitive(s:real,c:real,left:real,right:real,kind:int)->third_line: ...
        @wp.func_native(line_support_source(precision,third_coeff,third_degree,third_order,late_scale=conditioned_scalar))
        def third_support(deficit:real,c:real,kind:int,even:bool)->third_line: ...
        if conditioned_scalar:
            third_ratio=None
            if conditioned_octic:
                @wp.func_native(ratio_tail_source(precision,third_coeff[8],third_degree,third_order))
                def third_ratio(deficit:real,c:real)->third_line: ...
            third_conditioned=conditioned_scalar_interval(precision,third_primitive,third_support,third_order+1,
                                                         third_ratio)
    fourth_order=2 if ninth else 1 if octic else 0
    fourth_line=wp.types.vector(length=fourth_order+1,dtype=real)
    if fourth_tail:
        fourth_inner,fourth_outer,_,_,_=_tail_profiles(third_inner,third_outer,knot,vanish+2,normalizer)
        fourth_degree=len(fourth_inner)
        assert fourth_degree+2*(fourth_order//2)==K
        fourth_coeff={12:multiply_radius(fourth_inner,1)}
        if kernel=='cubic':
            fourth_coeff[14]=multiply_radius(fourth_outer,1)

        @wp.func_native(line_source(precision,fourth_coeff,fourth_degree,fourth_order,K))
        def fourth_primitive(s:real,c:real,left:real,right:real,kind:int)->fourth_line: ...

        @wp.func_native(line_support_source(precision,fourth_coeff,fourth_degree,fourth_order,late_scale=conditioned_scalar))
        def fourth_support(deficit:real,c:real,kind:int,even:bool)->fourth_line: ...
        if conditioned_scalar:
            fourth_ratio=None
            if conditioned_octic:
                @wp.func_native(ratio_tail_source(precision,fourth_coeff[12],fourth_degree,fourth_order))
                def fourth_ratio(deficit:real,c:real)->fourth_line: ...
            fourth_conditioned=conditioned_scalar_interval(precision,fourth_primitive,fourth_support,fourth_order+1,
                                                          fourth_ratio)
    if fifth_tail:
        fifth_inner,fifth_outer,_,_,_=_tail_profiles(fourth_inner,fourth_outer,knot,vanish+3,normalizer)
        fifth_degree=len(fifth_inner)
        assert fifth_degree==K
        fifth_coeff={16:multiply_radius(fifth_inner,1)}
        if kernel=='cubic':
            fifth_coeff[18]=multiply_radius(fifth_outer,1)
        fifth_line=wp.types.vector(length=1,dtype=real)

        @wp.func_native(line_source(precision,fifth_coeff,fifth_degree,0,K))
        def fifth_primitive(s:real,c:real,left:real,right:real,kind:int)->fifth_line: ...

        @wp.func_native(line_support_source(precision,fifth_coeff,fifth_degree,0))
        def fifth_support(deficit:real,c:real,kind:int,even:bool)->fifth_line: ...
    # A scalar radial-only group does not execute the trace producer.
    if not fcoeff:fcoeff={0:elevate(multiply_radius(inner,1),N+1)};n=N+1
    if kernel!='cubic':fcoeff={kind:g for kind,g in fcoeff.items() if kind<2}

    if c6_fp32 and all(not any(r.alpha) and not r.derivative for _,r in active):
        # The degree-56 finite part loses digits near the old crossover.
        # At κ=.045 the positive remainder bound still fits the existing cap.
        @wp.func_native(prepare_source(precision,K,positive_kappa=.045,positive_tolerance=2.**-24))
        def prepare(s:real,c:real,rational:bool)->seedvec: ...
    else:
        @wp.func_native(prepare_source(precision,K))
        def prepare(s:real,c:real,rational:bool)->seedvec: ...

    @wp.func_native(line_source(precision,fcoeff,n,J,K))
    def primitive(s:real,c:real,left:real,right:real,kind:int)->linevec: ...

    @wp.func_native(line_source(precision,fcoeff,n,J,K,complete=True))
    def complete_primitive(s:real,c:real,left:real,right:real,kind:int)->linevec: ...

    @wp.func_native('return ::fmaf(a,b,c);'  if precision=='float32' else 'return ::fma(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    @wp.func
    def project(ax:real,ay:real,x:real,y:real):
        px=ax*x;py=ay*y
        # Axis exchange preserves the order of the rounded products.
        if wp.abs(px)>wp.abs(py) or (wp.abs(px)==wp.abs(py) and wp.abs(ax)>wp.abs(ay)):
            return fma(ax,x,py)
        return fma(ay,y,px)

    @wp.func
    def power(x:real,n:int):
        value=real(1)
        for i in range(n):value*=x
        return value

    @wp.func_native(line_support_source(precision,fcoeff,n,J,late_scale=conditioned_scalar))
    def support_line(deficit:real,c:real,kind:int,even:bool)->linevec: ...

    if conditioned_scalar:
        primary_ratio=None
        if conditioned_octic:
            @wp.func_native(ratio_tail_source(precision,fcoeff[0],n,J))
            def primary_ratio(deficit:real,c:real)->linevec: ...
        primary_conditioned=conditioned_scalar_interval(precision,primitive,support_line,J+1,primary_ratio)

    @wp.func
    def endpoint_deficit(offset:vec,h:real):
        x=wp.max(wp.abs(offset[0]),wp.abs(offset[1]))
        y=wp.min(wp.abs(offset[0]),wp.abs(offset[1]))
        if wp.static(quartic or quintic or sextic or septic or octic or ninth):
            # Evaluate the authored radial deficit in physical coordinates.
            # The support exponent amplifies one ULP of the earlier ratio
            # before the boundary terms cancel. Recover the rounded
            # square products' residual before forming the rationalized gap.
            x2=x*x
            y2=y*y
            radius2=x2+y2
            remainder=(x2-radius2)+y2
            remainder=remainder+fma(x,x,-x2)+fma(y,y,-y2)
            gap=fma(h,h,-radius2)-remainder
            return wp.max(real(0),gap/(h*(h+wp.sqrt(radius2))))
        else:
            a=x/h;b=y/h
            gap2=fma(-b,b,((h-x)/h)*(real(1)+a))
            return wp.max(real(0),gap2/(real(1)+wp.sqrt(fma(a,a,b*b))))

    @wp.func
    def physical_interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,dl:real,dh:real,kind:int):
        if lo*hi>real(0) and wp.max(dl,dh)<=real(.9)*(real(1)-c) and wp.max(dl,dh)<=real(.5):
            begin=support_line(dl,c,kind,True);end=support_line(dh,c,kind,True)
            if lo>real(0):
                return begin-end
            if wp.static(ninth):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5],end[6]-begin[6],begin[7]-end[7],end[8]-begin[8])
            elif wp.static(octic):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5],end[6]-begin[6],begin[7]-end[7])
            elif wp.static(septic):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5],end[6]-begin[6])
            elif wp.static(sextic):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5])
            elif wp.static(quintic):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4])
            elif wp.static(quartic):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3])
            elif wp.static(cubic_weight):
                return linevec(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2])
            else:
                return linevec(end[0]-begin[0],begin[1]-end[1])
        return primitive(hi,c,right[0],right[1],kind)-primitive(lo,c,left[0],left[1],kind)

    if further_tail:
        @wp.func
        def twice_interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,dl:real,dh:real,kind:int):
            if lo*hi>real(0) and wp.max(dl,dh)<=real(.9)*(real(1)-c) and wp.max(dl,dh)<=real(.5):
                begin=twice_support(dl,c,kind,True)
                end=twice_support(dh,c,kind,True)
                if lo>real(0):
                    return begin-end
                if wp.static(ninth):
                    return second_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5],end[6]-begin[6])
                elif wp.static(octic):
                    return second_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4],begin[5]-end[5])
                elif wp.static(septic):
                    return second_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4])
                elif wp.static(sextic):
                    return second_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3])
                elif wp.static(quintic):
                    return second_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2])
                elif wp.static(quartic):
                    return second_line(end[0]-begin[0],begin[1]-end[1])
                else:
                    return end-begin
            return twice_primitive(hi,c,right[0],right[1],kind)-twice_primitive(lo,c,left[0],left[1],kind)

    if third_tail:
        @wp.func
        def third_interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,dl:real,dh:real,kind:int):
            if lo*hi>real(0) and wp.max(dl,dh)<=real(.9)*(real(1)-c) and wp.max(dl,dh)<=real(.5):
                begin=third_support(dl,c,kind,True)
                end=third_support(dh,c,kind,True)
                if lo>real(0):
                    return begin-end
                if wp.static(ninth):
                    return third_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3],end[4]-begin[4])
                elif wp.static(octic):
                    return third_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2],begin[3]-end[3])
                elif wp.static(septic):
                    return third_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2])
                elif wp.static(sextic):
                    return third_line(end[0]-begin[0],begin[1]-end[1])
                else:
                    return end-begin
            return third_primitive(hi,c,right[0],right[1],kind)-third_primitive(lo,c,left[0],left[1],kind)

    if fourth_tail:
        @wp.func
        def fourth_interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,dl:real,dh:real,kind:int):
            if lo*hi>real(0) and wp.max(dl,dh)<=real(.9)*(real(1)-c) and wp.max(dl,dh)<=real(.5):
                begin=fourth_support(dl,c,kind,True)
                end=fourth_support(dh,c,kind,True)
                if lo>real(0):
                    return begin-end
                if wp.static(ninth):
                    return fourth_line(end[0]-begin[0],begin[1]-end[1],end[2]-begin[2])
                elif wp.static(octic):
                    return fourth_line(end[0]-begin[0],begin[1]-end[1])
                else:
                    return end-begin
            return fourth_primitive(hi,c,right[0],right[1],kind)-fourth_primitive(lo,c,left[0],left[1],kind)

    if fifth_tail:
        @wp.func
        def fifth_interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,dl:real,dh:real,kind:int):
            if lo*hi>real(0) and wp.max(dl,dh)<=real(.9)*(real(1)-c) and wp.max(dl,dh)<=real(.5):
                begin=fifth_support(dl,c,kind,True)[0]
                end=fifth_support(dh,c,kind,True)[0]
                return begin-end if lo>real(0) else end-begin
            return fifth_primitive(hi,c,right[0],right[1],kind)[0]-fifth_primitive(lo,c,left[0],left[1],kind)[0]

    @wp.func
    def line_tail(s:real,c:real,kind:int,even:bool):
        R=wp.sqrt(fma(c,c,s*s));d=fma(-s,s,(real(1)-c)*(real(1)+c))/(real(1)+R)
        return support_line(d,c,kind,even)

    @wp.func
    def interval(lo:real,hi:real,c:real,left:seedvec,right:seedvec,cutstate:seedvec,kind:int):
        value=linevec()
        if hi>lo:
            a=wp.min(wp.abs(lo),wp.abs(hi));R=wp.sqrt(fma(c,c,a*a))
            if lo*hi>real(0) and R>=real(.5) and real(1)-R<=real(.9)*(real(1)-c):
                low=wp.min(wp.abs(lo),wp.abs(hi));high=wp.max(wp.abs(lo),wp.abs(hi))
                value=line_tail(low,c,kind,True)-line_tail(high,c,kind,True)
                if hi<=real(0):
                    for j in range(wp.static(J+1)):
                        if wp.static(j%2==1):value[j]=-value[j]
            else:
                pr=primitive(hi,c,right[0],right[1],kind);pl=primitive(lo,c,left[0],left[1],kind);value=pr-pl
                if wp.static(J>=1):
                    sl=line_tail(lo,c,kind,False);sr=line_tail(hi,c,kind,False)
                    for j in range(wp.static(J+1)):
                        if wp.static(j%2==1):
                            if wp.abs(sl[j])+wp.abs(sr[j])<wp.abs(pl[j])+wp.abs(pr[j]):value[j]=sl[j]-sr[j]
            if lo<real(0) and hi>real(0):
                rl=wp.sqrt(fma(c,c,lo*lo));rh=wp.sqrt(fma(c,c,hi*hi))
                if real(1)-rl<=real(.9)*(real(1)-c) and real(1)-rh<=real(.9)*(real(1)-c):
                    sl=line_tail(lo,c,kind,True);sr=line_tail(hi,c,kind,True)
                    cut=wp.sqrt((real(1)-c)*(real(1)+c))
                    total=complete_primitive(cut,c,cutstate[0],cutstate[1],kind)
                    for j in range(wp.static(J+1)):
                        if wp.static(j%2==0):value[j]=real(2)*total[j]-sl[j]-sr[j]
                        else:value[j]=sl[j]-sr[j]
        return value

    if radials:
        radial_inner=fourth_inner if octic else third_inner if sextic else twice_inner if quartic else inner
        radial_outer=fourth_outer if octic else third_outer if sextic else twice_outer if quartic else outer
        green_coeff={d:elevate(green(radial_inner,d),K) for d in radials}
        tail_coeff={d:elevate(tail_coefficients(radial_outer,d),K+1) for d in radials}
        single=wp.types.vector(length=1,dtype=real)

        @wp.func_native(line_source(precision,green_coeff,K,0,K))
        def radial_primitive(s:real,c:real,left:real,right:real,kind:int)->single: ...

        @wp.func_native(prefix_source(precision,tail_coeff,K))
        def prefix(s:real,c:real,left:real,right:real,rational:real,kind:int)->real: ...

        @wp.func_native(support_source(precision,tail_coeff,vanish+4 if octic else vanish+3 if sextic else vanish+2 if quartic else vanish+1,
                                       late_scale=conditioned_radial))
        def support(deficit:real,c:real,kind:int)->real: ...

        @wp.func
        def tail(s:real,c:real,state:seedvec,cutstate:seedvec,cut:real,degree:int,known_deficit:real):
            deficit=known_deficit
            if deficit<real(0):
                R=wp.sqrt(fma(c,c,s*s))
                deficit=fma(-s,s,(real(1)-c)*(real(1)+c))/(real(1)+R)
            value=real(0)
            if deficit>real(0):
                if deficit<=real(.9)*(real(1)-c):value=support(deficit,c,degree)
                else:value=prefix(cut,c,cutstate[0],cutstate[1],cutstate[2],degree)-prefix(s,c,state[0],state[1],state[2],degree)
            return value

        @wp.func
        def tail_interval(lo:real,hi:real,c:real,ls:seedvec,hs:seedvec,cs:seedvec,cut:real,degree:int,dl:real,dh:real):
            value=real(0)
            if hi>lo:
                if lo>=real(0):value=tail(lo,c,ls,cs,cut,degree,dl)-tail(hi,c,hs,cs,cut,degree,dh)
                elif hi<=real(0):value=tail(-hi,c,hs,cs,cut,degree,dh)-tail(-lo,c,ls,cs,cut,degree,dl)
                else:
                    middle_deficit=real(1)-c if wp.static(quartic) else real(-1)
                    value=real(2)*tail(real(0),c,seedvec(),cs,cut,degree,middle_deficit)-tail(-lo,c,ls,cs,cut,degree,dl)-tail(hi,c,hs,cs,cut,degree,dh)
            return value

    @wp.func
    def prepared(s:real,c:real,allow_tail:bool):
        rational=False
        if allow_tail and c>real(0) and wp.abs(s)>real(0):
            R=wp.sqrt(fma(c,c,s*s))
            rational=R>=real(wp.static(radial_minimum)) and real(1)-R>real(.9)*(real(1)-c)
        return prepare(s,c,rational)

    @wp.func
    def angle(height:real,lower:real,upper:real):
        return wp.atan2(height*(upper-lower),height*height+lower*upper)

    # The contracted output formula is static exact algebra. It reads only
    # requested trace moments and five-or-fewer axisymmetric radial moments.
    code='using T=SCALAR;auto power=[](T x,int n){T r=T(1);for(int i=0;i<n;++i)r*=x;return r;};\n'
    if conditioned_octic:
        code+=r'''
auto pure_trace=[&](int n,T offset,T tangent,const auto& m,int shift){
    T result=T(0),coefficient=T(1);
    for(int i=0;i<=n;++i){
        T factor=coefficient*power(tangent,i)*power(offset,n-i);
        result=FMA(factor,m[shift+i],result);
        coefficient=coefficient*T(n-i)/T(i+1);
    }
    return result;
};
'''
    elif conditioned_pure_trace:
        # Factor the larger Cartesian projection out of the pure trace.
        # Both Horner directions use a ratio of magnitude at most one.
        code+=r'''
auto pure_trace=[&](int n,T offset,T tangent,const auto& m,int shift){
    if(wp::abs(tangent)>=wp::abs(offset)){
        if(tangent==T(0))return T(0);
        T u=offset/tangent,value=m[shift],coefficient=T(1);
        for(int i=1;i<=n;++i){coefficient=coefficient*T(n+1-i)/T(i);value=FMA(value,u,coefficient*m[shift+i]);}
        return value*power(tangent,n);
    }
    T u=tangent/offset,value=m[shift+n],coefficient=T(1);
    for(int i=1;i<=n;++i){coefficient=coefficient*T(n+1-i)/T(i);value=FMA(value,u,coefficient*m[shift+n-i]);}
    return value*power(offset,n);
};
'''
    code+='T ox=height*ty,oy=-height*tx;\n'
    if local_output:
        weights=wp.types.vector(length=len(active),dtype=real)
        code+=f'wp::vec_t<{len(active)},T> values(T(0));\n'
    moment_expr={}
    for alpha in moments:
        mean,poly=angular(alpha);expr=[]
        if mean:expr.append(literal(mean)+f'*radial[{radials.index(sum(alpha))}]')
        for a,b,c in poly:expr.append(literal(-c)+'*'+polynomial((a,b),'f',1))
        moment_expr[alpha]='('+('+'.join(expr) or 'T(0)')+')'
    for index,(col,r) in enumerate(active):
        alpha=r.alpha;ds=tuple(sorted(r.derivative));expr=[]
        if quadratic:
            if alpha==(2,0):expr=['radial[0]-ty*(ox*f[0]+tx*f[1])']
            elif alpha==(0,2):expr=['radial[0]+tx*(oy*f[0]+ty*f[1])']
            else:expr=['-ty*(oy*f[0]+ty*f[1])']
        elif cubic_weight:
            # A unit exponent eliminates the lower area term. Pure cubes
            # contribute twice the remaining-mass trace of the next profile.
            x,y=alpha
            if x==1:
                expr=['-ty*'+polynomial((0,2),'f')]
            elif y==1:
                expr=['tx*'+polynomial((2,0),'f')]
            elif x==3:
                expr=['-ty*('+polynomial((2,0),'f')+'+T(2)*second[0])']
            else:
                expr=['tx*('+polynomial((0,2),'f')+'+T(2)*second[0])']
        elif quartic:
            if alpha==(4,0):expr=['-ty*'+polynomial((3,0),'f')+'-T(3)*ty*'+polynomial((1,0),'second')+'+T(3)*radial[0]']
            elif alpha==(0,4):expr=['tx*'+polynomial((0,3),'f')+'+T(3)*tx*'+polynomial((0,1),'second')+'+T(3)*radial[0]']
            elif alpha==(2,2):expr=['-ty*'+polynomial((1,2),'f')+'+tx*'+polynomial((0,1),'second')+'+radial[0]']
            elif alpha==(3,1):expr=['tx*'+polynomial((3,0),'f')]
            else:expr=['-ty*'+polynomial((0,3),'f')]
        elif sextic or septic or octic or ninth:
            weight=list(alpha)
            # An odd exponent removes the volume term. Otherwise exhaust
            # the larger exponent before reducing the other coordinate.
            if septic or ninth:
                axis=0 if weight[0]%2 else 1
                if cubic_even_gauge:
                    axis=1-axis
            else:
                axis=0 if weight[0]>=weight[1] else 1
                if weight[0]%2:
                    # The smaller odd exponent needs at most two radial tails.
                    axis=0 if weight[0]<=weight[1] else 1
            trace_coefficient=1
            trace_slots=[('f',0),('second',0),('slope',0)]
            if septic:
                trace_slots.append(('radial',0))
            if octic or ninth:
                trace_slots.append(('slope',third_order+1))
            if ninth:
                trace_slots.append(('radial',0))
            for line,shift in trace_slots:
                if not weight[axis]:axis=1-axis
                exponent=weight[axis]
                weight[axis]-=1
                normal='(-ty)' if axis==0 else 'tx'
                if conditioned_pure_trace and 0 in weight:
                    term=pure_polynomial(weight,line,shift)
                elif conditioned_min_two and min(alpha)==2:
                    # Contract the squared coordinate against three shifted
                    # moments of the factored pure trace.
                    minor=1-axis
                    small_offset,small_slope=('ox','tx') if minor==0 else ('oy','ty')
                    pure=[0,0]
                    pure[axis]=weight[axis]
                    m0,m1,m2=(pure_polynomial(pure,line,shift+q) for q in range(3))
                    term=(f'FMA({small_slope}*{small_slope},{m2},'
                          f'FMA(T(2)*{small_slope}*{small_offset},{m1},{small_offset}*{small_offset}*{m0}))')
                else:
                    term=polynomial(tuple(weight),line,shift)
                expr.append(f'T({trace_coefficient})*'+normal+'*'+term)
                if exponent==1:break
                weight[axis]-=1
                trace_coefficient*=exponent-1
                if not any(weight):
                    expr.append(f'T({trace_coefficient})*radial[0]')
                    break
        elif quintic:
            # Removing the odd exponent leaves even powers in each trace.
            axis=0 if alpha[0]%2 else 1
            first=list(alpha)
            first[axis]-=1
            trace=polynomial(tuple(first),'f')
            if alpha[axis]>=3:
                lower=first.copy()
                lower[axis]-=2
                trace+=f'+T({alpha[axis]-1})*'+polynomial(tuple(lower),'second')
            if alpha[axis]==5:
                trace+='+T(8)*radial[0]'
            normal='(-ty)' if axis==0 else 'tx'
            expr=[normal+'*('+trace+')']
        elif not ds:expr=[moment_expr[alpha]]
        elif len(ds)==1:
            i=ds[0];normal='ty' if i==0 else '(-tx)'
            expr=['-'+normal+'*'+polynomial(alpha,'f')]
            if alpha[i]:
                a=list(alpha);a[i]-=1;expr.append(literal(alpha[i])+'*'+moment_expr[tuple(a)])
        else:
            i,j=ds;ni='ty' if i==0 else '(-tx)';nj='ty' if j==0 else '(-tx)'
            a=list(alpha);a[j]+=1;expr=[] if part=='field' else ['-'+ni+'*'+polynomial(tuple(a),'slope')]
            if part!='slope' and alpha[i]:
                a=list(alpha);a[i]-=1;expr.append('-'+literal(alpha[i])+'*'+nj+'*'+polynomial(tuple(a),'f'))
                if a[j]:expr.append(literal(alpha[i]*a[j])+'*'+moment_expr[(a[0]-(j==0),a[1]-(j==1))])
        if not expr:continue
        if local_output:
            code+=f'values[{index}]='+ '+'.join(expr)+';\n'
        else:
            code+=f'auto p{col}=(T*)((char*)out.data+target*out.strides[0]+{col}*out.strides[1]);\n*p{col}+=('+ '+'.join(expr)+');\n'

    if local_output:
        @wp.func_native(specialize(code+'return values;',precision))
        def contract_values(f:linevec,slope:linevec,radial:radialvec,second:second_line,height:real,tx:real,ty:real)->weights: ...
    else:
        @wp.func_native(specialize(code+'return;',precision))
        def contract(f:linevec,slope:linevec,radial:radialvec,second:second_line,height:real,tx:real,ty:real,out:wp.array2d(dtype=real),target:int): ...

    # Exact inner/outer radial masses, used only by the regular Green chart.
    masses=[]
    for d in radials:
        mi=tail_coefficients(radial_inner,d)[0]*knot**(d+2)
        q=tail_coefficients(radial_outer,d);degree=len(q)-1
        qo=sum((v*comb(degree,i)*knot**i*(1-knot)**(degree-i) for i,v in enumerate(q)),F(0))
        masses.append(float(mi+qo))

    knot=float(knot)

    @wp.func
    def element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,out:wp.array2d(dtype=real),target:int):
        masked=bool(False)
        if wp.static(radial_part and part in ('septic_regular','ninth_min_two_regular','octic_pure_regular','ninth_pure_regular')):
            if radial_eligible(facets,first,last,query,h):
                if wp.static(c4_octic_mask):
                    masked=True
                else:
                    return radial_values()
        if wp.static(cubic_only):
            if admissible(facets,first,last,query,h):
                positive=positive_weights(facets,first,last,query,h)
                if wp.static(local_output):
                    packed=positive_pack()
                    for i in range(wp.static(len(active_columns))):
                        packed[i]=positive[wp.static(positive_axes[i])]
                    return packed
                else:
                    for i in range(wp.static(len(active_columns))):
                        out[target,wp.static(active_columns[i])]=positive[wp.static(positive_axes[i])]
                    return
        if wp.static(volume_derivative):
            if volume_admissible(query,h,facets,first,last):
                if wp.static(local_output):
                    return volume_element(query,h,facets,first,last,out,target)
                else:
                    volume_element(query,h,facets,first,last,out,target)
                    return
        if wp.static(local_output):
            result=weights()
        else:
            for col in range(wp.static(len(requests))):
                if wp.static(initialize and col in active_columns):out[target,col]=real(0)
        outside=bool(False);minimum=real(1)
        if wp.static(bool(radials)):
            for face in range(first,last):
                p=(facets[face,0]-query)/h;q=(facets[face,1]-query)/h;t=wp.normalize(facets[face,1]-facets[face,0])
                lower=fma(t[0],p[0],t[1]*p[1]);upper=fma(t[0],q[0],t[1]*q[1]);base=p
                if wp.dot(q,q)<wp.dot(p,p):base=q
                height=fma(t[1],base[0],-t[0]*base[1]);closest=wp.clamp(real(0),lower,upper)
                outside=outside or height<real(0);minimum=wp.min(minimum,fma(height,height,closest*closest))
        far=minimum>=real(wp.static(radial_minimum2)) and (outside or wp.static(compact_edge))
        for face in range(first,last):
            p=(facets[face,0]-query)/h;q=(facets[face,1]-query)/h;t=wp.normalize(facets[face,1]-facets[face,0])
            lower=fma(t[0],p[0],t[1]*p[1]);upper=fma(t[0],q[0],t[1]*q[1]);base=p
            if wp.dot(q,q)<wp.dot(p,p):base=q
            height=fma(t[1],base[0],-t[0]*base[1])
            if wp.static(physical_trace):
                p0=facets[face,0]-query;q0=facets[face,1]-query
                edge=facets[face,1]-facets[face,0]
                length=wp.sqrt(fma(edge[0],edge[0],edge[1]*edge[1]))
                div=length*h
                lower=fma(edge[0],p0[0],edge[1]*p0[1])/div
                upper=fma(edge[0],q0[0],edge[1]*q0[1])/div
                near=p0
                if wp.dot(q,q)<wp.dot(p,p):near=q0
                height=fma(edge[1],near[0],-edge[0]*near[1])/div
                if wp.static(conditioned_septic or conditioned_min_two):
                    major=wp.max(wp.abs(edge[0]),wp.abs(edge[1]))
                    minor=wp.min(wp.abs(edge[0]),wp.abs(edge[1]))
                    length=wp.sqrt(fma(major,major,minor*minor))
                    div=length*h
                    lower=project(edge[0],edge[1],p0[0],p0[1])/div
                    upper=project(edge[0],edge[1],q0[0],q0[1])/div
                    height=project(edge[1],-edge[0],near[0],near[1])/div
                t=vec(edge[0]/length,edge[1]/length,real(0))
            c=wp.abs(height)
            f=linevec();slope=linevec();radial=radialvec();second=second_line();third=third_line();fourth=fourth_line()
            if c<real(1):
                cut=wp.sqrt((real(1)-c)*(real(1)+c));lo=wp.max(lower,-cut);hi=wp.min(upper,cut)
                if hi>lo:
                    if wp.static(physical_trace):
                        dl=real(0);dh=real(0)
                        if lower>-cut:dl=endpoint_deficit(p0,h)
                        if upper<cut:dh=endpoint_deficit(q0,h)
                    allow_tail=bool(False)
                    if wp.static(bool(radials)):allow_tail=far or wp.static(kernel=='cubic')
                    ls=prepared(lo,c,allow_tail);hs=prepared(hi,c,allow_tail)
                    cs=prepare(cut,c,allow_tail and c>real(wp.static(radial_cut_height)))
                    if wp.static(conditioned_scalar):
                        middle=real(0);middle_state=seedvec()
                        chart=real(.9)*(real(1)-c)
                        # An interval with two interior endpoints may cross
                        # the boundary of the existing bounded support chart.
                        if lo*hi>real(0) and real(0)<wp.min(dl,dh)<chart and wp.max(dl,dh)>chart:
                            middle=wp.sqrt((real(1)+c-chart)*((real(1)-c)-chart))
                            middle_state=prepare(middle,c,False)
                            if lo<real(0):
                                middle=-middle
                    # Positive pieces are integrated separately for cubic;
                    # no subtraction of two nearly equal powered profiles.
                    innerlo=lo;innerhi=hi;ks=seedvec();kcut=real(0)
                    if wp.static(kernel=='cubic'):
                        if c<real(knot):
                            kcut=wp.sqrt((real(knot)-c)*(real(knot)+c));innerlo=wp.max(lo,-kcut);innerhi=wp.min(hi,kcut)
                            ks=prepared(kcut,c,allow_tail)
                        else:innerhi=innerlo
                    if innerhi>innerlo:
                        left=ls;right=hs
                        if wp.static(kernel=='cubic'):
                            if innerlo>lo:left=ks
                            if innerhi<hi:right=ks
                        if wp.static(need_f):
                            if wp.static(physical_trace):
                                if wp.static(kernel=='cubic'):
                                    local=primitive(innerhi/real(knot),c/real(knot),right[0],right[1],0)-primitive(innerlo/real(knot),c/real(knot),left[0],left[1],0)
                                elif wp.static(conditioned_scalar):
                                    local=primary_conditioned(lo,hi,c,left,right,dl,dh,middle,middle_state,0)
                                else:
                                    local=physical_interval(lo,hi,c,left,right,dl,dh,0)
                            else:
                                local=interval(innerlo/real(knot),innerhi/real(knot),c/real(knot),left,right,ks if wp.static(kernel=='cubic') else cs,0)
                            for j in range(wp.static(J+1)):f[j]+=power(real(knot),j+1)*local[j]
                        if wp.static(further_tail):
                            if wp.static(kernel=='cubic'):
                                pair_trace=twice_primitive(innerhi/real(knot),c/real(knot),right[0],right[1],4)-twice_primitive(innerlo/real(knot),c/real(knot),left[0],left[1],4)
                                for j in range(wp.static(second_order+1)):
                                    second[j]+=power(real(knot),j+1)*pair_trace[j]
                            elif wp.static(conditioned_scalar):
                                second+=twice_conditioned(lo,hi,c,left,right,dl,dh,middle,middle_state,4)
                            else:
                                second+=twice_interval(lo,hi,c,left,right,dl,dh,4)
                        if wp.static(third_tail):
                            if wp.static(kernel=='cubic'):
                                begin=third_primitive(innerlo/real(knot),c/real(knot),left[0],left[1],8)
                                end=third_primitive(innerhi/real(knot),c/real(knot),right[0],right[1],8)
                                for j in range(wp.static(third_order+1)):
                                    third[j]+=power(real(knot),j+1)*(end[j]-begin[j])
                            elif wp.static(conditioned_scalar):
                                third+=third_conditioned(lo,hi,c,left,right,dl,dh,middle,middle_state,8)
                            else:
                                third+=third_interval(lo,hi,c,left,right,dl,dh,8)
                        if wp.static(fourth_tail):
                            if wp.static(kernel=='cubic'):
                                fourth_begin=fourth_primitive(innerlo/real(knot),c/real(knot),left[0],left[1],12)
                                fourth_end=fourth_primitive(innerhi/real(knot),c/real(knot),right[0],right[1],12)
                                for j in range(wp.static(fourth_order+1)):
                                    fourth[j]+=power(real(knot),j+1)*(fourth_end[j]-fourth_begin[j])
                            elif wp.static(conditioned_scalar):
                                fourth+=fourth_conditioned(lo,hi,c,left,right,dl,dh,middle,middle_state,12)
                            else:
                                fourth+=fourth_interval(lo,hi,c,left,right,dl,dh,12)
                        if wp.static(fifth_tail):
                            if wp.static(kernel=='cubic'):
                                fifth_begin=fifth_primitive(innerlo/real(knot),c/real(knot),left[0],left[1],16)[0]
                                fifth_end=fifth_primitive(innerhi/real(knot),c/real(knot),right[0],right[1],16)[0]
                                radial[0]+=real(knot)*(fifth_end-fifth_begin)
                            else:
                                radial[0]+=fifth_interval(lo,hi,c,left,right,dl,dh,16)
                        if wp.static(need_slope):
                            local=interval(innerlo/real(knot),innerhi/real(knot),c/real(knot),left,right,ks if wp.static(kernel=='cubic') else cs,1)
                            for j in range(wp.static(J+1)):slope[j]+=power(real(knot),j)*local[j]/real(knot)
                        if wp.static(bool(radials)):
                            if not far and c>real(0):
                                for k in range(wp.static(len(radials))):
                                    degree=wp.static(radials[k])
                                    value=radial_primitive(innerhi/real(knot),c/real(knot),right[0],right[1],degree)[0]-radial_primitive(innerlo/real(knot),c/real(knot),left[0],left[1],degree)[0]
                                    radial[k]+=height*power(real(knot),degree+1)*value
                    if wp.static(kernel=='cubic'):
                        for side in range(2):
                            a=lo;b=wp.min(hi,-kcut);left=ls;right=ks
                            if side==1:a=wp.max(lo,kcut);b=hi;left=ks;right=hs
                            if c>=real(knot):
                                a=lo;b=hi;left=ls;right=hs
                                if side==1:b=a
                            if b>a:
                                if a==lo:left=ls
                                if b==hi:right=hs
                                if wp.static(need_f):
                                    if wp.static(physical_trace):
                                        a_deficit=dl if a==lo else real(.5)
                                        b_deficit=dh if b==hi else real(.5)
                                        f+=physical_interval(a,b,c,left,right,a_deficit,b_deficit,2)
                                        if wp.static(further_tail):
                                            second+=twice_interval(a,b,c,left,right,a_deficit,b_deficit,6)
                                        if wp.static(third_tail):
                                            third+=third_interval(a,b,c,left,right,a_deficit,b_deficit,10)
                                        if wp.static(fourth_tail):
                                            fourth+=fourth_interval(a,b,c,left,right,a_deficit,b_deficit,14)
                                        if wp.static(fifth_tail):
                                            radial[0]+=fifth_interval(a,b,c,left,right,a_deficit,b_deficit,18)
                                    else:
                                        f+=interval(a,b,c,left,right,cs,2)
                                if wp.static(need_slope):slope+=interval(a,b,c,left,right,cs,3)
                                if wp.static(bool(radials)):
                                    # The knot seed is the same dimensionless
                                    # kappa at either sign and either scale.
                                    if a!=lo:left=prepared(a,c,True)
                                    if b!=hi:right=prepared(b,c,True)
                                    for k in range(wp.static(len(radials))):
                                        da=real(-1);db=real(-1)
                                        if wp.static(quartic or sextic or octic):
                                            da=dl if a==lo else real(.5)
                                            db=dh if b==hi else real(.5)
                                        radial[k]-=height*tail_interval(a,b,c,left,right,cs,cut,wp.static(radials[k]),da,db)
                    if wp.static(bool(radials)):
                        if far:
                            for k in range(wp.static(len(radials))):
                                if wp.static(kernel!='cubic'):
                                    da=real(-1);db=real(-1)
                                    if wp.static(quartic or sextic or octic):
                                        da=dl;db=dh
                                    radial[k]=-height*tail_interval(lo,hi,c,ls,hs,cs,cut,wp.static(radials[k]),da,db)
            if wp.static(bool(radials)):
                if not far and c>real(0):
                    # Outside the inner polynomial region, the global regular
                    # field is M/r^2 minus the small outer remaining mass.
                    if c>=real(knot):
                        for k in range(wp.static(len(radials))):radial[k]+=real(wp.static(masses[k]))*angle(height,lower,upper)
                    else:
                        diskcut=wp.sqrt((real(knot)-c)*(real(knot)+c))
                        if lower<-diskcut:
                            for k in range(wp.static(len(radials))):radial[k]+=real(wp.static(masses[k]))*angle(height,lower,wp.min(upper,-diskcut))
                        if upper>diskcut:
                            for k in range(wp.static(len(radials))):radial[k]+=real(wp.static(masses[k]))*angle(height,wp.max(lower,diskcut),upper)
                    if wp.static(compact_edge):
                        # The near-origin regular chart is the stable producer.
                        # Remove its full-edge circulation to form the compact
                        # boundary correction; winding restores it once/query.
                        for k in range(wp.static(len(radials))):radial[k]-=real(wp.static(masses[k]))*angle(height,lower,upper)
            if wp.static(third_tail):
                if wp.static(sextic or septic or octic or ninth):
                    # The scalar trace has no differentiated radial profile.
                    for j in range(wp.static(third_order+1)):
                        slope[j]=third[j]
                else:
                    radial[0]=third[0]
            if wp.static(fourth_tail):
                if wp.static(octic or ninth):
                    for j in range(wp.static(fourth_order+1)):
                        slope[wp.static(third_order+1)+j]=fourth[j]
                else:
                    radial[0]=fourth[0]
            if wp.static(local_output):
                result+=contract_values(f,slope,radial,second,height,t[0],t[1])
            else:
                contract(f,slope,radial,second,height,t[0],t[1],out,target)
        if wp.static(local_output):
            result=result*real(normalizer)
            if wp.static(c4_octic_mask):
                if masked:
                    for i in range(wp.static(len(active_columns))):
                        if wp.static(c4_pure_columns[i]):
                            result[i]=real(0)
            if wp.static(cubic_mixed):
                if admissible(facets,first,last,query,h):
                    positive=positive_weights(facets,first,last,query,h)
                    for i in range(wp.static(len(active_columns))):
                        if wp.static(positive_columns[i]):
                            result[i]=positive[wp.static(positive_axes[i])]
            return result
        else:
            for col in range(wp.static(len(requests))):
                if wp.static(finalize and col in active_columns):out[target,col]*=real(normalizer)
            if wp.static(cubic_mixed):
                if admissible(facets,first,last,query,h):
                    positive=positive_weights(facets,first,last,query,h)
                    for i in range(wp.static(len(active_columns))):
                        if wp.static(positive_columns[i]):
                            out[target,wp.static(active_columns[i])]=positive[wp.static(positive_axes[i])]
    return SimpleNamespace(element=element,nu_degree=K,line_degree=J,radial_degrees=radials)
