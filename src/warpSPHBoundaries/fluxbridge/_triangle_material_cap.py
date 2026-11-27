"""Support-anchored material flux on exterior triangle caps.

The edge primitive evolves dimensionless half-chord moments in ascending
order near the foot and in descending order near a support crossing. All
material degrees consume these same geometric moments. The only Taylor
coefficients are exact compiler constants for the analytic radial flux.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb

from ..edge.kernels import KERNELS
from ._device_fields import lattice


@lru_cache(None)
def _coefficients(kernel, degree, terms):
    """Coefficients of H_j(v), where v=1-r² and H_j(0)=0."""
    shape = KERNELS[kernel].blocks[0].coeffs
    leading = {'cubic': 3, 'w2': 4, 'w4': 6, 'w6': 8}[kernel]
    current = [F(0)] * (degree + 1)
    radial = [F(1)] * len(shape)
    result = []
    for n in range(leading + terms):
        weight = sum(c*x for c,x in zip(shape,radial))
        current = [
            x + (j*x + (j*current[j-1] if j else weight)) / (2*(n+1))
            for j,x in enumerate(current)
        ]
        if n >= leading:
            result.append(tuple(current))
        radial = [x*(F(n)-F(i,2))/(n+1) for i,x in enumerate(radial)]
    return leading+1, tuple(result)


@lru_cache(None)
def _orders(kernel, degree, precision):
    start, leading = _coefficients(kernel,degree,degree+1)
    radial = KERNELS[kernel].blocks[0].coeffs
    envelopes = []
    for i,c in enumerate(radial):
        for n in range(start-1):
            c *= (n-F(i,2))/(n+1)
        envelopes.append(abs(c))
    # Once n reaches the kernel's support order, every monomial series
    # coefficient decreases in absolute value. Majorize H_j[n] jointly by
    # A*binomial(n+degree+1,degree+1), where A bounds |W[n]|.
    envelope = sum(envelopes)
    eps=F(1,2**(27 if precision=='float32' else 52))
    result=[]
    limits=(F(7,16),F(3,8),*(F(1,2**binary) for binary in range(2,9)))
    for limit in limits:
        last=start+degree
        while True:
            ratio=(1+F(degree+1,last+2))*limit
            bound=envelope*comb(last+degree+2,degree+1)/(1-ratio)
            if all(bound*limit**(last+1-start-j)<=leading[j][j]*eps
                   for j in range(degree+1)):
                break
            last+=1
        result.append((float(limit),last))
    return tuple(result)



@lru_cache(None)
def series(precision,kernel,degree,device):
    """Typed immutable radial and complete-chord compiler coefficients."""
    import warp as wp
    from ._static_array import static_array
    last = _orders(kernel,degree,precision)[0][1]
    start, _ = _coefficients(kernel,degree,0)
    start, rows = _coefficients(kernel,degree,last-start+1)
    even = range(0,degree+1,2)
    beta = {m:F(1,m+1) for m in even}
    for m in even:
        for n in range(1,start):
            beta[m] *= F(2*n,2*n+m+1)
    data = []
    for n,row in enumerate(rows,start):
        for m in even:
            beta[m] *= F(2*n,2*n+m+1)
        complete = tuple(float(value*beta[m]) for value in row for m in even)
        data.append(tuple(map(float,row)) + complete)
    return static_array(tuple(data), dtype=getattr(wp,precision), device=device)


def device_series(precision,kernel,degree,device,active):
    if active:return series(precision,kernel,degree,str(device))
    import warp as wp
    return wp.empty((0,0),dtype=getattr(wp,precision),device=device)


def source(precision, kernel, degree, output):
    # H_j(v) = r^-2 integral_r^1 (s/r-1)^j s W_pi(s) ds.
    # Each H_j starts at v^(leading+1+j). The high chart starts beyond
    # 1/sqrt(2); its seed error contracts with each descending order.
    orders = _orders(kernel,degree,precision)
    start, _ = _coefficients(kernel,degree,0)
    schedule = str(orders[0][1])
    for deficit,last in orders[1:]:
        schedule=f'(v<=T({deficit!r})?{last}:{schedule})'
    # A normalized seed error decays as L^k up to a polynomial factor.
    # Supported chart bands guarantee a minimum logarithmic contraction.
    width = 38 if precision=='float32' else 68
    warmup = str(width)
    for binary in range(2,8):
        warmup=f'(L<=T({2.**-binary!r})?{(width+binary-1)//binary}:{warmup})'
    names = [(j,m) for j in range(degree+1) for m in range(degree+1)]
    totals = ''.join(f'T J{j}_{m}=T(0);\n' for j,m in names)
    interfaces = ''.join(f'T g{m}=power(u,{m+1}),diff{m}=(u-l)*('+
                        '+'.join(f'power(u,{m-i})*power(l,{i})' for i in range(m+1))+');\n'
                        for m in range(degree+1))
    low = ''.join(f'T I{m}=diff{m}/T({m+1});\n' for m in range(degree+1))
    low += f'''
    T lp=T(1),delta=T(0),Bpow=T(1);
#pragma unroll 1
    for(int n=1;n<=last;++n){{
        delta=FMA(R,delta,(l-u)*(l+u)*lp);lp*=L;
'''
    for m in range(degree+1):
        low += f'I{m}=FMA(T(2*n)*cut2,I{m},FMA(diff{m},lp,g{m}*delta)*Bpow*cut2)/T(2*n+{m+1});\n'
    low += 'Bpow*=cut2;\n'
    high = ''.join(f'T K{m}=T(0);\n' for m in range(degree+1))
    high += f'''
    T loss=(u-l)*(u+l)/L,scale=cut2*L;
    int seed=wp::max(last,{start}+{warmup});
#pragma unroll 1
    for(int n=seed;n>={start};--n){{
        T missing=u==T(1)?T(1):one_minus_power(loss,n+1);
'''
    for m in range(degree+1):
        high += f'K{m}=FMA(T(2*n+{m+3})*L,K{m},FMA(g{m},missing,-diff{m}))/T(2*n+2);\n'
    complete = f'T Bpower=power(cut2,{start});\n'
    complete+=f'for(int n=last;n>={start};--n){{\n'
    for k,(j,m) in enumerate((pair for pair in names if pair[1]%2==0),degree+1):
        complete+=f'J{j}_{m}=FMA(cut2,J{j}_{m},coefficient_at(n,{k}));\n'
    complete+='}\n'
    complete+=''.join(f'J{j}_{m}*=Bpower;\n' for j,m in names if m%2==0)
    radial_coefficients=f"""
    auto coefficient_at=[&](int n,int column)->T {{
        return ((const T*)((const char*)series.data+(n-{start})*series.strides[0]))[column];
    }};
    """
    low += f'if(n>={start}){{\n'
    high += 'if(n<=last){\n'
    for j,m in names:
        low += f'J{j}_{m}=FMA(coefficient_at(n,{j}),I{m},J{j}_{m});\n'
        high += f'J{j}_{m}=FMA(scale,J{j}_{m},coefficient_at(n,{j})*K{m});\n'
    low += '}\n}\n'
    high += '}\n}\n'
    high += f'T factor=L*power(scale,{start});\n'
    high += ''.join(f'J{j}_{m}*=factor;\n' for j,m in names)

    # For each degree-j coefficient in the ray parameter, multiply the
    # affine edge barycentrics. Its polynomial in the half-chord coordinate
    # has degree at most the requested Bernstein degree.
    contract = ''
    for slot,alpha in enumerate(lattice(degree)):
        axes = [i for i,n in enumerate(alpha) for _ in range(n)]
        multiplier = comb(degree,alpha[0])*comb(degree-alpha[0],alpha[1])
        contract += '{\n'
        for j in range(degree+1):
            for m in range(degree+1):
                terms_jm=[]
                for slope in range(1<<degree):
                    if slope.bit_count()!=m:
                        continue
                    for ray in range(1<<degree):
                        if ray.bit_count()!=j:
                            continue
                        terms_jm.append('*'.join(
                            f'S[{axis}]' if slope&(1<<index) else
                            (f'D[{axis}]' if ray&(1<<index) else f'C[{axis}]')
                            for index,axis in enumerate(axes)))
                # Terms differing only by permutations of identical factors
                # are combined symbolically before native-code generation.
                coefficients_jm=Counter('*'.join(sorted(t.split('*'))) for t in terms_jm)
                expression='+'.join(
                    (f'T({count})*' if count!=1 else '')+(term or 'T(1)')
                    for term,count in coefficients_jm.items())
                if expression:
                    contract += f'T p{j}_{m}={expression};\n'
        if degree:
            contraction='+'.join(f'p{j}_{m}*J{j}_{m}' for j,m in names)
        else:
            contraction='J0_0'
        contract += f'result[{slot}]=FMA(scale*T({multiplier}),{contraction},result[{slot}]);\n}}\n'
    return r'''
{
bool inside=true;
T nearest=T(INFINITY);
for(int i=0;i<3;++i){
    int j=(i+1)%3;T x=px(i),y=py(i),dx=px(j)-x,dy=py(j)-y;
    inside=inside&&orientation*FMA(dy,x,-dx*y)>=T(0);
    T v=wp::clamp(-FMA(dx,x,dy*y)/FMA(dx,dx,dy*dy),T(0),T(1));
    T fx=FMA(v,dx,x),fy=FMA(v,dy,y);nearest=wp::min(nearest,FMA(fx,fx,fy*fy));
}
if(!inside&&nearest>=T(.5625)){
    wp::vec_t<NM,T> result(T(0));
    RADIAL_COEFFICIENTS
    auto one_minus_power=[](T loss,int n){
        T sum=T(0);
        while(n){if(n&1)sum=FMA(T(1)-sum,loss,sum);loss*=T(2)-loss;n>>=1;}
        return sum;
    };
    if(nearest<T(1)){
#pragma unroll 1
    for(int a0=0;a0<3;++a0){
        int a1=(a0+1)%3;T x=px(a0),y=py(a0),dx=px(a1)-x,dy=py(a1)-y;
        T length=wp::sqrt(FMA(dx,dx,dy*dy)),tx=dx/length,ty=dy/length;
        T height=FMA(ty,x,-tx*y),distance=wp::abs(height);
        if(distance>=T(1)||height==T(0))continue;
        T cut2=(T(1)-distance)*(T(1)+distance),cut=wp::sqrt(cut2);
        T start=FMA(tx,x,ty*y),end=FMA(tx,px(a1),ty*py(a1));
        T lower=wp::max(-cut,start),upper=wp::min(cut,end);
        if(lower>=upper)continue;
        bool full=lower==-cut&&upper==cut;
#pragma unroll 1
        for(int side=0;side<(full?1:2);++side){
            T lo=side?wp::max(lower,T(0)):-wp::min(upper,T(0));
            T hi=side?upper:-lower;
            if(hi<=lo)continue;
            lo/=cut;hi/=cut;
            wp::vec_t<3,T> C(T(0)),S(T(0)),D(T(0));
            C[a1]=-start/length;C[a0]=T(1)-C[a1];
            S[a1]=(side?cut:-cut)/length;S[a0]=-S[a1];
            for(int i=0;i<3;++i)D[i]=C[i]-query(i);
#pragma unroll 1
            for(int chart=0;chart<(full?1:2);++chart){
                constexpr T split=T(.7071067811865475244);
                T l=chart?wp::max(lo,split):lo,u=(chart||full)?hi:wp::min(hi,split);
                if(u<=l)continue;
                T L=(T(1)-l)*(T(1)+l),R=(T(1)-u)*(T(1)+u);
                T v=wp::min(T(.4375),cut2*L);
                int last=ORDER;
                TOTALS
                INTERFACES
                if(full){COMPLETE}else if(chart){HIGH}else{LOW}
                T scale=-orientation*height*cut/T(PI)*(full?T(2):T(1));
                CONTRACT
            }
        }
    }
    }
    OUTPUT
}
}
'''.replace('RADIAL_COEFFICIENTS',radial_coefficients).replace('ORDER',schedule).replace('TOTALS',totals).replace('INTERFACES',interfaces).replace(
        'COMPLETE',complete).replace('HIGH',high).replace('LOW',low).replace('CONTRACT',contract).replace('OUTPUT',output)
