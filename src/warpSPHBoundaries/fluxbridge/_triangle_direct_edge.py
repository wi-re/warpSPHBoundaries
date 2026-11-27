"""Finite factored edge primitives and a bounded elementary log remainder.

No numeric inputs are processed in Python. The returned source computes scalar
coefficients from the current compact kernel; no coefficient arrays or tables.
"""


def collected_source(precision, kernel_power=1, *, regular_flux=False):
    source=r'''
auto beta_fraction=[&](T a,T b,T z){
    // Stieltjes fraction for 2F1(1,a;a+b;z). This is one bounded
    // elementary-function evaluation per endpoint, outside polynomial loops.
    T denominator=T(1);
    for(int i=@DEPTH@;i>=1;--i){int n=(i+1)/2;T c;
        if(i==1)c=a/(a+b);
        else if(i%2)c=(a+T(n-1))*(a+b+T(n-2))/((a+b+T(2*n-3))*(a+b+T(2*n-2)));
        else c=T(n)*(b+T(n-1))/((a+b+T(2*n-2))*(a+b+T(2*n-1)));
        denominator=fma(-c,z/denominator,T(1));
    }return T(1)/denominator;
};
auto collected=[&](T s,T c2,int profile){
    // 0: W; 1: W'/r; 2: -tail; 3: -tail/r^2.
    int kmax=M+(profile>=2?1:(profile==1?-1:0));
    int degree=profile>=2?4:(profile==1?2:3),offset=profile==3?-2:0;
    T u=fma(s,s,c2),r=wp::sqrt(u),z=T(1)-r;
    if(r==T(0))return T(0);
    // High angular powers amplify error from squaring s/sqrt(u). Compute
    // the smaller ratio directly and its complement on the other half.
    T v=s*s<=c2?(s*s)/u:T(1)-c2/u;
    T t=(s<T(0)?T(-1):T(1))*wp::sqrt(v);
    T complete=T(0);
    if(profile>=2)for(int n=0;n<4;++n){T beta=T(1)/T(n+2);for(int j=1;j<=M;++j)beta*=T(j)/T(n+j+2);complete=fma(radial[n],beta,complete);}
    auto kernel_coefficient=[&](int n){T value=T(0);for(int j=0;j<4;++j){int p=n-j;value=fma(radial[j],T(p%2?-1:1)*T(choose(M,p)),value);}return value;};
    auto qcoefficient=[&](int j){
        if(profile==0)return radial[j];
        if(profile==1){if(j==0)return T(2)*radial[2]-T(M+1)*radial[1];if(j==1)return T(3)*radial[3]-T(M+2)*radial[2];return -T(M+3)*radial[3];}
        T value=T(0);
        for(int n=wp::max(0,j-1);n<4;++n){T beta=T(1)/T(n+2);for(int k=1;k<=M;++k)beta*=T(k)/T(n+k+2);value=fma(radial[n],beta,value);}
        return -T(choose(M+j,j))*value;
    };
    auto profile_coefficient=[&](int n){
        if(profile==0)return kernel_coefficient(n);
        if(profile==1)return T(n+2)*kernel_coefficient(n+2);
        if(profile==2)return n>=2?kernel_coefficient(n-2)/T(n):T(0);
        return kernel_coefficient(n)/T(n+2);
    };
    if(c2==T(0)&&profile==3){
        // On either side of the foot, a finite primitive is tail(r)/r plus
        // the primitive of W. Its omitted constant is constant on that side.
        // This is the exact c->0 limit of endpoint *differences*, avoiding
        // both 0*log(0) and an infinite atan constant when c^2 underflows.
        T full=T(0),tail=T(0),polynomial=T(0);
        for(int j=0;j<4;++j){T beta=T(1)/T(j+1);for(int k=1;k<=M;++k)beta*=T(k)/T(j+k+1);
            T term=radial[j]*beta,p=T(0);
            for(int l=j;l>=0;--l)p=fma(p,r,T(choose(M+l,l)));
            full+=term;tail=fma(term,p,tail);
        }
        for(int j=4;j>=0;--j)polynomial=fma(polynomial,r,qcoefficient(j));
        return (s<T(0)?T(-1):T(1))*(full-powi(z,M+1)*(tail+polynomial/r));
    }
    if(c2==T(0)){
        T full=T(0),tail=T(0);
        for(int j=0;j<=degree;++j){T beta=T(1)/T(j+1);for(int k=1;k<=kmax;++k)beta*=T(k)/T(j+k+1);
            T term=qcoefficient(j)*beta,polynomial=T(0);
            for(int l=j;l>=0;--l)polynomial=fma(polynomial,r,T(choose(kmax+l,l)));
            full+=term;tail=fma(term,polynomial,tail);
        }
        return (s<T(0)?T(-1):T(1))*(full-powi(z,kmax+1)*tail);
    }
    T result=T(0),error=T(0);
    // Factored low angular powers. A three-scalar recurrence follows from
    // the Gauss ODE for r^j(1-r)^kmax; no derivative/coefficient vector exists.
    if(z!=T(0))for(int j=0;j<=degree;++j){T qj=qcoefficient(j);if(qj==T(0))continue;int exponent=j+offset;
        T vm=T(0),v0=T(1),v1=(T(kmax)*r-T(exponent)*z)/T(3),angular=t;
        T cc=T(.5)-T(exponent),bb=T(kmax+exponent)-T(1.5),c0=T(exponent*(exponent+1))/T(4),dd=T((kmax+exponent)*(kmax+exponent-1))/T(4);
        T rpower=powi(r,exponent>=0?exponent+1:0);if(exponent<0)rpower=T(1)/powi(r,-exponent-1);
        for(int k=0;k<kmax;++k){T value=k==0?T(1):v1;
            if(k>=2){int n=k-2;
                T A=T(2*n)+cc-(T(3*n)-bb)*u;
                T B=T(n*(n-1))*(T(1)-T(3)*u)+T(n)*(cc+T(2)*bb*u)+c0-dd*u;
                T L=-T(n*(n-1)*(n-2))+T(n*(n-1))*bb-T(n)*dd;
                value=fma(T(2)*A/(T(2*n+5)*(T(1)+r)),v1,-T(4)*z*B/(T((2*n+5)*(2*n+3))*(T(1)+r))*v0);
                value=fma(T(8)*z*z*u*L/(T((2*n+5)*(2*n+3)*(2*n+1))*(T(1)+r)),vm,value);
                vm=v0;v0=v1;v1=value;
            }
            add(qj*rpower*powi(z,kmax-k)*value*angular,result,error);angular*=v;
        }
    }
    // Evaluate the finite log correction in 1-v=c^2/r^2. Expanding in v
    // subtracts large alternating terms when the endpoint is far from the
    // perpendicular foot. The exact reversed coefficients obey this short
    // scalar recurrence, independent of the kernel's physical inputs:
    // b_0=-1/(2m-1), b_j=-2j b_{j-1}/(2m-2j-1).
    T log_coefficient=T(0),log_error=T(0);
    int maximum=M+3+(profile==2?2:(profile==1?-2:0));
    for(int n=1;n<=maximum;n+=2){T coefficient=profile_coefficient(n);if(coefficient==T(0))continue;int p=(n+1)/2;
        T cn=T(choose(2*p,p))/powi(T(4),p);coefficient*=cn;
        add(coefficient*powi(c2,p),log_coefficient,log_error);
        T b=-T(1)/T(2*kmax-1),polynomial=b;
        for(int j=1;j<p;++j){b*=-T(2*j)/T(2*kmax-2*j-1);polynomial=fma(polynomial,c2/u,b);}
        add(coefficient*powi(u,p)*t*powi(v,kmax)*polynomial,result,error);
    }
    T angular=t*powi(v,kmax),log_remainder;
    if(v<=T(@FRACTION_LIMIT@))log_remainder=angular/T(2*kmax+1)*beta_fraction(T(kmax)+T(.5),T(1),v);
    else {T polynomial=T(0);for(int k=kmax-1;k>=0;--k)polynomial=fma(polynomial,v,T(1)/T(2*k+1));log_remainder=(s<T(0)?T(-1):T(1))*wp::log((r+wp::abs(s))/wp::sqrt(c2))-t*polynomial;}
    add((log_coefficient+log_error)*log_remainder,result,error);
    if(profile==3){
        T hk=T(1);for(int k=1;k<=kmax;++k)hk*=T(2*k)/T(2*k+1);
        if(v<=T(@FRACTION_LIMIT@))add(-complete/r*angular*hk*beta_fraction(T(kmax+1),T(.5),v),result,error);
        else {T sum=T(0),coefficient=T(1),power=T(1);for(int k=0;k<kmax;++k){sum=fma(coefficient,power,sum);coefficient*=T(2*k+2)/T(2*k+3);power*=v;}
            add(-complete*(wp::atan2(s,wp::sqrt(c2))/wp::sqrt(c2)-t/r*sum),result,error);
        }
    }
    return result+error;
};
'''
    # The regular area flux permits an earlier elementary-function chart.
    # Derivative profiles retain the conservative chart: their coefficients
    # amplify cancellation, especially after physical h^-2 scaling.
    limit = '.64' if precision == 'float32' else '.5'
    depth = '16' if precision == 'float32' else '20'
    if kernel_power == 5 or not regular_flux:
        limit = '.9025'
        depth = '32' if precision == 'float32' else '64'
    source = source.replace('@DEPTH@', depth).replace('@FRACTION_LIMIT@', limit)
    if kernel_power == 1 and not regular_flux:
        # Shorten only where the same fraction converges to roundoff sooner.
        # Keep its long endpoint chart near z=1; no numerical profile or
        # precision conversion is introduced.
        depth = '(z<=T(.5)?12:(z<=T(.75)?20:32))' if precision == 'float32' else '(z<=T(.5)?20:(z<=T(.75)?36:64))'
        source = source.replace('for(int i='+('32' if precision=='float32' else '64')+';i>=1;',
                                'for(int i='+depth+';i>=1;')
    if regular_flux:
        if kernel_power != 1:
            raise ValueError('regular area flux requires the original kernel')
        # The scalar Green flux is complete*atan(s/c)/c + collected(profile=3).
        # Cancel its equal and opposite atan term algebraically. The remainder
        # is a finite polynomial for every angular coordinate, so this also
        # removes the second continued fraction at each endpoint.
        begin = source.index('    if(profile==3){\n        T hk=')
        end = source.index('    return result+error;', begin)
        source = source[:begin] + r'''
    if(profile==3){
        T sum=T(0),coefficient=T(1),power=T(1);
        for(int k=0;k<kmax;++k){sum=fma(coefficient,power,sum);coefficient*=T(2*k+2)/T(2*k+3);power*=v;}
        add(complete*t/r*sum,result,error);
    }
''' + source[end:]
        source = source.replace('*(full-powi(z,M+1)*(tail+polynomial/r));',
                                '*(full-powi(z,M+1)*(tail+polynomial/r))-complete/s;')
    if precision == 'float32' and kernel_power == 1:
        # Align the adaptive fraction's 32/20/12 reverse steps in fixed
        # stages. The same coefficient/denominator recurrence executes in
        # the same order, while its integer indices can fold to constants.
        if regular_flux:
            source = source.replace('    for(int i=16;i>=1;', '    \n#pragma unroll\n    for(int i=16;i>=1;')
        else:
            begin = source.index('    for(int i=(z<=T(.5)?12:(z<=T(.75)?20:32));i>=1;--i){')
            end = source.index('    }return T(1)/denominator;', begin)
            body = source[source.index('{', begin)+1:end]
            source = source[:begin] + '    auto beta_step=[&](int i){' + body + r'''    };
    if(!(z<=T(.75))){
#pragma unroll
        for(int i=32;i>=21;--i)beta_step(i);
    }
    if(!(z<=T(.5))){
#pragma unroll
        for(int i=20;i>=13;--i)beta_step(i);
    }
#pragma unroll
    for(int i=12;i>=1;--i)beta_step(i);
    return T(1)/denominator;
''' + source[end+len('    }return T(1)/denominator;'):]
        # Finite analytic recurrences have tiny compile-time bounds. Expose
        # their indices so constant divisions and powers can fold away.
        source = source.replace('if(z!=T(0))for(int j=0;j<=degree;++j)', 'if(z!=T(0))\n#pragma unroll\nfor(int j=0;j<=degree;++j)')
        source = source.replace('for(int k=0;k<kmax;++k)', '\n#pragma unroll\nfor(int k=0;k<kmax;++k)')
        source = source.replace('for(int n=1;n<=maximum;n+=2)', '\n#pragma unroll\nfor(int n=1;n<=maximum;n+=2)')
    if kernel_power == 1:
        if regular_flux:
            return source
        source+=r'''
// Exact support-anchored primitive for W and W'/r. Euler's substitution
// u=r-s turns the compact polynomial into a rational polynomial. One fraction
// supplies its highest monomial integral; a stable finite downward recurrence
// contracts all remaining powers. No endpoint-sized constants are subtracted.
auto compact_tail=[&](T s,T c2,int profile){
    int K=M-(profile==1?1:0);
    T r=wp::sqrt(fma(s,s,c2));if(r>=T(1))return T(0);
    T cut=wp::sqrt(T(1)-c2),u0=c2/(T(1)+cut),kappa=u0/(T(2)*cut);
    T x=(T(1)-r)*(T(1)+(T(1)+r)/(cut+s))/(r+s),y=x/(T(1)+x);
    auto qcoef=[&](int j){
        if(profile==0)return radial[j];
        if(j==0)return T(2)*radial[2]-T(M+1)*radial[1];
        if(j==1)return T(3)*radial[3]-T(M+2)*radial[2];
        return -T(M+3)*radial[3];
    };
    // Coefficients of A sum_j 2^(d-j) q_j A^j (1+x)^(d-j),
    // A=2+2u0*x+u0*x^2. These nine live scalars are immediately consumed.
    T q0=qcoef(0),q1=qcoef(1),q2=qcoef(2),q3=profile==0?qcoef(3):T(0),u=u0,u2=u*u,u3=u2*u;
    int degree=q3!=T(0)?3:(q2!=T(0)?2:(q1!=T(0)?1:0)),P=K+degree+2,last=2*K+2*degree+2;
    T b0=T(0),b1=T(0),b2=T(0),b3=T(0),b4=T(0),b5=T(0),b6=T(0),b7=T(0),b8=T(0);
    if(degree==3){
        b0=T(16)*(q0+q1+q2+q3);
        b1=T(16)*fma(u,q0+T(2)*q1+T(3)*q2+T(4)*q3,T(3)*q0+T(2)*q1+q2);
        b2=fma(u,fma(u,T(16)*q1+T(48)*q2+T(96)*q3,T(56)*q0+T(80)*q1+T(72)*q2+T(32)*q3),T(48)*q0+T(16)*q1);
        b3=fma(u,fma(u,fma(u,T(16)*q2+T(64)*q3,T(48)*q1+T(96)*q2+T(96)*q3),T(72)*q0+T(64)*q1+T(24)*q2),T(16)*q0);
        b4=u*fma(u,fma(u,fma(u,T(16)*q3,T(40)*q2+T(96)*q3),T(52)*q1+T(60)*q2+T(24)*q3),T(40)*q0+T(16)*q1);
        b5=u*fma(u,fma(u,fma(u,T(32)*q3,T(36)*q2+T(48)*q3),T(24)*q1+T(12)*q2),T(8)*q0);
        b6=u2*fma(u,fma(u,T(24)*q3,T(14)*q2+T(8)*q3),T(4)*q1);
        b7=u3*fma(T(8)*u,q3,T(2)*q2);b8=u3*u*q3;
    }else if(degree==2){
        b0=T(8)*(q0+q1+q2);
        b1=T(8)*fma(u,q0+T(2)*q1+T(3)*q2,T(2)*q0+q1);
        b2=fma(u,fma(u,T(8)*q1+T(24)*q2,T(20)*q0+T(24)*q1+T(12)*q2),T(8)*q0);
        b3=u*fma(u,fma(u,T(8)*q2,T(16)*q1+T(24)*q2),T(16)*q0+T(8)*q1);
        b4=u*fma(u,fma(u,T(12)*q2,T(10)*q1+T(6)*q2),T(4)*q0);
        b5=u2*fma(T(6)*u,q2,T(2)*q1);b6=u3*q2;
    }else if(degree==1){
        b0=T(4)*(q0+q1);b1=T(4)*fma(u,q0+T(2)*q1,q0);
        b2=u*fma(T(4)*u,q1,T(6)*q0+T(4)*q1);
        b3=u*fma(T(4)*u,q1,T(2)*q0);b4=u2*q1;
    }else {b0=T(2)*q0;b1=T(2)*u*q0;b2=u*q0;}
    auto bvalue=[&](int j){return j==0?b0:(j==1?b1:(j==2?b2:(j==3?b3:(j==4?b4:(j==5?b5:(j==6?b6:(j==7?b7:b8)))))));};
    T base=T(1)/powi(T(1)+x,P-1),moment=base/(T(1)+x)/T(last+1)*beta_fraction(T(P),T(last+2-P),y),sum=T(0);
    auto binomial=[&](int p){p=wp::min(p,K-p);return p==0?T(1):(p==1?T(K):(p==2?T(K*(K-1)/2):(p==3?T(K*(K-1)*(K-2)/6):T(K*(K-1)*(K-2)*(K-3)/24))));};
#pragma unroll 1
    for(int n=last;n>=K;--n){int k=n-K;T coefficient=T(0),power_value=powi(-kappa,wp::max(0,k-8));
#pragma unroll
        for(int j=8;j>=0;--j){int power=k-j;if(power>=0&&power<=K){coefficient=fma(bvalue(j)*binomial(power),power_value,coefficient);power_value*=-kappa;}}
        sum=fma(sum,x,coefficient*moment);
        moment=fma(-T(n+1-P)*x,moment,base)/T(n);
    }
    return powi(cut,K)*powi(x,K+1)/powi(T(2),degree+1)*sum;
};
auto inner_c2=[&](T lower,T upper,T c2){
    T l=wp::sqrt(fma(lower,lower,c2)),r0=wp::sqrt(fma(upper,upper,c2));
    T ua=c2/(r0+upper),ub=c2/(l+lower),delta=(upper-lower)*(ua+ub)/(r0+l),X=delta/ua;
    T r1=delta,r2=T(.5)*delta*X,Q0=T(1)-r0,Q1=(T(1)-ua)*X,Q2=-r2;
    T b0=powi(Q0, 3)*r0;
T b1=powi(Q0, 2)*(Q0*r1 + 3*Q1*r0);
T b2=Q0*(powi(Q0, 2)*r2 + 3*Q0*Q1*r1 + 3*Q0*Q2*r0 + 3*powi(Q1, 2)*r0);
T b3=3*powi(Q0, 2)*Q1*r2 + 3*powi(Q0, 2)*Q2*r1 + 3*Q0*powi(Q1, 2)*r1 + 6*Q0*Q1*Q2*r0 + powi(Q1, 3)*r0;
T b4=3*powi(Q0, 2)*Q2*r2 + 3*Q0*powi(Q1, 2)*r2 + 6*Q0*Q1*Q2*r1 + 3*Q0*powi(Q2, 2)*r0 + powi(Q1, 3)*r1 + 3*powi(Q1, 2)*Q2*r0;
T b5=6*Q0*Q1*Q2*r2 + 3*Q0*powi(Q2, 2)*r1 + powi(Q1, 3)*r2 + 3*powi(Q1, 2)*Q2*r1 + 3*Q1*powi(Q2, 2)*r0;
T b6=Q2*(3*Q0*Q2*r2 + 3*powi(Q1, 2)*r2 + 3*Q1*Q2*r1 + powi(Q2, 2)*r0);
T b7=powi(Q2, 2)*(3*Q1*r2 + Q2*r1);
T b8=powi(Q2, 3)*r2;
    auto bv=[&](int i){return i==0?b0:(i==1?b1:(i==2?b2:(i==3?b3:(i==4?b4:(i==5?b5:(i==6?b6:(i==7?b7:b8)))))));};
    T base=T(1)/powi(T(1)+X,4),moment=base/(T(1)+X)/T(9)*beta_fraction(T(5),T(5),X/(T(1)+X)),sum=T(0),error=T(0);
    for(int n=8;n>=0;--n){add(bv(n)*moment,sum,error);if(n)moment=fma(-T(n-4)*X,moment,base)/T(n);}
    return -T(5)*radial[1]*X*(sum+error);
};
auto collected_interval=[&](T lower,T upper,T c2,int profile){
    T distance=wp::sqrt(c2);
    // For W the support-anchored primitive is regular at c2=0. Use it for
    // clipped collinear edges near support, where differencing two completed
    // primitives loses the small gradient used to determine wall direction.
    if(profile==0||(profile==1&&c2>T(0))){
        if(lower>=T(0)&&fma(lower,lower,c2)>=T(.25))return compact_tail(lower,c2,profile)-compact_tail(upper,c2,profile);
        if(upper<=T(0)&&fma(upper,upper,c2)>=T(.25))return compact_tail(-upper,c2,profile)-compact_tail(-lower,c2,profile);
    }
    if(sizeof(T)==4&&M==4&&profile==1&&c2>T(0)&&radial[2]==T(0)&&radial[3]==T(0)){
        T a=lower,b=upper;if(upper<=T(0)){a=-upper;b=-lower;}
        if(a>=T(0)){
            T ra=wp::sqrt(fma(a,a,c2)),rb=wp::sqrt(fma(b,b,c2));
            T ua=c2/(ra+a),ub=c2/(rb+b);
            if(rb<=T(.5)&&(ua-ub)<=ub)return inner_c2(a,b,c2);
        }
    }
    return collected(upper,c2,profile)-collected(lower,c2,profile);
};
'''
        return source
    if kernel_power != 5:
        raise ValueError('only the kernel and its fifth power are implemented')
    # Positive multinomial contraction of the live cubic. Nothing is expanded
    # or retained between interactions; the corrected complementary-variable
    # log polynomial above is essential at this higher degree.
    qpower=r'''
auto qpower=[&](int n){T value=T(0);
    for(int j=0;j<=5;++j)for(int k=0;k<=5-j;++k){int i=n-3*j-2*k,l=5-i-j-k;
        if(i<0||l<0)continue;
        T coefficient=T(choose(5,j))*T(choose(5-j,k))*T(choose(5-j-k,i));
        value=fma(coefficient*powi(radial[3],j)*powi(radial[2],k)*powi(radial[1],i),powi(radial[0],l),value);
    }return value;
};
'''
    source=qpower+source
    source=source.replace('degree=profile>=2?4:(profile==1?2:3)', 'degree=15')
    begin=source.index('    auto kernel_coefficient=')
    end=source.index('    auto qcoefficient=',begin)
    source=source[:begin]+r'''
        // Exact finite kernel-coefficient algebra, not wider physical arithmetic.
        // Divide each product before multiplying to keep all three supported
        // polynomials within int64, including the degree-55 W6 fifth power.
        using I=wp::int64;I scale=M==30?3:1;
        I p0=I(radial[0]*T(scale)+T(.5)),p1=I(radial[1]*T(scale)+T(.5));
        I p2=I(radial[2]*T(scale)+T(.5)),p3=I(radial[3]*T(scale)+T(.5));
        I a1=p1-p0,a2=p2-p1,a3=p3-p2,a4=-p3;
        I b0=5*p1-M*p0,b1=10*p2-(M+5)*p1,b2=15*p3-(M+10)*p2,b3=-(M+15)*p3;
        I coefficient_value=p0*p0*p0*p0*p0,coefficient_value1=0,coefficient_value2=0,coefficient_value3=0;
    int generated=0;
    auto kernel_coefficient=[&](int n){
        for(int j=generated+1;j<=n;++j){I den=I(j)*p0,quotient=0,remainder=0;
            auto term=[&](I x,I factor){quotient+=(x/den)*factor;remainder+=(x%den)*factor;};
            term(coefficient_value,b0-I(j-1)*a1);term(coefficient_value1,b1-I(j-2)*a2);term(coefficient_value2,b2-I(j-3)*a3);term(coefficient_value3,b3-I(j-4)*a4);
            I next=quotient+remainder/den;coefficient_value3=coefficient_value2;coefficient_value2=coefficient_value1;coefficient_value1=coefficient_value;coefficient_value=next;
        }
        generated=n;return T(coefficient_value)/powi(T(scale),5);
    };
'''+source[end:]

    source=source.replace('if(profile==0)return radial[j];', 'if(profile==0)return qpower(j);')
    # Do not round 1-c^2/r^2 before each high angular multiplication.
    source=source.replace('angular*=v;', 'angular=v>T(.5)?fma(-c2/u,angular,angular):angular*v;')
    source=source.replace('T complete=T(0);', 'auto zpower=[&](int n){T p=T(1);for(int k=0;k<n;++k)p=fma(-r,p,p);return p;};\n    T complete=T(0);')
    source=source.replace('powi(z,kmax+1)', 'zpower(kmax+1)').replace('powi(z,kmax-k)', 'zpower(kmax-k)')
    return source.replace('int maximum=M+3+', 'int maximum=M+15+')


def cartesian_gradient_source():
    """Exact Cartesian gradient line integral for bounded Euler intervals.

    All coefficients are formed from the live edge/kernel in selected precision.
    An optional midpoint divides an exact integral into two exact intervals;
    there are no samples, quadrature weights, numeric tables or saved moments.
    """
    return r'''
// Exact Euler rational parameterization from the two endpoint radii and
// their Cartesian separation. Integrate x F and y F together, without a
// rounded unit tangent/perpendicular frame or a difference of W endpoints.
auto cartesian_interval=[&](T x0,T y0,T x1,T y1,T L,T ra,T rb){
    if(ra<rb){T t=x0;x0=x1;x1=t;t=y0;y0=y1;y1=t;t=ra;ra=rb;rb=t;}
    T X=T(2)*L/(ra+rb-L),delta=L-(rb-ra);
    T R0=rb,R1=delta,R2=T(.5)*delta*X;
    T Q0=T(1)-rb,Q1=X-delta,Q2=-R2;
    T q0=derivative_profile[0],q1=derivative_profile[1],q2=derivative_profile[2];
    struct ConstantProfile{enum{degree=0,reference=0};};
    struct LinearProfile{enum{degree=1,reference=0};};
    struct QuadraticProfile{enum{degree=2,reference=0};};
    struct ReferenceProfile{enum{degree=2,reference=1};};
    auto evaluate=[&](auto profile){
    constexpr int degree=decltype(profile)::degree,K=M-1,D=decltype(profile)::reference?((K+degree>8)?K+degree:8):K+degree,N=2*D+4,P=D+3;
    T b0,b1,b2,b3=T(0),b4=T(0),b5=T(0),b6=T(0);
    if(degree==0){b0=q0*R0;b1=q0*R1;b2=q0*R2;}
    else if(degree==1){
        b0=R0*fma(q1,R0,q0);b1=fma(X*q0,R0,fma(q0,R1,T(2)*q1*R0*R1));
        b2=fma(X*q0,R1,fma(q0,R2,q1*fma(T(2)*R0,R2,R1*R1)));
        b3=R2*fma(X,q0,T(2)*q1*R1);b4=q1*R2*R2;
    }else{
        b0=R0*(q0+q1*R0+q2*R0*R0);
        b1=T(2)*X*q0*R0+X*q1*R0*R0+q0*R1+T(2)*q1*R0*R1+T(3)*q2*R0*R0*R1;
        b2=X*X*q0*R0+T(2)*X*q0*R1+T(2)*X*q1*R0*R1+q0*R2+T(2)*q1*R0*R2+q1*R1*R1+T(3)*q2*R0*R0*R2+T(3)*q2*R0*R1*R1;
        b3=X*X*q0*R1+T(2)*X*q0*R2+T(2)*X*q1*R0*R2+X*q1*R1*R1+T(2)*q1*R1*R2+T(6)*q2*R0*R1*R2+q2*R1*R1*R1;
        b4=R2*(X*X*q0+T(2)*X*q1*R1+q1*R2+T(3)*q2*R0*R2+T(3)*q2*R1*R1);
        b5=R2*R2*fma(X,q1,T(3)*q2*R1);b6=q2*R2*R2*R2;
    }
    auto bv=[&](int i){return i==0?b0:(i==1?b1:(i==2?b2:(i==3?b3:(i==4?b4:(i==5?b5:b6)))));};
    // This finite polynomial has at most 21 selected-type coefficients (W6).
    // Its lifetime ends with this edge contraction; nothing is retained globally.
    T polynomial[N-1]={T(1)};

    if constexpr(decltype(profile)::reference){
        T A0=rb-reference_r,A1=fma(-reference_r,X,R1),A2=R2;
        polynomial[0]=residual_coefficient(D);
        #pragma unroll
        for(int n=D-1;n>=5;--n){int degree=D-n;
            #pragma unroll
            for(int j=2*degree;j>=0;--j)polynomial[j]=fma(A0,polynomial[j],fma(A1,j>=1?polynomial[j-1]:T(0),A2*(j>=2?polynomial[j-2]:T(0))));
            T coefficient=residual_coefficient(n),power=T(1);
            #pragma unroll
            for(int j=0;j<=degree;++j){polynomial[j]=fma(coefficient*T(choose(degree,j)),power,polynomial[j]);power*=X;}
        }
        #pragma unroll
        for(int step=0;step<5;++step){
            #pragma unroll
            for(int j=2*D;j>=0;--j)polynomial[j]=fma(A0,polynomial[j],fma(A1,j>=1?polynomial[j-1]:T(0),A2*(j>=2?polynomial[j-2]:T(0))));
        }
        #pragma unroll
        for(int j=N-2;j>=0;--j)polynomial[j]=fma(R0,polynomial[j],fma(R1,j>=1?polynomial[j-1]:T(0),R2*(j>=2?polynomial[j-2]:T(0))));
    }else{
    #pragma unroll
    for(int k=0;k<K;++k){
        #pragma unroll
        for(int n=2*k+2;n>=0;--n)polynomial[n]=fma(Q0,polynomial[n],fma(Q1,n>=1?polynomial[n-1]:T(0),Q2*(n>=2?polynomial[n-2]:T(0))));
    }
    #pragma unroll
    for(int n=N-2;n>=0;--n){T v=T(0);
        #pragma unroll
        for(int j=0;j<=2*degree+2;++j)if(n>=j)v=fma(bv(j),polynomial[n-j],v);polynomial[n]=v;}

}
    T C=(T(1)+X)/(T(2)*rb+delta),dx=x0-x1,dy=y0-y1;
    T xx0=x1,xx1=fma(x1,X,dx*C*T(2)*rb),xx2=dx*C*delta;
    T yy0=y1,yy1=fma(y1,X,dy*C*T(2)*rb),yy2=dy*C*delta;
    // N=2P-2. A single bounded fraction seeds the highest exact rational
    // monomial integral; finite downward recurrence contracts xF and yF together.
    T base=T(1)/powi(T(1)+X,P-1),moment=base/(T(1)+X)/T(N+1)*beta_fraction(T(P),T(N+2-P),X/(T(1)+X));
    T sx=T(0),sy=T(0),ex=T(0),ey=T(0);
    #pragma unroll
    for(int n=N;n>=0;--n){
        T a=n<=N-2?polynomial[n]:T(0),b=n>=1&&n<=N-1?polynomial[n-1]:T(0),c=n>=2?polynomial[n-2]:T(0);
        add(fma(xx0,a,fma(xx1,b,xx2*c))*moment,sx,ex);
        add(fma(yy0,a,fma(yy1,b,yy2*c))*moment,sy,ey);
        if(n)moment=fma(-T(n+1-P)*X,moment,base)/T(n);
    }
    return wp::vec_t<2,T>(X*(sx+ex),X*(sy+ey));
    };
    if(reference_chart)return evaluate(ReferenceProfile{});
    if(q2!=T(0))return evaluate(QuadraticProfile{});
    if(q1!=T(0))return evaluate(LinearProfile{});
    return evaluate(ConstantProfile{});
};


'''


def polynomial_reference_source():
    """Exact polynomial subtraction for the Cartesian Hessian integral.

    Write F(r)=P4(r*r-rc*rc)+(r-rc)**5 R(r), a finite identity for the
    live polynomial F=W'/r. P4 is integrated immediately using the exact
    triangle centroid identities through degree eight. The remaining edge
    polynomial has the same at-most-21-scalar bound as the ordinary interval.
    The emitted common subexpressions are arithmetic temporaries, not a moment
    buffer, cached field expansion, numeric series or quadrature formula.
    """
    return r'''


auto shifted_f=[&](int n,T r){
    constexpr int K=M-1;T zz=T(1)-r,q0=derivative_profile[0],q1=derivative_profile[1],q2=derivative_profile[2];
    T p0=fma(r,fma(q2,r,q1),q0),p1=fma(T(2)*q2,r,q1),sum=T(0),error=T(0);
    for(int j=0;j<3;++j){int k=n-j;if(k>=0&&k<=K)add((j==0?p0:(j==1?p1:q2))*T(k%2?-1:1)*T(choose(K,k))*powi(zz,K-k),sum,error);}
    return sum+error;
};
auto reference_mean=[&](T cx,T cy,T d,T sxx,T sxy,T syy,T txxx,T txxy,T txyy,T tyyy,T f0,T f1,T f2,T f3,T f4){
T v0=powi(cx,2);
T v1=T(2)*v0;
T v2=f2*v0;
T v3=powi(cx,4);
T v4=T(8)*f3;
T v5=f3*v0;
T v6=T(24)*v5;
T v7=f4*v3;
T v8=powi(d,2);
T v9=f4*v8;
T v10=v0*v9;
T v11=d*f2;
T v12=T(3)*f3;
T v13=powi(d,3);
T v14=T(4)*f4;
T v15=f1 + T(2)*v11 + v12*v8 + v13*v14;
T v16=powi(cy,2);
T v17=f2*v16;
T v18=T(12)*v5;
T v19=f3*v16;
T v20=T(12)*v19;
T v21=v16*v9;
T v22=f4*v0;
T v23=d*v22;
T v24=T(96)*v16;
T v25=d*v18 + d*v20 + T(24)*v10 + v15 + v16*v6 + T(4)*v17 + T(4)*v2 + T(24)*v21 + v23*v24;
T v26=((T(1)/T(12)))*v25;
T v27=powi(sxx,2);
T v28=d*v12 + f2 + T(6)*v9;
T v29=v22*v24;
T v30=T(16)*v7;
T v31=T(48)*v22;
T v32=d*v31 + v18 + v28 + v30;
T v33=T(6)*v19;
T v34=f4*v16;
T v35=T(24)*v34;
T v36=d*v35 + v33;
T v37=v29 + v32 + v36;
T v38=sxx*syy;
T v39=powi(sxy,2);
T v40=v38 + T(2)*v39;
T v41=((T(1)/T(30)))*v40;
T v42=powi(syy,2);
T v43=powi(cy,4);
T v44=T(16)*f4;
T v45=v43*v44;
T v46=T(48)*v34;
T v47=d*v46 + v20 + v28 + v45;
T v48=T(6)*v5;
T v49=T(24)*v22;
T v50=d*v49 + v48;
T v51=v29 + v47 + v50;
T v52=powi(sxx,3);
T v53=powi(txxx,2);
T v54=T(8)*v53;
T v55=T(9)*v52 + v54;
T v56=d*v14 + f3;
T v57=txxx*txyy;
T v58=T(12)*sxx;
T v59=txxx*txxy;
T v60=T(24)*sxy;
T v61=powi(txxy,2);
T v62=T(18)*v61;
T v63=T(3)*v52;
T v64=T(2)*v53;
T v65=T(18)*v39;
T v66=sxx*v62 + syy*v63 + syy*v64 + v27*v65 + v57*v58 + v59*v60;
T v67=((T(1)/T(540)))*f4;
T v68=T(8)*v34;
T v69=v49 + v56;
T v70=v68 + v69;
T v71=T(36)*v39;
T v72=T(9)*v27;
T v73=syy*v72;
T v74=sxx*v71 + T(16)*v57 + T(24)*v61 + v73;
T v75=txxy*tyyy;
T v76=powi(txyy,2);
T v77=T(9)*v42;
T v78=sxx*v77;
T v79=syy*v71 + T(16)*v75 + T(24)*v76 + v78;
T v80=v0*v44;
T v81=v16*v44;
T v82=v56 + v80 + v81;
T v83=((T(1)/T(1120)))*v82;
T v84=txyy*tyyy;
T v85=T(12)*syy;
T v86=powi(syy,3);
T v87=T(3)*v86;
T v88=powi(tyyy,2);
T v89=T(2)*v88;
T v90=T(18)*v76;
T v91=sxx*v87 + sxx*v89 + syy*v90 + v42*v65 + v60*v84 + v75*v85;
T v92=((T(1)/T(1260)))*f4;
T v93=T(8)*v88;
T v94=T(9)*v86 + v93;
T v95=T(8)*v22;
T v96=v56 + v95;
T v97=v35 + v96;
T v98=T(4)*v11;
T v99=sxy*txxy;
T v100=T(2)*v38;
T v101=T(3)*txyy;
T v102=T(4)*v39;
T v103=txxx*v100 + txxx*v102 + v101*v27 + v58*v99;
T v104=cx*f4;
T v105=v103*v104;
T v106=sxy*txyy;
T v107=T(3)*txxy;
T v108=tyyy*v100 + tyyy*v102 + v106*v85 + v107*v42;
T v109=cy*f4;
T v110=((T(1)/T(42)))*v109;
T v111=((T(1)/T(240)))*f4;
T v112=sxx*(v54 + v63);
T v113=syy*(v87 + v93);
T v114=((T(1)/T(2160)))*f4;
T v115=((T(2)/T(5)))*txyy;
T v116=v16*v80;
T v117=d*v95 + f3*v1 + v28;
T v118=cx*(v116 + v117 + v36);
T v119=((T(2)/T(5)))*txxy;
T v120=cy*v32;
T v121=T(15)*d*f3 + T(5)*f2 + T(30)*v9;
T v122=((T(2)/T(15)))*cx;
T v123=d*v68 + T(2)*v19 + v28;
T v124=cy*(v116 + v123 + v50);
T v125=((T(2)/T(15)))*tyyy;
T v126=sxx*v107;
T v127=T(2)*sxy;
T v128=txxx*v127 + v126;
T v129=cy*v128;
T v130=((T(2)/T(21)))*v69;
T v131=syy*txxx;
T v132=T(6)*sxy;
T v133=sxx*v101 + txxy*v132 + v131;
T v134=cx*v133;
T v135=d*f4;
T v136=v12 + T(12)*v135;
T v137=v136 + v80;
T v138=((T(2)/T(63)))*v137 + ((T(2)/T(63)))*v35;
T v139=syy*v101;
T v140=tyyy*v127 + v139;
T v141=cx*v140;
T v142=v136 + v95;
T v143=((T(2)/T(105)))*v142 + ((T(2)/T(105)))*v46;
T v144=sxx*tyyy;
T v145=syy*v107 + txyy*v132 + v144;
T v146=cy*v145;
T v147=((T(2)/T(105)))*v136 + ((T(2)/T(105)))*v31 + ((T(2)/T(105)))*v68;
T v148=txxx*v27;
T v149=v104*v148;
T v150=cx*cy;
T v151=v117*v150;
T v152=sxy*v72 + T(8)*v59;
T v153=cy*v104;
T v154=((T(1)/T(6)))*v153;
T v155=sxy*v77 + T(8)*v84;
T v156=((T(1)/T(14)))*v153;
T v157=((T(1)/T(18)))*v109;
T v158=T(4)*txxx;
T v159=sxx*(sxy*v158 + v126);
T v160=tyyy*v42;
T v161=((T(1)/T(42)))*v104;
T v162=sxy*tyyy;
T v163=syy*(v139 + T(4)*v162);
T v164=sxx*txxx;
T v165=v136 + v81;
T v166=((T(2)/T(63)))*v165 + ((T(2)/T(63)))*v49;
T v167=cy*v166;
T v168=syy*tyyy;
T v169=sxx*sxy;
T v170=((T(2)/T(3)))*v150;
T v171=sxy*syy;
T v172=v150*(v142 + v68);
T v173=((T(2)/T(5)))*v172;
T v174=txxy*txyy;
T v175=T(4)*sxy;
T v176=T(6)*v38;
T v177=T(12)*v39;
T v178=txxx*v42 + txyy*v176 + txyy*v177 + v144*v175 + v85*v99;
T v179=txxy*v176 + txxy*v177 + tyyy*v27 + v106*v58 + v131*v175;
T v180=powi(sxy,3);
T v181=T(27)*sxy*v38 + tyyy*v158 + T(36)*v174 + T(18)*v180;
T v182=powi(d,4)*f4 + d*f1 + f0 + f2*v8 + f3*v13 + ((T(1)/T(2520)))*f4*(T(36)*sxx*v76 + T(24)*powi(sxy,4) + T(144)*sxy*v174 + T(36)*syy*v61 + T(16)*txxx*v162 + T(24)*txxy*v144 + T(24)*txyy*v131 + T(72)*v38*v39 + v42*v72) + v110*v179 + ((T(1)/T(21)))*v153*v181 + v161*v178;
T v183=T(2)*f1;
T v184=((T(1)/T(18)))*v104;
T v185=((T(1)/T(36)))*v153;
T v186=((T(2)/T(21)))*v35 + ((T(2)/T(21)))*v56;
T v187=((T(1)/T(270)))*f4;
T v188=((T(1)/T(6)))*v150;
T v189=((T(1)/T(28)))*v153;
T v190=v123*v150;
T v191=cx*v138;
T v192=((T(2)/T(15)))*txxx;
T v193=T(12)*sxy;
T v194=T(18)*v174;
T v195=T(12)*v180;
T v196=((T(1)/T(630)))*f4;
T v197=((T(1)/T(15)))*sxy;
T v198=d*v34;
return wp::vec_t<3,T>(((T(2)/T(3)))*cx*v164*v96 + f1*v1 + ((T(1)/T(4)))*sxx*(d*v6 + T(32)*d*v7 + T(48)*v10 + v15 + T(8)*v2 + v3*v4) + syy*v26 + txxx*v122*(v121 + T(80)*v23 + v30 + T(20)*v5) + v0*v98 + ((T(1)/T(18)))*v105 + v108*v110 + v111*v112 + v113*v114 + v115*v118 + v119*v120 + v124*v125 + v127*v151 + v129*v130 + v13*v95 + v134*v138 + v137*v169*v170 + v141*v143 + v146*v147 + ((T(1)/T(2)))*v149 + v152*v154 + v155*v156 + v157*v159 + v157*v160 + v161*v163 + v167*v168 + v171*v173 + v182 + ((T(1)/T(12)))*v27*(T(72)*v23 + v28 + T(18)*v5 + T(48)*v7) + v37*v41 + ((T(1)/T(60)))*v42*v51 + v48*v8 + ((T(1)/T(288)))*v55*(T(32)*v22 + v56) + v66*v67 + ((T(1)/T(672)))*v70*v74 + v79*v83 + v91*v92 + ((T(1)/T(2016)))*v94*v97,cx*v143*v145 + cx*v168*v186 + cy*v130*v164 + cy*v133*v147 + T(6)*f3*v150*v8 + sxx*v151 + sxx*v197*v37 + ((T(1)/T(6)))*sxy*v25 + syy*v190 + syy*v197*v51 + tyyy*v122*v47 + v103*v110 + v108*v161 + v110*v178 + v115*v124 + v118*v119 + v120*v192 + v128*v191 + T(8)*v13*v153 + v137*v188*v27 + v140*v167 + v148*v157 + v150*v183 + v150*v98 + ((T(1)/T(336)))*v152*v70 + ((T(1)/T(336)))*v155*v97 + v157*v163 + v159*v184 + v160*v184 + v161*v179 + v165*v188*v42 + ((T(1)/T(5)))*v172*v40 + ((T(1)/T(840)))*v181*v82 + v185*v55 + v185*v94 + v187*(T(6)*sxx*v59 + sxy*v63 + sxy*v64) + v187*(sxy*v87 + sxy*v89 + T(6)*syy*v84) + v189*v74 + v189*v79 + v196*(sxx*v194 + sxx*v195 + sxy*v62 + sxy*v73 + T(2)*txxx*v144 + T(6)*txxy*v131 + v193*v57) + v196*(sxy*v78 + sxy*v90 + syy*v194 + syy*v195 + T(6)*txyy*v144 + T(2)*tyyy*v131 + v193*v75),cx*v115*v47 + cy*v125*(v121 + T(20)*v19 + T(80)*v198 + v45) + ((T(2)/T(3)))*cy*v168*(v56 + v68) + sxx*v26 + ((T(1)/T(4)))*syy*(T(24)*d*v19 + T(32)*v135*v43 + v15 + T(8)*v17 + T(48)*v21 + v4*v43) + ((T(1)/T(42)))*v105 + v108*v157 + ((T(1)/T(2)))*v109*v160 + v110*v159 + v111*v113 + v112*v114 + v118*v192 + v119*v124 + v127*v190 + v129*v147 + v13*v68 + v134*v143 + v141*v186 + v146*v166 + ((T(1)/T(18)))*v149 + v152*v156 + v154*v155 + v16*v183 + v16*v98 + v163*v184 + v164*v191 + v165*v170*v171 + v169*v173 + v182 + ((T(1)/T(60)))*v27*v37 + v33*v8 + v41*v51 + ((T(1)/T(12)))*v42*(T(48)*f4*v43 + T(18)*v19 + T(72)*v198 + v28) + ((T(1)/T(2016)))*v55*v70 + v66*v92 + v67*v91 + v74*v83 + ((T(1)/T(672)))*v79*v97 + ((T(1)/T(288)))*v94*(T(32)*v34 + v56));

};
T reference_x=(ax+bx+cx)/T(3),reference_y=(ay+by+cy)/T(3),reference_r=radius(reference_x,reference_y);
T radius_a=radius(ax,ay),radius_b=radius(bx,by),radius_c=radius(cx,cy);
bool reference_chart=M!=4&&reference_r>T(0)&&wp::min(radius_a,wp::min(radius_b,radius_c))>=T(.5)&&wp::max(radius_a,wp::max(radius_b,radius_c))<T(1)&&T(3)*radius(abx,aby)<=radius_a+radius_b&&T(3)*radius(bcx,bcy)<=radius_b+radius_c&&T(3)*radius(cax,cay)<=radius_c+radius_a;
T ref0=T(0),ref1=T(0),ref2=T(0),ref3=T(0),ref4=T(0);wp::vec_t<3,T> refH(T(0));
if(reference_chart){
    ref0=shifted_f(0,reference_r);ref1=shifted_f(1,reference_r)/(T(2)*reference_r);
    ref2=(shifted_f(2,reference_r)-ref1)/(T(4)*reference_r*reference_r);
    ref3=(shifted_f(3,reference_r)-T(4)*reference_r*ref2)/(T(8)*reference_r*reference_r*reference_r);
    ref4=(shifted_f(4,reference_r)-ref2-T(12)*reference_r*reference_r*ref3)/(T(16)*powi(reference_r,4));
    T sxx=T(0),sxy=T(0),syy=T(0),txxx=T(0),txxy=T(0),txyy=T(0),tyyy=T(0);
    for(int i=0;i<3;++i){T x=vertex_x(i)-reference_x,y=vertex_y(i)-reference_y;
        sxx=fma(x,x,sxx);sxy=fma(x,y,sxy);syy=fma(y,y,syy);
        txxx=fma(x*x,x,txxx);txxy=fma(x*x,y,txxy);txyy=fma(x,y*y,txyy);tyyy=fma(y*y,y,tyyy);
    }
    T d=T(0),de=T(0);
    auto prod=[&](T a,T b){T p=a*b;add(p,d,de);add(fma(a,b,-p),d,de);};
    prod(reference_x,reference_x);prod(reference_y,reference_y);prod(-reference_r,reference_r);
    refH=reference_mean(reference_x,reference_y,d+de,sxx,sxy,syy,txxx,txxy,txyy,tyyy,ref0,ref1,ref2,ref3,ref4);
}
auto residual_coefficient=[&](int n){T f=shifted_f(n,reference_r);if(n==5)f-=T(6)*reference_r*ref3+T(32)*powi(reference_r,3)*ref4;if(n==6)f-=ref3+T(24)*reference_r*reference_r*ref4;if(n==7)f-=T(8)*reference_r*ref4;if(n==8)f-=ref4;return f;};
'''


def thin_cap_source():
    """Exact W2 cap integral with the original typed triangle measure.

    Split F=-20(1-r)^3 into (1-r*r)^3 times a linear polynomial in r*r
    and its full finite remainder. Integrate the polynomial using a streaming
    fan with barycentric areas times the original physical determinant. Its
    circle boundary gradient is zero; the two chord corrections are exact beta
    integrals. Contract the remainder immediately using the Euler primitive.
    No clipped-vertex array, moment buffer, sampled rule or precision change.
    """
    return r'''


bool thin_cap_done=false;wp::vec_t<3,T> thin_cap_result(T(0));
if(thin&&M==4&&radial[0]==T(1)&&radial[1]==T(4)&&radial[2]==T(0)&&radial[3]==T(0)){
    int base=-1,inside=0;for(int i=0;i<3;++i){T r=radius(vertex_x(i),vertex_y(i));if(r<T(1)){base=i;++inside;}}
    if(inside==1&&radius(vertex_x(base),vertex_y(base))>T(.5)){
        T ox=T(0),oy=T(0);
        auto anchor=[&](T x,T y,T z){T lo=wp::min(wp::abs(x),wp::min(wp::abs(y),wp::abs(z))),hi=wp::max(wp::abs(x),wp::max(wp::abs(y),wp::abs(z)));return ((x>=T(0))==(y>=T(0))&&(y>=T(0))==(z>=T(0))&&hi<=T(2)*lo)?x:T(0);};
        ox=anchor(a[0],b[0],c[0]);oy=anchor(a[1],b[1],c[1]);T area=T(0),area_error=T(0);
        for(int i=0;i<3;++i){int j=(i+1)%3;T x=original_x(i)-ox,y=original_y(i)-oy,u=original_x(j)-ox,v=original_y(j)-oy,p=x*v,m=y*u;add(p,area,area_error);add(fma(x,v,-p),area,area_error);add(-m,area,area_error);add(-fma(y,u,-m),area,area_error);}
        T actual_area=((area+area_error)/h)/h,measure=actual_area/determinant;
        T rc=radius(vertex_x(base),vertex_y(base)),a0=T(1)+rc,g0=-T(20)/powi(a0,3),g1=-T(3)*g0/(T(2)*rc*a0),gap=fma(-rc,rc,T(1));
        T q0=g0*powi(gap,3),q1=fma(g1,powi(gap,3),-T(3)*g0*gap*gap),q2=T(3)*gap*fma(-g1,gap,g0),q3=fma(T(3)*g1,gap,-g0),q4=-g1;
        T f0=fma(-g0,powi(a0,3),-T(20));
        T f1=-fma(T(2)*rc*g1,powi(a0,3),T(3)*g0*a0*a0);
        T f2=-fma(g1,fma(T(6)*rc,a0*a0,powi(a0,3)),T(3)*g0*a0);
        T f3=-fma(g1,fma(T(6)*rc,a0,T(3)*a0*a0),g0),f4=-g1*(T(3)*a0+T(2)*rc),f5=-g1;
        auto residual_line=[&](T x0,T y0,T x1,T y1,T L,T ra,T rb){
            if(ra<rb){T t=x0;x0=x1;x1=t;t=y0;y0=y1;y1=t;t=ra;ra=rb;rb=t;}
            T X=T(2)*L/(ra+rb-L),delta=L-(rb-ra),R0=rb,R1=delta,R2=T(.5)*delta*X;
            T A0=rb-rc,A1=fma(-rc,X,delta),A2=R2,Q0=T(1)-rb,Q1=X-delta,Q2=-R2;
            T poly[19]={T(0)};poly[0]=f5;
            auto coef=[&](int n){return n==0?f0:(n==1?f1:(n==2?f2:(n==3?f3:f4)));};
            #pragma unroll
            for(int n=4;n>=0;--n){int degree=5-n;
                #pragma unroll
                for(int j=2*degree;j>=0;--j)poly[j]=fma(A0,poly[j],fma(A1,j>=1?poly[j-1]:T(0),A2*(j>=2?poly[j-2]:T(0))));
                T c=coef(n),power=T(1);
                #pragma unroll
                for(int j=0;j<=degree;++j){poly[j]=fma(c*T(choose(degree,j)),power,poly[j]);power*=X;}
            }
            #pragma unroll
            for(int k=0;k<3;++k){
                #pragma unroll
                for(int j=12+2*k;j>=0;--j)poly[j]=fma(Q0,poly[j],fma(Q1,j>=1?poly[j-1]:T(0),Q2*(j>=2?poly[j-2]:T(0))));
            }
            #pragma unroll
            for(int j=18;j>=0;--j)poly[j]=fma(R0,poly[j],fma(R1,j>=1?poly[j-1]:T(0),R2*(j>=2?poly[j-2]:T(0))));
            T C=(T(1)+X)/(T(2)*rb+delta),dx=x0-x1,dy=y0-y1;
            T xx0=x1,xx1=fma(x1,X,dx*C*T(2)*rb),xx2=dx*C*delta,yy0=y1,yy1=fma(y1,X,dy*C*T(2)*rb),yy2=dy*C*delta;
            constexpr int N=20,P=11;T base=T(1)/powi(T(1)+X,P-1),moment=base/(T(1)+X)/T(N+1)*beta_fraction(T(P),T(P),X/(T(1)+X));
            T sx=T(0),sy=T(0),ex=T(0),ey=T(0);
            #pragma unroll
            for(int n=N;n>=0;--n){T a=n<=18?poly[n]:T(0),b=n>=1&&n<=19?poly[n-1]:T(0),c=n>=2?poly[n-2]:T(0);add(fma(xx0,a,fma(xx1,b,xx2*c))*moment,sx,ex);add(fma(yy0,a,fma(yy1,b,yy2*c))*moment,sy,ey);if(n)moment=fma(-T(n+1-P)*X,moment,base)/T(n);}
            return wp::vec_t<2,T>(X*(sx+ex),X*(sy+ey));
        };
        auto mean_ref=[&](T x0,T y0,T x1,T y1,T x2,T y2){
            T mx=(x0+x1+x2)/T(3),my=(y0+y1+y2)/T(3),sxx=T(0),sxy=T(0),syy=T(0),txxx=T(0),txxy=T(0),txyy=T(0),tyyy=T(0);
            for(int i=0;i<3;++i){T x=(i==0?x0:(i==1?x1:x2))-mx,y=(i==0?y0:(i==1?y1:y2))-my;sxx=fma(x,x,sxx);sxy=fma(x,y,sxy);syy=fma(y,y,syy);txxx=fma(x*x,x,txxx);txxy=fma(x*x,y,txxy);txyy=fma(x,y*y,txyy);tyyy=fma(y*y,y,tyyy);}
            T d=T(0),de=T(0);auto prod=[&](T a,T b){T p=a*b;add(p,d,de);add(fma(a,b,-p),d,de);};prod(mx,mx);prod(my,my);prod(-rc,rc);
            return reference_mean(mx,my,d+de,sxx,sxy,syy,txxx,txxy,txyy,tyyy,q0,q1,q2,q3,q4);
        };
        T hx=T(0),hxy=T(0),hy=T(0),ex=T(0),exy=T(0),ey=T(0),rx=T(0),rxy=T(0),ry=T(0),erx=T(0),erxy=T(0),ery=T(0);
        T bx=vertex_x(base),by=vertex_y(base),px=bx,py=by,pa=T(0),pb=T(0);bool pc=false;int pe=-1;bool valid=wp::isfinite(measure)&&measure>T(0);
        for(int edge=0;edge<3&&valid;++edge){int i=(base+edge)%3,j=(base+edge+1)%3;T x=vertex_x(i),y=vertex_y(i),nx=vertex_x(j),ny=vertex_y(j),dx=nx-x,dy=ny-y,L=radius(dx,dy),aa=dot(dx,dx,dy,dy),bb=dot(dx,x,dy,y),cc=squared_minus_one(x,y),disc=fma(bb,bb,-aa*cc);
            if(disc<T(0))continue;T large=-bb-(bb<T(0)?T(-1):T(1))*wp::sqrt(disc),r0=large/aa,r1=large==T(0)?T(0):cc/large,t0=wp::max(T(0),wp::min(r0,r1)),t1=wp::min(T(1),wp::max(r0,r1));if(t1<=t0)continue;
            T xa=t0==T(0)?x:fma(t0,dx,x),ya=t0==T(0)?y:fma(t0,dy,y),xb=t1==T(1)?nx:fma(t1,dx,x),yb=t1==T(1)?ny:fma(t1,dy,y),ra=t0>T(0)?T(1):radius(x,y),rb=t1<T(1)?T(1):radius(nx,ny),span=(t1-t0)*L;wp::vec_t<2,T> flux;
            if(T(3)*span<=ra+rb)flux=residual_line(xa,ya,xb,yb,span,ra,rb);
            else{T xm=T(.5)*xa+T(.5)*xb,ym=T(.5)*ya+T(.5)*yb,rm=radius(xm,ym),half=T(.5)*span;if(T(3)*half>ra+rm||T(3)*half>rm+rb){valid=false;break;}flux=residual_line(xa,ya,xm,ym,half,ra,rm)+residual_line(xm,ym,xb,yb,half,rm,rb);}
            T gx=flux[0]/L,gy=flux[1]/L;add(dy*gx,rx,erx);add(T(.5)*dot(dy,gy,-dx,gx),rxy,erxy);add(-dx*gy,ry,ery);
            for(int end=0;end<2;++end){T t=end==0?t0:t1,cx=end==0?xa:xb,cy=end==0?ya:yb,ca=edge==0?t:(edge==1?T(1)-t:T(0)),cb=edge==0?T(0):(edge==1?t:T(1)-t);bool circle=t>T(0)&&t<T(1);
                if(cx==px&&cy==py)continue;
                T weight=T(.5)*actual_area*dot(pa,cb,-pb,ca);auto H=mean_ref(bx,by,px,py,cx,cy);add(weight*H[0],hx,ex);add(weight*H[1],hxy,exy);add(weight*H[2],hy,ey);
                if(pc&&circle&&pe!=edge){T ux=cx-px,uy=cy-py,l2=dot(ux,ux,uy,uy),factor=powi(l2,3)*((g0+g1*gap)/T(280)-g1*l2/T(1260));add(-factor*uy*(px+cx),hx,ex);add(-T(.5)*factor*dot(uy,py+cy,-ux,px+cx),hxy,exy);add(factor*ux*(py+cy),hy,ey);}
                px=cx;py=cy;pa=ca;pb=cb;pc=circle;pe=edge;
            }
        }
        if(valid){T scale=normalization*orientation/(h*h);thin_cap_result=wp::vec_t<3,T>(scale*fma(measure,rx+erx,hx+ex),scale*fma(measure,rxy+erxy,hxy+exy),scale*fma(measure,ry+ery,hy+ey));thin_cap_done=wp::isfinite(thin_cap_result[0])&&wp::isfinite(thin_cap_result[1])&&wp::isfinite(thin_cap_result[2]);}
    }
}
@THIN_RETURN@
'''
