"""Regularized C2 Morris scalar on circular overlaps."""
from fractions import Fraction
from functools import lru_cache
from math import comb, pi, sqrt

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


def _primitive_coefficients(radial_order,depth_order,shape,eta2,series_degree):
    # Expand the exact radial polynomial in z=1-rho and divide by
    # z²-2z+(1+eta²). Keep the logarithmic and angular remainder coefficients.
    origin=tuple(sum(shape[j]*(-1)**k*comb(radial_order+j,k)
                     for j in range(len(shape)) if radial_order+j>=k)
                 for k in range(radial_order+len(shape)))
    numerator=[Fraction(0)]*depth_order+list(origin)
    quotient=[Fraction(0)]*(len(numerator)-2)
    for k in range(len(quotient)-1,-1,-1):
        quotient[k]=numerator[k+2]
        numerator[k+1]+=2*quotient[k]
        numerator[k]-=(1+eta2)*quotient[k]
    # The anchored rational series preserves the physical tail at z=0.
    series=[]
    for k in range(series_degree+1):
        value=origin[k] if k<len(origin) else Fraction(0)
        if k:
            value+=2*series[-1]
        if k>=2:
            value-=series[-2]
        series.append(value/(1+eta2))
    integrated=tuple(float(value/(j+1)) for j,value in enumerate(quotient))
    series_integral=tuple(float(value/(j+depth_order+1)) for j,value in enumerate(series))
    return integrated,series_integral,float(numerator[0]+numerator[1]),float(numerator[1])


@lru_cache(None)
def scalar_function(precision,kind='w2'):
    api=functions(precision)
    real=api.real
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    degree=25 if fp32 else 49
    primitive_degree=11 if fp32 else 20
    proximal_degree=44 if fp32 else 103
    proximal_endpoint=.04
    base=kind=='w2'
    radial_order,depth_order,shape,normal,regularization={
        'w2':(3,3,(1,0,0),140./pi,Fraction(1,400)),
        'w4':(3,5,(1,5,0),168./pi,Fraction(1,400)),
        'w6':(3,7,(1,7,16),1716./(7*pi),Fraction(1,400)),
        'cubic_outer':(2,2,(1,0,0),240./(7*pi),Fraction(1,400)),
        'cubic_inner':(2,2,(1,0,0),240./(7*pi),Fraction(1,100)),
    }[kind]
    eta2,eta=float(regularization),sqrt(float(regularization))
    extension=0 if shape[1]==0 else 1 if shape[2]==0 else 2
    coupling_order=radial_order+depth_order+extension
    proximal_start=radial_order-1
    if not base:
        polynomial,series,la,lb=_primitive_coefficients(radial_order,depth_order,shape,regularization,
                                                        primitive_degree)
    radial_coeffs=tuple(sum(shape[j]*(-1)**(k-j)*comb(depth_order,k-j)
                            for j in range(extension+1) if 0<=k-j<=depth_order)
                        for k in range(depth_order+extension+1))
    # G(rho)/rho^2 with G the regularized primitive measured from the origin.
    # Write the coefficients in x=rho/b, b=proximal_endpoint.
    proximal_coefficients=tuple(
        sum(radial_coeffs[k]*proximal_endpoint**k*(-(proximal_endpoint/eta)**2)**((n-k-proximal_start)//2)
            for k in range(min(len(radial_coeffs)-1,n-proximal_start)+1)
            if (n-k-proximal_start)%2==0)/(n+2)
        for n in range(proximal_start,proximal_degree+1))
    coefficient_count=6+coupling_order
    coefficients=wp.types.vector(length=coefficient_count,dtype=real)

    @wp.func
    def c2_primitive(radius:real,deficit:real):
        # P(r) = integral from r to 1 of t^3 (1-t)^3 / (t^2+1/400).
        eta2=real(.0025)
        t=deficit
        a=t*t
        leading=fma(-t,real(.2),real(.25))
        if wp.abs(t)<=real(.125):
            # The support-anchored expansion preserves the fourth-order zero.
            inverse=real(1.)/(real(1.)+eta2)
            previous,current=real(0.),real(1.)*inverse
            value=current*real(.25)
            power=real(1.)
            for n in range(1,wp.static(primitive_degree+1)):
                rhs=real(0.)
                if n==1:
                    rhs=real(-1.)
                following=fma(real(2.),current,rhs-previous)*inverse
                power*=t
                value=fma(power/real(n+4),following,value)
                previous,current=current,following
            return (a*a)*fma(-eta2,value,leading)
        q=fma(radius,radius,eta2)
        log_term=real(.5)*wp.log((real(1.)+eta2)/q)
        angle=wp.atan2(real(.05)*t,radius+eta2)/real(.05)
        polynomial=t*eta2*fma(t,fma(t,real(wp.static(1./3.)),real(.5)),real(1.)-eta2)
        remainder=fma(eta2*(real(3.)*eta2-real(1.)),log_term,
                      (eta2*eta2)*(eta2-real(3.))*angle)
        return fma(a*a,leading,polynomial+remainder)

    @wp.func
    def primitive(radius:real,deficit:real):
        if wp.static(base):
            return c2_primitive(radius,deficit)
        else:
            result=real(0.)
            if wp.abs(deficit)<=real(.25):
                for j in range(wp.static(len(series))):
                    coefficient=real(wp.static(series[len(series)-1-j]))
                    result=fma(deficit,result,coefficient)
                return api.power(deficit,wp.static(depth_order+1))*result
            for j in range(wp.static(len(polynomial))):
                coefficient=real(wp.static(polynomial[len(polynomial)-1-j]))
                result=fma(deficit,result,coefficient)
            q=fma(radius,radius,real(eta2))
            logarithm=real(.5)*wp.log((real(1.)+real(eta2))/q)
            angle=wp.atan2(real(eta)*deficit,radius+real(eta2))
            remainder=fma(real(wp.static(la/eta)),angle,real(wp.static(-lb))*logarithm)
            return fma(deficit,result,remainder)

    @wp.func
    def linear(poly:coefficients,slope:real):
        out=poly
        for i in range(1,wp.static(coefficient_count)):
            out[wp.static(i)]=fma(slope,poly[wp.static(i-1)],poly[wp.static(i)])
        return out

    @wp.func
    def affine_factor(poly:coefficients,constant:real,slope:real):
        out=poly*constant
        for i in range(1,wp.static(coefficient_count)):
            out[wp.static(i)]=fma(slope,poly[wp.static(i-1)],out[i])
        return out

    @wp.func
    def quadratic(poly:coefficients,a:real,b:real):
        out=poly
        out[1]=fma(a,poly[0],poly[1])
        for i in range(2,wp.static(coefficient_count)):
            out[wp.static(i)]=fma(a,poly[wp.static(i-1)],
                                 fma(b,poly[wp.static(i-2)],poly[wp.static(i)]))
        return out

    def panel(lower,mirrored=False):
        endpoint_rule=lower or mirrored
        size=4 if endpoint_rule else 5
        state=wp.types.vector(length=size,dtype=real)
        source_count=size+coupling_order+1
        source=wp.types.vector(length=source_count,dtype=real)

        @wp.func
        def moment(n:int,previous:real,endpoint:real):
            order=real(n)
            if wp.static(endpoint_rule):
                return (real(wp.static(sqrt(2.)))-endpoint-order*previous)/(order+real(.5))
            if n%2==0:
                return real(2.)/(order+real(1.))
            return real(0.)

        @wp.func
        def arc(g:real,signed_gap:real,outer:real,m:real,half:real,deficit:real,cap:real):
            left=m-g
            shift=m+g
            right=outer-m
            far=outer+m
            step=half
            if wp.static(mirrored):
                step=-half
            radial=step/m
            den=coefficients(real(0.))
            den[0]=real(1.)
            scale=wp.sqrt(half/(shift*right*far))/m
            if wp.static(mirrored):
                den=linear(linear(linear(den,step/left),step/shift),step/far)
                scale=wp.sqrt(half/(left*shift*far))/m
            else:
                den=linear(linear(linear(den,half/shift),-half/right),half/far)
            if wp.static(not endpoint_rule):
                den=linear(den,half/left)
                scale=half/(m*wp.sqrt(left*shift*right*far))
            roots=den
            den=linear(den,radial)
            # F = 1/(r sqrt((r+g)(S-r)(S+r))) on the lower panel.
            # The regular upper panel also includes sqrt(r-g).
            # D F' = N F, with D(0)=1 and F rescaled to F(0)=1.
            num=coefficients(real(0.))
            for j in range(wp.static(size)):
                num[j]=real(-.5)*fma(real(wp.static(j+1)),den[wp.static(j+1)],radial*roots[j])
            q=fma(m,m,real(eta2))
            q1=real(2.)*m*step/q
            q2=half*half/q
            # U=F q/(r^2+eta^2) and V=F P. Both satisfy first-order
            # polynomial equations. Only their recent coefficients survive.
            source_den=quadratic(den,q1,q2)
            source_num=quadratic(num,q1,q2)
            source_num[0]=source_num[0]-q1
            for j in range(1,wp.static(size+2)):
                source_num[j]-=fma(q1,den[j],real(2.)*q2*den[wp.static(j-1)])
            coupling=den
            if wp.static(base):
                # Keep the qualified C2 product order.
                radial_weight=m*deficit
                if wp.static(mirrored):
                    for i in range(3):
                        coupling=affine_factor(linear(coupling,radial),deficit,-step)
                    radial_weight=m
                else:
                    inward=-step/deficit
                    for i in range(3):
                        coupling=linear(linear(coupling,radial),inward)
            else:
                radial_weight=real(1.)
                for i in range(wp.static(radial_order)):
                    coupling=linear(coupling,radial)
                    radial_weight*=m
                for i in range(wp.static(depth_order)):
                    if wp.static(mirrored):
                        coupling=affine_factor(coupling,deficit,-step)
                    else:
                        coupling=linear(coupling,-step/deficit)
                        radial_weight*=deficit
            if wp.static(extension>0):
                b0,b1,b2=real(wp.static(shape[0])),real(wp.static(shape[1])),real(wp.static(shape[2]))
                evaluated=fma(m,fma(b2,m,b1),b0)
                linear_term=step*fma(real(2.)*b2,m,b1)
                coupling=quadratic(coupling,linear_term/evaluated,(b2*half*half)/evaluated)
                radial_weight*=evaluated
            weight=-(step/q)*radial_weight
            if wp.static(base):
                weight=weight*radial_weight*radial_weight
            for j in range(wp.static(source_count)):
                coupling[j]*=weight
            u,v=source(real(0.)),state(real(0.))
            u[0]=real(1.)
            v[0]=primitive(m,deficit)
            constant=fma(signed_gap,outer,-m*m)
            linear_term=-real(2.)*m*step
            quadratic_term=-half*half
            beta=real(2.)
            endpoint,x0=real(0.),real(0.)
            if wp.static(endpoint_rule):
                beta=real(wp.static(2.*sqrt(2.)))
            if wp.static(mirrored):
                x0=(m-cap)/half
                endpoint=wp.sqrt(wp.max(real(0.),(outer-cap)/half))
                beta=real(2.)*(real(wp.static(sqrt(2.)))-endpoint)
            total=constant*beta*v[0]
            n=int(1)
            while n<=wp.static(degree):
                order=real(n)
                a,b=real(0.),real(0.)
                for j in range(wp.static(size+2)):
                    factor=fma(real(wp.static(j+1))-order,source_den[wp.static(j+1)],source_num[j])
                    a=fma(factor,u[j],a)
                for j in range(wp.static(size)):
                    factor=fma(real(wp.static(j+1))-order,den[wp.static(j+1)],num[j])
                    b=fma(factor,v[j],b)
                for j in range(wp.static(source_count)):
                    b=fma(coupling[j],u[j],b)
                next=b/order
                endpoint*=x0
                beta=moment(n,beta,endpoint)
                profile=fma(constant,next,fma(linear_term,v[0],quadratic_term*v[1]))
                total=fma(beta,profile,total)
                for i in range(wp.static(source_count-1)):
                    j=wp.static(source_count-1-i)
                    u[j]=u[wp.static(j-1)]
                for i in range(wp.static(size-1)):
                    j=wp.static(size-1-i)
                    v[j]=v[wp.static(j-1)]
                u[0]=a/order
                v[0]=next
                n+=1
            endpoint*=x0
            beta=moment(wp.static(degree+1),beta,endpoint)
            total=fma(beta,fma(linear_term,v[0],quadratic_term*v[1]),total)
            endpoint*=x0
            beta=moment(wp.static(degree+2),beta,endpoint)
            return scale*fma(beta,quadratic_term*v[0],total)

        return arc

    lower_panel,upper_panel=panel(True),panel(False)
    mirrored_panel=panel(False,mirrored=True)

    @wp.func
    def proximal(gap:real,signed_gap:real,outer:real):
        b=real(proximal_endpoint)
        a=gap/b
        t=wp.sqrt((real(1.)-a)*(real(1.)+a))
        a2=a*a
        kappa=signed_gap*outer
        b2=b*b
        ratio=b/outer
        r2=ratio*ratio
        r4=r2*r2
        r6=r4*r2
        # Expand (kappa-rho^2)/sqrt(outer^2-rho^2) in x^2 through
        # its third even binomial term. Here x <= 1 and b/outer <= .041.
        p1=fma(real(.5)*r2,kappa,-b2)
        p2=fma(real(.375)*r4,kappa,-real(.5)*b2*r2)
        p3=fma(real(.3125)*r6,kappa,-real(.375)*b2*r4)
        p4=-real(.3125)*b2*r6
        m0=t
        m1=real(.5)*t
        if a>real(0.):
            m1=fma(real(.5)*a2,api.asinh(t/a),m1)
        m2=fma(real(2.)*a2,m0,t)/real(3.)
        m3=fma(real(3.)*a2,m1,t)/real(4.)
        m4=fma(real(4.)*a2,m2,t)/real(5.)
        m5=fma(real(5.)*a2,m3,t)/real(6.)
        m6=fma(real(6.)*a2,m4,t)/real(7.)
        m7=fma(real(7.)*a2,m5,t)/real(8.)
        m8=fma(real(8.)*a2,m6,t)/real(9.)
        m9=fma(real(9.)*a2,m7,t)/real(10.)
        m10=fma(real(10.)*a2,m8,t)/real(11.)
        ans=real(0.)
        for i in range(wp.static(proximal_degree-1)):
            order=real(wp.static(i+11))
            moment=fma(p4,m10,fma(p3,m8,fma(p2,m6,fma(p1,m4,kappa*m2))))
            ans=fma(real(wp.static(proximal_coefficients[i])),moment,ans)
            following=fma(order*a2,m9,t)/(order+real(1.))
            m2,m3,m4,m5,m6,m7,m8,m9,m10=m3,m4,m5,m6,m7,m8,m9,m10,following
        return ans*real(wp.static((proximal_endpoint/.05)**2))*ratio

    outer_terms=5 if fp32 else 8
    root_coefficients=tuple(comb(2*n,n)/4**n for n in range(outer_terms))
    outer_weights=wp.types.vector(length=outer_terms+1,dtype=real)
    radial_moments=wp.types.vector(length=2*outer_terms+1,dtype=real)

    @wp.func
    def small_proximal(gap:real,signed_gap:real,outer:real):
        # The smaller far-circle radius requires more powers of (b/L)^2.
        b=real(proximal_endpoint)
        a=gap/b
        a2=a*a
        tip=wp.sqrt((real(1.)-a)*(real(1.)+a))
        ratio=b/outer
        r2=ratio*ratio
        kappa=signed_gap*outer
        angular=outer_weights(real(0.))
        previous,power=real(0.),real(1.)
        for j in range(wp.static(outer_terms)):
            coefficient=power*real(wp.static(root_coefficients[j]))
            angular[j]=fma(kappa,coefficient,-b*b*previous)
            previous=coefficient
            power*=r2
        angular[wp.static(outer_terms)]=-b*b*previous
        m0,m1=real(1.)*tip,real(.5)*tip
        if a>real(0.):
            m1=fma(real(.5)*a2,api.asinh(tip/a),m1)
        moments=radial_moments(real(0.))
        if wp.static(proximal_start==1):
            moments[0]=m1
        for j in range(wp.static(2-proximal_start),wp.static(2*outer_terms+1)):
            n=real(wp.static(j+proximal_start))
            next=fma(n*a2,m0,tip)/(n+real(1.))
            moments[j]=next
            m0,m1=m1,next
        value=real(0.)
        for j in range(wp.static(proximal_degree-proximal_start+1)):
            total=real(0.)
            for k in range(wp.static(outer_terms+1)):
                total=fma(angular[k],moments[wp.static(2*k)],total)
            value=fma(real(wp.static(proximal_coefficients[j])),total,value)
            n=real(wp.static(j+2*outer_terms+proximal_start+1))
            next=fma(n*a2,moments[wp.static(2*outer_terms-1)],tip)/(n+real(1.))
            for k in range(wp.static(2*outer_terms)):
                moments[k]=moments[wp.static(k+1)]
            moments[wp.static(2*outer_terms)]=next
        return value*real(wp.static(proximal_endpoint**(proximal_start-2)*(proximal_endpoint/eta)**2))*ratio

    def panel_nodes():
        xs=(proximal_endpoint,.078125,.15625,.34375,1.)
        return tuple(((a+b)*.5,(b-a)*.5) for a,b in zip(xs,xs[1:]))

    near_nodes=panel_nodes()

    @wp.func
    def near_surface(gap:real,signed_gap:real,outer:real):
        b=real(proximal_endpoint)
        radial=wp.sqrt((b-gap)*(b+gap)*(outer-b)*(outer+b))
        phi=wp.atan2(radial,fma(signed_gap,outer,b*b))
        subtract=real(0.)
        if wp.static(base):
            subtract=proximal(gap,signed_gap,outer)
        else:
            subtract=small_proximal(gap,signed_gap,outer)
        flux=fma(primitive(real(0.),real(1.)),phi,-subtract)
        for i in range(wp.static(len(near_nodes))):
            middle=real(wp.static(near_nodes[i][0]))
            half=real(wp.static(near_nodes[i][1]))
            flux+=upper_panel(gap,signed_gap,outer,middle,half,real(1.)-middle,real(0.))
        return flux

    @wp.func
    def first_interval(gap:real,signed_gap:real,outer:real,upper:real):
        half=real(.5)*(upper-gap)
        middle=gap+half
        return lower_panel(gap,signed_gap,outer,middle,half,real(1.)-middle,real(0.))

    @wp.func
    def last_interval(gap:real,signed_gap:real,outer:real,lower:real):
        half=real(.5)*(real(1.)-lower)
        return upper_panel(gap,signed_gap,outer,real(1.)-half,half,half,real(0.))

    @wp.func
    def overlap(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        outer=radius+distance
        value=real(0.)
        if gap<real(.03125):
            return real(wp.static(-2.*normal))*near_surface(gap,signed_gap,outer)
        elif gap>=real(.5):
            half=real(.5)*depth
            value=lower_panel(gap,signed_gap,outer,real(1.)-half,half,half,real(0.))
        elif gap>=real(.125):
            split=wp.sqrt(gap)
            value=first_interval(gap,signed_gap,outer,split)+last_interval(gap,signed_gap,outer,split)
        else:
            upper=wp.pow(gap,real(wp.static(1./3.)))
            lower=upper*upper
            half=real(.5)*(upper-lower)
            middle=lower+half
            value=first_interval(gap,signed_gap,outer,lower)
            value+=upper_panel(gap,signed_gap,outer,middle,half,real(1.)-middle,real(0.))
            value+=last_interval(gap,signed_gap,outer,upper)
        if signed_gap<real(0.):
            value+=real(pi)*primitive(real(0.),real(1.))
        return real(wp.static(-2.*normal))*value

    @wp.func
    def origin_primitive(radius:real):
        # This branch is evaluated for radius >= 1/8 (or 1/4 in the
        # half-support cubic chart), so (eta/radius)^2 <= .16.
        z=radius/real(eta)
        s=(real(1.)/z)*(real(1.)/z)
        previous=z*wp.atan(z)
        current=real(.5)*wp.log(fma(z,z,real(1.)))
        if wp.static(radial_order==3):
            next=fma(-s,previous,real(1.))
            previous,current=current,next
        power=api.power(radius,wp.static(radial_order-1))
        total=real(0.)
        for k in range(wp.static(len(radial_coeffs))):
            next=fma(-s,previous,real(wp.static(1./(radial_order+k-1))))
            total=fma(real(wp.static(radial_coeffs[k]))*power,next,total)
            previous,current=current,next
            power*=radius
        return total

    @wp.func
    def centered(radius:real):
        full=primitive(real(0.),real(1.))
        if radius<real(1.):
            if wp.static(not base):
                if radius<=real(.5):
                    full=origin_primitive(radius)
                else:
                    full-=primitive(radius,real(1.)-radius)
            else:
                full-=primitive(radius,real(1.)-radius)
        return real(wp.static(-2.*pi*normal))*full

    centre_degree=12 if fp32 else 22

    @wp.func
    def nearly_centered(radius:real,distance:real):
        mean2=fma(radius,radius,distance*distance)
        mean=wp.sqrt(mean2)
        eta2=real(.0025)
        q=mean2+eta2
        spread=(real(2.)*radius*distance)/mean2
        deficit=real(1.)-mean
        first=primitive(real(0.),real(1.))-primitive(mean,deficit)
        f=first/mean2
        value=real(pi)*radius*f
        b1,b15,b2,b25=real(1.),real(1.),real(1.),real(1.)
        p=deficit*deficit*deficit
        power=spread
        previous,current=real(pi),real(0.)
        for j in range(1,wp.static(centre_degree+1)):
            n=real(j)
            f=fma(-(real(.5)*mean2/q)/n,p,f)
            following=(n/(n+real(1.)))*previous
            flux=fma(current,radius,-following*distance)
            value=fma(power*f,flux,value)
            previous,current=current,following
            m=n-real(1.)
            b1*=(m-real(1.))/n
            b15*=(m-real(1.5))/n
            b2*=(m-real(2.))/n
            b25*=(m-real(2.5))/n
            coefficient=fma(-mean*mean2,b25,
                        fma(real(3.)*mean2,b2,fma(real(-3.)*mean,b15,b1)))
            p=fma(mean2/q,p,coefficient)
            power*=spread
        return real(wp.static(-2.*normal))*radius*value

    radial_terms=len(radial_coeffs)
    radial_profile=wp.types.vector(length=radial_terms,dtype=real)

    @wp.func
    def higher_nearly_centered(radius:real,distance:real):
        # Work in x=1-rho²/mean². The support-radius Green primitive divides
        # by 1-x and the regularized radial profile divides by Q0-mean²*x.
        mean2=fma(radius,radius,distance*distance)
        mean=wp.sqrt(mean2)
        deficit=real(1.)-mean
        variation=(real(2.)*radius*distance)/mean2
        q=mean2+real(eta2)
        ratio=mean2/q
        enclosed=real(0.)
        if mean<=real(.5):
            enclosed=origin_primitive(mean)
        else:
            enclosed=primitive(real(0.),real(1.))-primitive(mean,deficit)
        flux=enclosed/mean2
        value=real(pi)*radius*flux
        b0,b1,b2=real(wp.static(shape[0])),real(wp.static(shape[1])),real(wp.static(shape[2]))
        p=api.power(mean,wp.static(radial_order-1))*api.power(deficit,wp.static(depth_order))
        p*=fma(mean,fma(b2,mean,b1),b0)
        numerator=radial_profile(real(0.))
        power=api.power(mean,wp.static(radial_order-1))
        for i in range(wp.static(radial_terms)):
            numerator[i]=real(wp.static(radial_coeffs[i]))*power
            power*=mean
        power=variation
        previous,current=real(pi),real(0.)
        for j in range(1,wp.static(centre_degree+1)):
            n=real(j)
            flux=fma(-real(.5)/(q*n),p,flux)
            following=(n/(n+real(1.)))*previous
            value=fma(power*flux,fma(current,radius,-following*distance),value)
            previous,current=current,following
            next=real(0.)
            for i in range(wp.static(radial_terms)):
                exponent=real(wp.static(.5*(i+radial_order-1)))
                numerator[i]*=(n-real(1.)-exponent)/n
                next+=numerator[i]
            p=fma(ratio,p,next)
            power*=variation
        return real(wp.static(-2.*normal))*radius*value

    @wp.func
    def small_overlap(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        outer=radius+distance
        if outer<=real(1.) and distance<=real(.125)*radius:
            if wp.static(base):
                return nearly_centered(radius,distance)
            else:
                return higher_nearly_centered(radius,distance)
        if gap>=real(.5) and depth<=real(.2)*(outer-gap):
            half=real(.5)*depth
            value=lower_panel(gap,signed_gap,outer,real(1.)-half,half,half,real(0.))
            if signed_gap<real(0.):
                value+=real(pi)*primitive(real(0.),real(1.))
            return real(wp.static(-2.*normal))*value
        cap=wp.min(real(1.),outer)
        bridge=real(.5)*(outer+gap)
        start,value=real(0.),real(0.)
        if gap<real(.03125):
            start=real(proximal_endpoint)
            radial=wp.sqrt((start-gap)*(start+gap)*(outer-start)*(outer+start))
            phi=wp.atan2(radial,fma(signed_gap,outer,start*start))
            value=fma(primitive(real(0.),real(1.)),phi,-small_proximal(gap,signed_gap,outer))
        else:
            start=wp.min(cap,wp.min(real(1.75)*gap,bridge))
            value=first_interval(gap,signed_gap,outer,start)
            if signed_gap<real(0.):
                value+=real(pi)*primitive(real(0.),real(1.))
        stop=wp.min(bridge,cap)
        for j in range(8):
            if start>=stop:
                break
            end=wp.min(stop,fma(real(1.5),start-gap,start))
            half=real(.5)*(end-start)
            middle=start+half
            value+=upper_panel(gap,signed_gap,outer,middle,half,real(1.)-middle,real(0.))
            start=end
        if start<cap:
            half=real(.5)*(outer-start)
            middle=outer-half
            value+=mirrored_panel(gap,signed_gap,outer,middle,half,real(1.)-middle,cap)
        return real(wp.static(-2.*normal))*value

    return overlap,centered,small_overlap
