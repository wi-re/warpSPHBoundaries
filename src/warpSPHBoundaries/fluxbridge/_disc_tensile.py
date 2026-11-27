"""Analytic radial contraction for supported disc gradient profiles."""
from fractions import Fraction
from functools import lru_cache
from math import comb,factorial,log,pi,prod

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


def _beta(radial_power,depth_order):
    return float(Fraction(factorial(depth_order),1)/
                 prod(radial_power+1+j for j in range(depth_order+1)))


@lru_cache(None)
def near_seed_function(precision,b,near_degree,cutoff):
    real=functions(precision).real
    fma=circle_functions(precision).fma

    @wp.func
    def near_seed(delta:real,logarithm:real,index:int,beta:real,coefficient:real,offset:real):
        s=index+2
        order=real(s)
        finite=real(1.)+real(wp.static(b/2))*delta/(order-real(1.))
        term=coefficient*delta*delta
        if s==3:
            finite=fma(real(wp.static(-b*(b+1)/16))*delta,delta,finite)
            term*=delta
        shift=logarithm+offset
        total=real(0.)
        j=int(0)
        while j<wp.static(near_degree) and wp.abs(term)>=real(cutoff)*beta:
            n=real(j)
            total=fma(term,shift,total)
            a,q=n+order-real(.5),n+order+real(wp.static(b))
            lo,hi=n+real(1.),n+order+real(1.)
            term*=(a*q)*delta/(lo*hi)
            shift+=real(1.)/a+real(1.)/q-real(1.)/lo-real(1.)/hi
            j+=1
        return fma(beta,finite,total)

    return near_seed


def _power_profile(profile,slope):
    def multiply(a,b):
        return tuple(sum(a[j]*b[i-j] for j in range(len(a)) if 0<=i-j<len(b))
                     for i in range(len(a)+len(b)-1))
    coefficients=(1,)
    for _ in range(4):
        coefficients=multiply(coefficients,profile)
    return (0.,*multiply(coefficients,slope))


@lru_cache(None)
def magnitude_function(precision, kind="w2_power5", *, trace=False, resolved=False, extended_arc=False):
    api=functions(precision)
    real=api.real
    power=api.power
    fma=circle_functions(precision).fma
    fp32=precision=='float32'
    cubic_scale=30.*(80./(7*pi))**5
    power_second=kind.endswith('_power5_second')
    first_hessian=kind.startswith('w6_power5_positive_')
    first_hessian_cross=kind=='w6_power5_positive_cross'
    first_hessian_radial=kind=='w6_power5_positive_trace'
    first_hessian_transverse=kind=='w6_power5_positive_transverse'
    power_weight=kind.endswith('_power5_first') or power_second or first_hessian
    spline_first_correction=power_weight and kind.startswith('cubic_inner')
    first_shape=()
    if first_hessian:
        from ._disc_powered_mass import _powers,_multiply
        slope=_multiply((1,7,16),_powers((1,8,25,32),4)[-1])
        derivative=_multiply((1,-1),tuple(i*a for i,a in enumerate(slope) if i))
        positive=tuple(39*a-b for a,b in zip(slope,derivative))
        profile_order=39 if first_hessian_transverse else 38
        profile_normal=78./7.
        if first_hessian_transverse:
            first_shape=tuple(map(float,(0,*slope)))
        elif first_hessian_cross:
            first_shape=tuple(map(float,positive))
        else:
            first_shape=tuple(map(float,positive))
            lower_shape=tuple(map(float,_multiply((0,1,-1),slope)))
    elif power_weight:
        from ._disc_powered_mass import _radial_profile
        profile_order,profile,profile_normal=_radial_profile(kind.split('_power5_',1)[0])
        exact_shape=(0,*profile)
        if spline_first_correction:
            exact_shape=tuple((-1)**j*sum(exact_shape[k]*comb(k,j)
                                         for k in range(j,len(exact_shape)))
                              for j in range(len(exact_shape)))
        first_shape=tuple(map(float,exact_shape))
    profile_specs={
        'w2_power5':(19,(1400./pi)*(7./pi)**4),
        'w4_power5':(29,(1680./pi)*(9./pi)**4),
        'w6_power5':(39,(17160./(7*pi))*(78./(7*pi))**4),
        'cubic_first_hessian_trace':(1,480./(7*pi)),
        'cubic_power5_outer':(14,cubic_scale),
        'cubic_power5_inner':(2,cubic_scale/4096.),
        'cubic_power5_inner_lo':(2,cubic_scale/4096.),
        'cubic_power5_inner_mid':(7,cubic_scale/4096.),
        'cubic_power5_inner_hi':(11,cubic_scale/4096.),
        'w2_second':(4,7./pi),
        'w4_second':(6,9./pi),
        'w6_second':(8,78./(7*pi)),
        'cubic_second':(3,80./(7*pi)),
        'cubic_second_gradient_trace':(2,480./(7*pi)),
        'cubic_second_gradient_cross':(2,480./(7*pi)),
        'w4_second_gradient_trace':(5,336./pi),
        'w4_second_gradient_cross':(5,336./pi),
        'w6_second_gradient_trace':(7,3432./(7*pi)),
        'w6_second_gradient_cross':(7,3432./(7*pi)),
        'w2_first_hessian_trace':(2,840./pi),
        'w2_first_hessian_cross':(2,840./pi),
        'w4_first_hessian_trace':(4,10080./pi),
        'w4_first_hessian_cross':(4,10080./pi),
        'w6_first_hessian_trace':(6,82368./(7*pi)),
        'w6_first_hessian_cross':(6,82368./(7*pi)),
        'w2_second_gradient_trace':(3,280./pi),
        'w2_second_gradient_cross':(3,280./pi),
        'w2_third_trace':(4,14./pi),
        'w2_third_cross':(4,14./pi),
        'w4_third_trace':(6,18./pi),
        'w4_third_cross':(6,18./pi),
        'w6_third_trace':(8,156./(7*pi)),
        'w6_third_cross':(8,156./(7*pi)),
        'cubic_third_trace':(3,160./(7*pi)),
        'cubic_third_cross':(3,160./(7*pi)),
        'w4_first':(6,18./pi),
        'w6_first':(8,156./(7*pi)),
        'cubic_first':(3,20./pi),
        'w4':(5,336./pi),
        'w6':(7,3432./(7*pi)),
        'cubic':(2,480./(7*pi)),
    }
    if power_weight:
        depth_order=profile_order
        normalization=(110. if first_hessian_cross else 220. if first_hessian else 1. if power_second else 2.)*(profile_normal/pi)**5
    else:
        depth_order,normalization=profile_specs[kind]
    cubic_inner=kind.startswith('cubic_power5_inner')
    powered='_power5' in kind
    high_power=power_weight or kind in ('w4_power5','w6_power5','cubic_power5_inner')
    cubic_difference=(1.,16.,110.,424.,987.,1344.,852.,-80.,-121.,496.,286.,-280.,61.)
    second_moment=kind in ('w4_second','w6_second','cubic_second')
    second_gradient='_second_gradient_' in kind and not kind.startswith('w2')
    cubic_second=kind.startswith('cubic_second')
    second_trace=second_gradient and kind.endswith('trace')
    w6_second=kind.startswith(('w6_second','w6_third'))
    higher_third='_third_' in kind and not kind.startswith('w2')
    higher_third_cross=higher_third and kind.endswith('cross')
    extended_profile=high_power or second_moment or second_gradient or higher_third
    spatial_shape=(1.,8.,25.,32.) if w6_second else (1.,6.,35./3.)
    slope_shape=(1.,7.,16.) if w6_second else (1.,5.)
    if cubic_second or kind.startswith('cubic_third'):
        spatial_shape=slope_shape=(1.,)

    first_coefficients={
        'w4_first':(0.,1.,6.,35./3.),
        'w6_first':(0.,1.,8.,25.,32.),
        'cubic_first':(0.,1.),
        'cubic_first_hessian_trace':(1.,1.),
        'w4_power5':_power_profile((1.,6.,35./3.),(1.,5.)),
        'w6_power5':_power_profile((1.,8.,25.,32.),(1.,7.,16.)),
        # Difference between the two a^4 da/dr pieces after removing
        # z^2/4096, where z = 1-2*rho. The outer continuation is larger.
        'cubic_power5_inner':cubic_difference,
        'cubic_power5_inner_lo':cubic_difference[:5],
        'cubic_power5_inner_mid':cubic_difference[5:9],
        'cubic_power5_inner_hi':cubic_difference[9:],
    }.get(kind,first_shape)
    if second_moment:
        first_coefficients=(0.,)+spatial_shape
    if second_trace:
        first_coefficients=((0.,0.) if cubic_second else (0.,0.,0.))+slope_shape
    if higher_third and not higher_third_cross:
        first_coefficients=(0.,0.,0.)+spatial_shape
    shifted=() if power_weight else tuple(tuple(first_coefficients[j]*comb(j,i) for j in range(i,len(first_coefficients)))
                                         for i in range(len(first_coefficients)))
    head=min(8,len(first_coefficients)-1)
    tail=len(first_coefficients)-1-head
    b=depth_order+1
    degree=(24 if kind=="w2_power5" else 32) if fp32 else 42
    if resolved or kind=='cubic':
        # The closest right root has reciprocal <= 1/2 on resolved arcs.
        # Retain the shorter polynomial only within that proven domain.
        degree=21 if fp32 else 33
    if extended_arc:
        degree=32 if fp32 else 46
    cutoff=1e-9 if fp32 else 1e-18
    near_degree=31 if fp32 else 70
    outer_degree=96 if fp32 else 214
    polynomial=wp.types.vector(length=degree+1,dtype=real)
    pair=wp.vec2 if fp32 else wp.vec2d
    third_cross=kind in ('w2_third_cross','w6_first_hessian_cross')
    linear_factor=6. if kind.startswith('w6_first_hessian') else 4.
    profile_size=(len(first_coefficients)+4 if first_hessian_cross or first_hessian_radial else
                  len(first_coefficients)+2 if second_moment or power_second or first_hessian_transverse else
                  6+len(spatial_shape)-1 if higher_third_cross else
                  6+len(slope_shape)-1 if second_gradient and not second_trace else
                  len(first_coefficients) if extended_profile else 7 if third_cross else 6)
    profile=wp.types.vector(length=profile_size,dtype=real)
    near_beta=(_beta(Fraction(1),depth_order),_beta(Fraction(2),depth_order))
    outer_beta=tuple(_beta(Fraction(1,2)+n,depth_order) for n in (0,1,degree+1,degree+2))
    inverse_beta=tuple(_beta(Fraction(-1,2)+n,depth_order) for n in (0,1,degree+1,degree+2))
    shifts=tuple(-2*log(2)+sum(1/(j+.5) for j in range(s-1))+
                 sum(1/j for j in range(s+1,b+s)) for s in (2,3))
    coefficient=tuple(float(Fraction((-1)**(s+1),factorial(s))*
                      prod(Fraction(2*j-1,2) for j in range(s))) for s in (2,3))

    near_seed=near_seed_function(precision,b,near_degree,cutoff)

    @wp.func
    def near_seeds(delta:real):
        # At k=1 the radicals give exact beta moments. The two neighbouring
        # continuation rows have integer exponents 2 and 3 at that endpoint.
        b0,b1=real(wp.static(near_beta[0])),real(wp.static(near_beta[1]))
        if delta==real(0.):
            return pair(b0,b1)
        logarithm=wp.log(delta)
        a=near_seed(delta,logarithm,0,b0,real(wp.static(coefficient[0])),real(wp.static(shifts[0])))
        b=near_seed(delta,logarithm,1,b1,real(wp.static(coefficient[1])),real(wp.static(shifts[1])))
        return pair(a,b)

    @wp.func
    def inverse_near_seeds(delta:real,k:real):
        # z=sqrt(y). V_j=integral_0^1 (1-z²)^j/sqrt(delta+k*z²) dz.
        # Keep each adjacent difference instead of subtracting two logs.
        current=api.asinh(wp.sqrt(k/delta))/wp.sqrt(k)
        difference=fma(-delta,current,real(1.))/(real(2.)*k)
        current-=difference
        for j in range(1,wp.static(depth_order+1)):
            n=real(2*j)
            difference=fma(n,difference,-delta*current)/((n+real(2.))*k)
            current-=difference
        return pair(real(2.)*(current+difference),real(2.)*difference)

    def outer_seed_function(inverse):
        beta=inverse_beta if inverse else outer_beta
        shift=0.5 if inverse else 1.5

        @wp.func
        def outer_seeds(k:real,high:bool):
            # Both beta rows share a binomial numerator.
            index=real(0.)
            beta0,beta1=real(wp.static(beta[0])),real(wp.static(beta[1]))
            if high:
                index=real(wp.static(degree+1))
                beta0,beta1=real(wp.static(beta[2])),real(wp.static(beta[3]))
            a,b=real(1.),real(1.)
            x,y=real(1.),real(1.)
            for j in range(1,wp.static(outer_degree+1)):
                n=real(j)
                factor=k*(n-real(wp.static(shift)))*(n+real(wp.static(depth_order)))/n
                denominator=n+index+real(wp.static(depth_order+shift))
                a*=factor/denominator
                b*=factor/(denominator+real(1.))
                x+=a
                y+=b
                if wp.abs(a)<real(cutoff):
                    break
            return pair(beta0*x,beta1*y)

        return outer_seeds

    def contraction(inverse):
        seeds=outer_seed_function(inverse)
        a=0.5 if inverse else 1.5
        b=depth_order+1
        t=-0.5 if inverse else 0.5
        first=a+t+1
        middle=a+b
        last=a+b+t+1
        # Cubic's shallower support factor needs the forward contraction
        # earlier, where the backwards seed recurrence loses low moments.
        crossover=.50 if cubic_inner or cubic_second or spline_first_correction or kind.startswith('cubic_third') or kind in ('cubic','cubic_first','cubic_first_hessian_trace') else .61 if trace else .65

        @wp.func
        def contract(p:polynomial,k:real,delta:real):
            if k>real(wp.static(crossover)):
                # Fold the recurrence into the polynomial by Clenshaw.
                low,high=real(0.),real(0.)
                for j in range(wp.static(degree-1)):
                    index=wp.static(degree-j)
                    n=real(wp.static(index-2))
                    value=p[index]+high
                    denominator=(n+real(wp.static(last)))*k
                    previous=(n+real(wp.static(a)))*delta/denominator
                    current=fma(n+real(wp.static(first)),k,-(n+real(wp.static(middle)))*delta)/denominator
                    high=fma(current,value,low)
                    low=previous*value
                moments=pair(real(0.))
                if wp.static(inverse):
                    if wp.static(powered):
                        if delta>=real(.125):
                            moments=seeds(k,False)
                        else:
                            moments=inverse_near_seeds(delta,k)
                    else:
                        moments=inverse_near_seeds(delta,k)
                elif delta<=real(.14):
                    moments=near_seeds(delta)
                else:
                    moments=seeds(k,False)
                return fma(p[1]+high,moments[1],(p[0]+low)*moments[0])

            # Descend from two high moments in the other chart.
            moments=seeds(k,True)
            low,high=moments[0],moments[1]
            ans=real(0.)
            for j in range(wp.static(degree+1)):
                offset=wp.static(degree-j)
                n=real(wp.static(offset))
                coefficient=fma(n+real(wp.static(middle)),delta,-(n+real(wp.static(first)))*k)
                current=fma((n+real(wp.static(last)))*k,high,coefficient*low)/((n+real(wp.static(a)))*delta)
                ans=fma(p[wp.static(offset)],current,ans)
                high,low=real(1.)*low,current
            return ans

        return contract

    positive_contraction=contraction(False)
    if trace:
        inverse_contraction=contraction(True)

    @wp.func
    def multiply_profile(p:profile,q0:real,q1:real,q2:real):
        output=p*q0
        output[1]=fma(p[0],q1,output[1])
        for i in range(2,wp.static(profile_size)):
            output[i]=fma(p[wp.static(i-1)],q1,fma(p[wp.static(i-2)],q2,output[i]))
        return output

    @wp.func
    def affine_profile(p:profile,intercept:real,slope:real):
        out=p*intercept
        for i in range(1,wp.static(profile_size)):
            out[i]=fma(slope,p[i-1],out[i])
        return out

    @wp.func
    def profile_polynomial(g:real,s:real,scale:real,kappa:real,radius:real,distance:real,signed_gap:real):
        # The right radical has its nearest root at y>=1 on clipped discs.
        # Beta moments damp the endpoint at that root. Multiply the Taylor
        # polynomial by the exact positive
        # coefficients of (g+s*y)*(1+4*g+4*s*y)^4.
        a,b=real(2.)*g*s/scale,s*s/scale
        p=profile(real(0.))
        if wp.static(power_weight):
            origin,step=g,s
            if wp.static(spline_first_correction):
                origin,step=real(1.)-g,-s
            p[0]=real(wp.static(first_coefficients[-1]))
            for j in range(wp.static(head)):
                p=affine_profile(p,origin,step)
                p[0]+=real(wp.static(first_coefficients[len(first_coefficients)-2-j]))
            for j in range(wp.static(tail)):
                p=affine_profile(p,origin,step)
                p[0]+=real(wp.static(first_coefficients[tail-1-j]))
            if wp.static(power_second):
                p=multiply_profile(p,fma(g,g,-kappa),real(2.)*g*s,s*s)
            if wp.static(first_hessian_transverse):
                width=s/distance
                p=multiply_profile(p,-signed_gap/distance,-(g/distance)*width,-real(.5)*width*width)
            if wp.static(first_hessian_cross or first_hessian_radial):
                length=s/distance
                u,v=real(2.)*g*length,s*length
                diameter=real(4.)*radius
                q1=diameter*u/real(6.)
                q2=fma(diameter,v,-u*u)/real(6.)
                q3=-(u*v)/real(3.)
                q4=-(v*v)/real(6.)
                q0=real(0.)
                if wp.static(first_hessian_radial):
                    q0=g*g
                    q1=fma(real(-.5),q1,real(2.)*g*s)
                    q2=fma(real(-.5),q2,s*s)
                    q3=-real(.5)*q3
                    q4=-real(.5)*q4
                out=p*q0
                for j in range(1,wp.static(profile_size)):
                    value=fma(q1,p[j-1],out[j])
                    if j>=2:value=fma(q2,p[j-2],value)
                    if j>=3:value=fma(q3,p[j-3],value)
                    if j>=4:value=fma(q4,p[j-4],value)
                    out[j]=value
                if wp.static(first_hessian_radial):
                    lower=profile(real(0.))
                    lower[0]=real(wp.static(lower_shape[-1]))
                    for j in range(wp.static(len(lower_shape)-1)):
                        lower=affine_profile(lower,g,s)
                        lower[0]+=real(wp.static(lower_shape[-2-j]))
                    out-=lower
                p=out
        elif wp.static(kind=='w2_power5'):
            c,d=real(1.)+real(4.)*g,real(4.)*s
            c2,d2=c*c,d*d
            p0,p1,p2,p3,p4=c2*c2,real(4.)*c2*c*d,real(6.)*c2*d2,real(4.)*c*d2*d,d2*d2
            p=profile(g*p0,fma(g,p1,s*p0),fma(g,p2,s*p1),fma(g,p3,s*p2),fma(g,p4,s*p3),s*p4)
        elif wp.static(kind=='w2_second'):
            a0=g*fma(real(4.),g,real(1.))
            a1=s*fma(real(8.),g,real(1.))
            a2=real(4.)*s*s
            b0=fma(g,g,-kappa)
            b1=real(2.)*g*s
            b2=s*s
            p[0]=a0*b0
            p[1]=fma(a0,b1,a1*b0)
            p[2]=fma(a0,b2,fma(a1,b1,a2*b0))
            p[3]=fma(a1,b2,a2*b1)
            p[4]=a2*b2
        elif wp.static((second_gradient and not second_trace) or higher_third_cross):
            u,v=real(2.)*g*s,s*s
            a0=scale*u
            a1=fma(-u,u,scale*v)
            a2=-real(2.)*u*v
            a3=-v*v
            if wp.static(cubic_second):
                p[1]=a0
                p[2]=a1
                p[3]=a2
                p[4]=a3
            else:
                p[1]=g*a0
                p[2]=fma(g,a1,s*a0)
                p[3]=fma(g,a2,s*a1)
                p[4]=fma(g,a3,s*a2)
                p[5]=s*a3
                shape0=fma(real(5.),g,real(1.))
                shape1=real(5.)*s
                shape2=real(0.)
                if wp.static(w6_second):
                    shape0=fma(fma(real(16.),g,real(7.)),g,real(1.))
                    shape1=fma(real(32.),g,real(7.))*s
                    shape2=real(16.)*s*s
                if wp.static(higher_third_cross):
                    if wp.static(len(spatial_shape)>1):
                        shape0,shape1=real(0.),real(0.)
                        shape2,shape3=real(0.),real(0.)
                        for i in range(wp.static(len(spatial_shape))):
                            j=wp.static(len(spatial_shape)-1-i)
                            shape3=fma(g,shape3,s*shape2)
                            shape2=fma(g,shape2,s*shape1)
                            shape1=fma(g,shape1,s*shape0)
                            shape0=fma(g,shape0,real(wp.static(spatial_shape[j])))
                        updated=p*shape0
                        updated[1]=fma(shape1,p[0],updated[1])
                        updated[2]=fma(shape2,p[0],fma(shape1,p[1],updated[2]))
                        for j in range(3,wp.static(profile_size)):
                            updated[j]=fma(shape3,p[j-3],fma(shape2,p[j-2],fma(shape1,p[j-1],updated[j])))
                        p=updated
                else:
                    p=multiply_profile(p,shape0,shape1,shape2)
        elif wp.static(kind=='w2_first_hessian_trace'):
            p[0]=g*g
            p[1]=real(2.)*g*s
            p[2]=s*s
        elif wp.static(kind in ('w2_second_gradient_trace','w2_third_trace',
                               'w4_first_hessian_trace','w6_first_hessian_trace')):
            p[0]=g*g*g
            p[1]=real(3.)*g*g*s
            p[2]=real(3.)*g*s*s
            p[3]=s*s*s
            if wp.static(kind in ('w2_third_trace','w6_first_hessian_trace')):
                constant,linear=fma(real(linear_factor),g,real(1.)),real(linear_factor)*s
                p[4]=linear*p[3]
                p[3]=fma(constant,p[3],linear*p[2])
                p[2]=fma(constant,p[2],linear*p[1])
                p[1]=fma(constant,p[1],linear*p[0])
                p[0]*=constant
        elif wp.static(kind in ('w2_first_hessian_cross','w2_second_gradient_cross','w2_third_cross',
                               'w4_first_hessian_cross','w6_first_hessian_cross')):
            # (rho^2-g^2)*(S^2-rho^2), with S^2-g^2=4RD.
            u=real(2.)*g*s
            v=s*s
            a0=scale*u
            a1=fma(-u,u,scale*v)
            a2=-real(2.)*u*v
            a3=-v*v
            if wp.static(kind=='w2_first_hessian_cross'):
                p[1]=a0
                p[2]=a1
                p[3]=a2
                p[4]=a3
            else:
                p[1]=g*a0
                p[2]=fma(g,a1,s*a0)
                p[3]=fma(g,a2,s*a1)
                p[4]=fma(g,a3,s*a2)
                p[5]=s*a3
            if wp.static(third_cross):
                constant,linear=fma(real(linear_factor),g,real(1.)),real(linear_factor)*s
                p[6]=linear*p[5]
                p[5]=fma(constant,p[5],linear*p[4])
                p[4]=fma(constant,p[4],linear*p[3])
                p[3]=fma(constant,p[3],linear*p[2])
                p[2]=fma(constant,p[2],linear*p[1])
                p[1]*=constant
        elif wp.static(bool(first_coefficients)):
            span=real(1.)
            origin,step=g,s
            if wp.static(cubic_inner):
                origin,step=s,-s
            for i in range(wp.static(len(first_coefficients))):
                value=real(0.)
                for j in range(wp.static(len(first_coefficients)-i)):
                    index=wp.static(len(first_coefficients)-i-j-1)
                    value=fma(value,origin,real(wp.static(shifted[i][index])))
                p[i]=span*value
                span*=step
            if wp.static(second_moment):
                p=multiply_profile(p,fma(g,g,-kappa),real(2.)*g*s,s*s)
        elif wp.static(kind=='w4'):
            p[0]=g*fma(real(5.),g,real(1.))
            p[1]=s*fma(real(10.),g,real(1.))
            p[2]=real(5.)*s*s
        elif wp.static(kind in ('cubic','cubic_power5_outer')):
            p[0]=real(1.)
        else:
            p[0]=g*fma(g,fma(real(16.),g,real(7.)),real(1.))
            p[1]=s*fma(g,fma(real(48.),g,real(14.)),real(1.))
            p[2]=(s*s)*fma(real(48.),g,real(7.))
            p[3]=real(16.)*s*s*s
        coeff=polynomial(real(0.))
        if wp.static(extended_profile):
            terms=profile(real(0.))
            terms[0]=real(1.)
            coeff[0]=p[0]
            for j in range(1,wp.static(degree+1)):
                n=real(j)
                next=real(0.)
                if wp.static(trace):
                    next=fma(a*(n-real(.5)),terms[0],b*(n-real(1.))*terms[1])/n
                else:
                    next=fma(a*(n-real(1.5)),terms[0],b*(n-real(3.))*terms[1])/n
                contracted=p[0]*next
                if wp.static(power_weight):
                    for i in range(1,wp.static(profile_size)):
                        k=wp.static(profile_size)-int(i)
                        old=terms[k-1]
                        contracted=fma(p[k],old,contracted)
                        terms[k]=old
                else:
                    for i in range(wp.static(profile_size-1)):
                        k=wp.static(profile_size-1-i)
                        old=terms[wp.static(k-1)]
                        contracted=fma(p[k],old,contracted)
                        terms[k]=old
                terms[0]=next
                coeff[j]=contracted
            return coeff
        s0,s1,s2,s3,s4,s5=real(1.),real(0.),real(0.),real(0.),real(0.),real(0.)
        s6=real(0.)
        coeff[0]=p[0]
        for j in range(1,wp.static(degree+1)):
            n=real(j)
            if wp.static(trace):
                next=fma(a*(n-real(.5)),s0,b*(n-real(1.))*s1)/n
            else:
                next=fma(a*(n-real(1.5)),s0,b*(n-real(3.))*s1)/n
            if wp.static(third_cross):
                s6=real(1.)*s5
            s0,s1,s2,s3,s4,s5=next,real(1.)*s0,real(1.)*s1,real(1.)*s2,real(1.)*s3,real(1.)*s4
            trailing=p[5]*s5
            if wp.static(third_cross):
                trailing=fma(p[5],s5,p[6]*s6)
            coeff[j]=fma(p[0],s0,fma(p[1],s1,fma(p[2],s2,fma(p[3],s3,fma(p[4],s4,trailing)))))
        return coeff

    @wp.func
    def magnitude(radius:real,distance:real,signed_gap:real,depth:real):
        gap=wp.abs(signed_gap)
        k=depth/(real(1.)+gap)
        delta=(real(2.)*gap)/(real(1.)+gap)
        scale=real(4.)*radius*distance
        kappa=real(0.)
        if wp.static(kind=='w2_second' or second_moment or power_second):
            kappa=-signed_gap*(radius+distance)
        p=profile_polynomial(gap,depth,scale,kappa,radius,distance,signed_gap)
        ans=positive_contraction(p,k,delta)
        normal=real(wp.static(normalization))
        if wp.static(trace):
            ans*=depth*(real(1.)+gap)
            if gap>real(0.):
                ans=fma(-real(2.)*radius*signed_gap,inverse_contraction(p,k,delta),ans)
            factor=wp.sqrt(depth/(radius*distance*(real(1.)+gap)))
            return -real(.5)*normal*power(depth,wp.static(depth_order))*factor*ans
        return normal*power(depth,wp.static(depth_order+1))*wp.sqrt((depth/distance)*radius*(real(1.)+gap))*ans

    return magnitude


@lru_cache(None)
def cubic_function(precision, *, trace=False, extended_arc=False):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    outer=magnitude_function(precision,'cubic',trace=trace,extended_arc=extended_arc)
    scale=.5 if trace else .25

    @wp.func
    def cubic(radius:real,distance:real,gap:real,depth:real):
        # The truncated half-support correction has the same radial shape
        # as the outer slope, with the appropriate moment length rescaling.
        value=outer(radius,distance,gap,depth)
        inner_depth=real(1.)-real(2.)*wp.abs(gap)
        if inner_depth>real(0.):
            inner=outer(real(2.)*radius,real(2.)*distance,real(2.)*gap,inner_depth)
            value=fma(real(wp.static(-scale)),inner,value)
        return value

    return cubic


@lru_cache(None)
def cubic_power5_function(precision):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    outer=magnitude_function(precision,'cubic_power5_outer',resolved=True)
    fp32=precision=='float32'
    if fp32:
        lo=magnitude_function(precision,'cubic_power5_inner_lo',resolved=True)
        mid=magnitude_function(precision,'cubic_power5_inner_mid',resolved=True)
        hi=magnitude_function(precision,'cubic_power5_inner_hi',resolved=True)
    else:
        inner=magnitude_function(precision,'cubic_power5_inner',resolved=True)

    @wp.func
    def cubic_power5(radius:real,distance:real,gap:real,depth:real):
        value=outer(radius,distance,gap,depth)
        inner_depth=fma(real(-2.),wp.abs(gap),real(1.))
        if inner_depth>real(0.):
            r,d,g=real(2.)*radius,real(2.)*distance,real(2.)*gap
            if wp.static(fp32):
                correction=lo(r,d,g,inner_depth)+mid(r,d,g,inner_depth)+hi(r,d,g,inner_depth)
            else:
                correction=inner(r,d,g,inner_depth)
            value=fma(real(-.25),correction,value)
        return value

    return cubic_power5
