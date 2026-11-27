"""Selected-type boundary moments for resolved quadratic Hessians."""

from fractions import Fraction
from functools import lru_cache
from math import comb, pi, sqrt

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def slope_moments(precision,kernel,moment_count=None):
    api=functions(precision)
    real=api.real
    fma=circle_functions(precision).fma
    value_profile=kernel.endswith('_value')
    powered=kernel.endswith('_power5')
    cubic=kernel.startswith('cubic')
    powered_cubic=cubic and powered
    # Carry the high support-deficit power in the root recurrence when
    # its chart meets the selected-precision accuracy budget.
    folded=powered and not cubic and (precision=='float64' or kernel=='w2_power5')
    if powered and not cubic:
        from ._disc_powered_mass import _powers, _multiply
        p,base,slope={
            'w2_power5':(19,(1,4),(1,)),
            'w4_power5':(29,(1,6,Fraction(35,3)),(1,5)),
            'w6_power5':(39,(1,8,25,32),(1,7,16)),
        }[kernel]
        profile=_multiply(_powers(base,4)[-1],slope)
    elif value_profile:
        p,profile={'w2_value':(4,(1,4)),'w4_value':(6,(1,6,Fraction(35,3))),
                   'w6_value':(8,(1,8,25,32)),'cubic_value':(3,(1,))}[kernel]
    else:
        p,profile={'w2':(3,(1,)),'w4':(5,(1,5)),'w6':(7,(1,7,16)),'cubic':(2,(1,)),'cubic_power5':(14,(1,))}[kernel]
    if moment_count is None:
        moment_count=3 if powered else 5
    order=(0 if folded else p)+len(profile)+2*(moment_count-1)
    if value_profile and cubic:
        order=max(order,13)
    # The proximal interval is at most 1/32 of support. Terms above
    # degree 24 can be omitted on this chart at both selected precisions.
    near_order=13 if powered_cubic else (3 if value_profile else 1) if cubic else min(24,p+len(profile)-1)
    head=min(8,len(profile)-1)
    tail=len(profile)-1-head
    near_cut=.03125
    degree=(24 if precision=='float32' else 51)+(p if folded else 0)
    levels=5 if precision=='float32' else 8
    near_profile=tuple(near_cut**j*float(sum(a*(-1)**(j-i)*comb(p,j-i)
                                    for i,a in enumerate(profile) if 0<=j-i<=p))
                       for j in range(near_order+1))
    if cubic:
        near_profile=(.5,0.,-3.*near_cut**2,3.*near_cut**3) if value_profile else (2.,-3.*near_cut)
    if powered_cubic:
        from ._disc_powered_mass import _powers, _multiply, _radial_profile
        inner=_powers((Fraction(1,2),0,-3,3),4)[-1]
        polynomial=_multiply((2,-3),inner)
        near_profile=tuple(float(a)*near_cut**j for j,a in enumerate(polynomial))
        _,outer_inner,_=_radial_profile('cubic_inner')
        deficit=tuple((-1)**j*sum(a*comb(i,j) for i,a in enumerate(outer_inner) if i>=j)
                      for j in range(len(outer_inner)))
        # If Delta=(1-u)^3 B(u), then rho*(F_outer-F_inner) is
        # (2/15)*(1-u)^2*[3B-(1-u)B'] in u=2*rho.
        correction_coefficients=tuple(float(Fraction(2,15)*(3+j)*a) for j,a in enumerate(deficit))
    result_type=wp.types.vector(length=moment_count,dtype=real)
    poly=wp.types.vector(length=order+1,dtype=real)
    near_terms=near_order+2*(moment_count-1)+1
    near=wp.types.vector(length=near_terms+2*levels,dtype=real)
    near_poly=wp.types.vector(length=near_order+1,dtype=real)
    state=wp.types.vector(length=5 if folded else 4,dtype=real)

    @wp.func
    def affine(shape:poly,constant:real,linear:real):
        value=shape*constant
        for i in range(1,wp.static(order+1)):
            value[i]=fma(linear,shape[i-1],value[i])
        return value

    def make_panel(endpoint,profile_kind=kernel):
        root_count=3 if endpoint else 4
        count=root_count+int(folded)

        @wp.func
        def beta(index:int,prior:real):
            if wp.static(endpoint):
                return (real(wp.static(sqrt(2.)))-real(index)*prior)/(real(index)+real(.5))
            if index%2==0:
                return real(2.)/real(index+1)
            return real(0.)

        @wp.func
        def panel(g:real,L:real,outer:real,extent:real,c:real,b:real,deficit:real):
            right=outer+deficit
            product=(c+g)*right*(L+c)
            root=poly(real(0.))
            root[0]=real(1.)
            root=affine(affine(affine(root,real(1.),b/(c+g)),
                               real(1.),-b/right),real(1.),b/(L+c))
            if wp.static(endpoint):
                product*=b
            else:
                product*=c-g
                root=affine(root,real(1.),b/(c-g))
            shape=poly(real(0.))
            if wp.static(profile_kind=='cubic_inner'):
                shape[0]=c
                shape[1]=b
                if wp.static(not value_profile):
                    shape=affine(shape,fma(real(-3.),c,real(2.)),real(-3.)*b)
                if wp.static(powered_cubic or value_profile):
                    c2=c*c
                    b2=b*b
                    s0=fma(real(3.)*(c-real(1.)),c2,real(.5))
                    s1=(real(9.)*c-real(6.))*c*b
                    s2=fma(real(9.),c,real(-3.))*b2
                    s3=real(3.)*b2*b
                    for _ in range(wp.static(1 if value_profile else 4)):
                        prior_shape=shape
                        shape=prior_shape*s0
                        shape[1]=fma(s1,prior_shape[0],shape[1])
                        shape[2]=fma(s2,prior_shape[0],fma(s1,prior_shape[1],shape[2]))
                        for j in range(3,wp.static(order+1)):
                            shape[j]=fma(s3,prior_shape[j-3],fma(s2,prior_shape[j-2],fma(s1,prior_shape[j-1],shape[j])))
            elif wp.static(profile_kind=='cubic_correction'):
                shape[0]=real(1.)
                if wp.static(powered_cubic):
                    shape[0]=real(wp.static(correction_coefficients[-1]))
                    for j in range(wp.static(len(correction_coefficients)-1)):
                        shape=affine(shape,real(2.)*b,real(-2.)*b)
                        shape[0]+=real(wp.static(correction_coefficients[-2-j]))
                if wp.static(value_profile):
                    shape[0]=real(.5)*c
                    shape[1]=real(.5)*b
                for j in range(wp.static(3 if value_profile else 2)):
                    shape=affine(shape,real(2.)*b,real(-2.)*b)
            else:
                if wp.static(profile_kind in ('cubic','cubic_power5')):
                    shape[0]=real(1.)
                else:
                    shape[0]=c
                    shape[1]=b
                if wp.static((not powered or cubic) and not value_profile):
                    for j in range(wp.static(p)):
                        shape=affine(shape,deficit,-b)
                if wp.static((powered and not cubic) or value_profile):
                    base=poly(real(0.))
                    base[0]=real(wp.static(float(profile[-1])))
                    for i in range(wp.static(head)):
                        base=affine(base,c,b)
                        base[0]+=real(wp.static(float(profile[len(profile)-2-i])))
                    for i in range(wp.static(tail)):
                        base=affine(base,c,b)
                        base[0]+=real(wp.static(float(profile[tail-1-i])))
                    shape=affine(base,c,b)
                    if wp.static(not folded):
                        for i in range(wp.static(p)):
                            shape=affine(shape,deficit,-b)
                elif wp.static(profile_kind=='w4'):
                    shape=affine(shape,fma(real(5.),c,real(1.)),real(5.)*b)
                elif wp.static(profile_kind=='w6'):
                    current=shape*fma(fma(real(16.),c,real(7.)),c,real(1.))
                    slope=fma(real(32.),c,real(7.))*b
                    curvature=real(16.)*b*b
                    current[1]=fma(slope,shape[0],current[1])
                    for j in range(2,wp.static(order+1)):
                        current[j]=fma(slope,shape[j-1],fma(curvature,shape[j-2],current[j]))
                    shape=current
            a0=(c-g)/extent
            a1=b/extent
            if wp.static(endpoint):
                a0=a1
            p0=shape
            p1=affine(affine(p0,a0,a1),c+g,b)
            p2=affine(affine(p1,a0,a1),c+g,b)
            if wp.static(moment_count>=4):
                p3=affine(affine(p2,a0,a1),c+g,b)
            if wp.static(moment_count>=5):
                p4=affine(affine(p3,a0,a1),c+g,b)
            if wp.static(moment_count>=6):
                p5=affine(affine(p4,a0,a1),c+g,b)
            if wp.static(moment_count>=7):
                p6=affine(affine(p5,a0,a1),c+g,b)
            if wp.static(moment_count==8):
                p7=affine(affine(p6,a0,a1),c+g,b)
            moments=poly(real(0.))
            previous=real(0.)
            for j in range(wp.static(order+1)):
                previous=beta(j,previous)
                moments[j]=previous
            if wp.static(moment_count==3):
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments))
            elif wp.static(moment_count==4):
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments),wp.dot(p3,moments))
            elif wp.static(moment_count==5):
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments),
                         wp.dot(p3,moments),wp.dot(p4,moments))
            elif wp.static(moment_count==6):
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments),
                         wp.dot(p3,moments),wp.dot(p4,moments),wp.dot(p5,moments))
            elif wp.static(moment_count==7):
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments),
                         wp.dot(p3,moments),wp.dot(p4,moments),wp.dot(p5,moments),wp.dot(p6,moments))
            else:
                out=result_type(wp.dot(p0,moments),wp.dot(p1,moments),wp.dot(p2,moments),
                         wp.dot(p3,moments),wp.dot(p4,moments),wp.dot(p5,moments),wp.dot(p6,moments),wp.dot(p7,moments))
            den=root
            numerator=state(real(0.))
            if wp.static(folded):
                slope=-b/deficit
                den=affine(root,real(1.),slope)
                for j in range(wp.static(count)):
                    power=real(wp.static(j+1))
                    numerator[j]=fma(real(wp.static(p+.5))*slope,root[j],-real(.5)*power*den[j+1])
            series=state(real(0.))
            series[0]=real(1.)
            n=int(1)
            while n<=wp.static(degree):
                coefficient=real(0.)
                for j in range(wp.static(count)):
                    power=real(wp.static(j+1))
                    if wp.static(folded):
                        term=fma(power-real(n),den[j+1],numerator[j])
                        coefficient=fma(term,series[j],coefficient)
                    else:
                        coefficient=fma((real(.5)*power-real(n))*root[j+1],series[j],coefficient)
                coefficient/=real(n)
                for j in range(1,wp.static(count)):
                    idx=wp.static(count-j)
                    series[idx]=series[wp.static(idx-1)]
                series[0]=coefficient
                for j in range(wp.static(order)):
                    moments[j]=moments[j+1]
                previous=beta(n+wp.static(order),previous)
                moments[wp.static(order)]=previous
                out[0]=fma(coefficient,wp.dot(p0,moments),out[0])
                out[1]=fma(coefficient,wp.dot(p1,moments),out[1])
                out[2]=fma(coefficient,wp.dot(p2,moments),out[2])
                if wp.static(moment_count>=4):
                    out[3]=fma(coefficient,wp.dot(p3,moments),out[3])
                if wp.static(moment_count>=5):
                    out[4]=fma(coefficient,wp.dot(p4,moments),out[4])
                if wp.static(moment_count>=6):
                    out[5]=fma(coefficient,wp.dot(p5,moments),out[5])
                if wp.static(moment_count>=7):
                    out[6]=fma(coefficient,wp.dot(p6,moments),out[6])
                if wp.static(moment_count==8):
                    out[7]=fma(coefficient,wp.dot(p7,moments),out[7])
                n+=1
            normalization=b/wp.sqrt(product)
            if wp.static(folded):
                normalization*=api.power(deficit,wp.static(p))
            return normalization*out

        return panel

    lower,regular=make_panel(True),make_panel(False)
    if cubic:
        inner_lower=make_panel(True,'cubic_inner')
        inner_regular=make_panel(False,'cubic_inner')
        correction=make_panel(True,'cubic_correction')

    @wp.func
    def proximal(g:real,L:real,extent:real):
        b=real(near_cut)
        a=g/b
        a2=a*a
        tip=wp.sqrt((real(1.)-a)*(real(1.)+a))
        moments=near(real(0.))
        moments[0]=tip
        moments[1]=real(.5)*tip
        if a>real(0.):
            moments[1]=fma(real(.5)*a2,api.asinh(tip/a),moments[1])
        for i in range(2,wp.static(near_terms+2*levels)):
            n=real(i)
            moments[i]=fma(n*a2,moments[i-2],tip)/(n+real(1.))
        polynomial=near_poly(real(0.))
        for i in range(wp.static(near_order+1)):
            polynomial[i]=real(wp.static(near_profile[i]))
        result=result_type(real(0.))
        data=near(real(0.))
        ratio=(b/L)*(b/L)
        c=real(1.)
        for i in range(wp.static(levels)):
            for j in range(wp.static(near_terms)):
                data[j]=fma(c,moments[2*int(i)+int(j)],data[j])
            n=real(i)
            c*=ratio*(n+real(.5))/(n+real(1.))
        metric=b*b/extent
        power=real(1.)
        for m in range(wp.static(moment_count)):
            total=real(0.)
            for j in range(wp.static(near_order+1)):
                total=fma(polynomial[j],data[j],total)
            result[m]=power*total
            for j in range(wp.static(near_terms-2-2*m)):
                data[j]=fma(-a2,data[j],data[j+2])
            power*=metric
        return (b/L)*result

    @wp.func
    def moments(radius:real,distance:real,g:real,extent:real):
        value=result_type(real(0.))
        L=radius+distance
        outer=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
        if g>=real(.5):
            half=real(.5)*extent/(real(1.)+g)
            value=lower(g,L,outer,extent,real(1.)-half,half,half)
        else:
            x=real(near_cut)
            if g<real(wp.static(.75*near_cut)):
                value=proximal(g,L,extent)
            else:
                x=real(1.75)*g
                half=real(.5)*(x-g)
                if wp.static(cubic):
                    if g<real(.25):
                        value=inner_lower(g,L,outer,extent,g+half,half,real(1.)-g-half)
                    else:
                        value=lower(g,L,outer,extent,g+half,half,real(1.)-g-half)
                else:
                    value=lower(g,L,outer,extent,g+half,half,real(1.)-g-half)
            for i in range(8):
                if x>=real(1.):
                    break
                inner_panel=bool(False)
                limit=real(1.)
                if wp.static(cubic):
                    inner_panel=g<real(.25) and x<real(.5)
                    if inner_panel:
                        limit=real(.5)
                end=wp.min(limit,fma(real(1.5),x-g,x))
                half=real(.5)*(end-x)
                if wp.static(cubic):
                    if inner_panel:
                        value+=inner_regular(g,L,outer,extent,x+half,half,(real(1.)-x)-half)
                    else:
                        value+=regular(g,L,outer,extent,x+half,half,(real(1.)-x)-half)
                else:
                    value+=regular(g,L,outer,extent,x+half,half,(real(1.)-x)-half)
                x=end
            if wp.static(cubic):
                if g>=real(.25):
                    half=real(.5)*(real(.5)-g)
                    value-=correction(g,L,outer,extent,real(.5)-half,half,real(.5)+half)
        return wp.sqrt(real(4.)*radius*distance/extent)*value

    return moments


@lru_cache(None)
def cubic_power5_axes(precision):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    pair=wp.vec2 if precision=='float32' else wp.vec2d
    contracted=slope_moments(precision,'cubic_power5')
    normal=-30.*(80./(7.*pi))**5

    @wp.func
    def axes(radius:real,distance:real,gap:real,depth:real):
        absolute=wp.abs(gap)
        extent=depth*(real(1.)+absolute)
        spread=extent/distance
        eta=spread/(real(4.)*radius)
        axial=real(.5)*spread
        j=contracted(radius,distance,absolute,extent)
        radial=fma(real(2.)*eta*axial,j[2],fma(fma(real(2.)*eta,gap,-axial),j[1],-gap*j[0]))
        tangent=spread*fma(-eta,j[2],j[1])
        return (real(wp.static(normal))*wp.sqrt(radius*spread))*pair(radial,tangent)

    return axes


@lru_cache(None)
def powered_linear_hessian(precision,kernel):
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    if kernel=='w6' and precision=='float32':
        from ._disc_tensile import magnitude_function
        trace=magnitude_function(precision,'w6_power5_positive_trace',resolved=True)
        crossing=magnitude_function(precision,'w6_power5_positive_cross',resolved=True)
        transverse=magnitude_function(precision,'w6_power5_positive_transverse',resolved=True)

        @wp.func
        def positive(radius:real,distance:real,gap:real,depth:real):
            cross=crossing(radius,distance,gap,depth)
            total=trace(radius,distance,gap,depth)
            mixed=transverse(radius,distance,gap,depth)
            return vec(total,mixed,cross)

        return positive
    contracted=slope_moments(precision,kernel+'_power5',4)
    normal={
        'w2':-200.*(7./pi)**5,
        'w4':-(560./3.)*(9./pi)**5,
        'w6':-220.*(78./(7.*pi))**5,
        'cubic':-30.*(80./(7.*pi))**5,
    }[kernel]

    @wp.func
    def components(radius:real,distance:real,gap:real,depth:real):
        absolute=wp.abs(gap)
        extent=depth*(real(1.)+absolute)
        spread=extent/distance
        transverse=radius*spread
        eta=spread/(real(4.)*radius)
        axial=real(.5)*spread
        j=contracted(radius,distance,absolute,extent)
        t0=fma(-eta,j[2],j[1])
        t1=fma(-eta,j[3],j[2])
        cross=real(2.)*gap*axial
        square=axial*axial
        g2=gap*gap
        low=fma(g2,j[0],fma(cross,j[1],square*j[2]))
        high=fma(g2,j[1],fma(cross,j[2],square*j[3]))
        radial=fma(real(2.)*eta,high,-fma(extent,t0,low))
        mixed=spread*fma(gap,t0,axial*t1)
        rotate=transverse*fma(real(2.)*eta,t1,-t0)
        return (real(wp.static(normal))*wp.sqrt(transverse))*vec(radial,mixed,rotate)

    return components
