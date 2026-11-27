"""Circular first and second harmonics of the regularized Wendland Morris kernels."""
from functools import lru_cache
from math import comb, pi, sqrt

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def morris_harmonics(precision,first,second,kernel="w2"):
    api=functions(precision)
    real=api.real
    fma=circle_functions(precision).fma
    pair=wp.vec2 if precision=='float32' else wp.vec2d
    radial_order,depth_order,radial_shape,normal,eta2={
        'w2':(3,3,(1,),140./pi,.0025),
        'w4':(3,5,(1,5),168./pi,.0025),
        'w6':(3,7,(1,7,16),1716./(7*pi),.0025),
        'cubic_outer':(2,2,(1,),240./(7*pi),.0025),
        'cubic_inner':(2,2,(1,),240./(7*pi),.01),
    }[kernel]
    extra_order=len(radial_shape)-1
    radial_degree=depth_order+extra_order
    # The regular contour's rational denominator has degree six.
    shape_degree=max(6,radial_order+radial_degree+2*int(second))
    near_count=radial_degree+3+2*int(second)
    poly=wp.types.vector(length=shape_degree+1,dtype=real)
    radial_state=wp.types.vector(length=near_count,dtype=real)
    fp32=precision=='float32'
    degree=28 if fp32 else 52
    near_degree=15 if fp32 else 32
    proximal=.03125
    proximal_shape=tuple(proximal**n*sum(
        coefficient*(-1)**(n-j)*comb(depth_order,n-j)
        for j,coefficient in enumerate(radial_shape) if 0<=n-j<=depth_order)
        for n in range(radial_degree+1))

    @wp.func
    def affine(p:poly,intercept:real,slope:real):
        result=p*intercept
        for i in range(1,wp.static(shape_degree+1)):
            result[i]=fma(slope,p[wp.static(i-1)],result[i])
        return result

    @wp.func
    def rational(p:poly,q1:real,q2:real):
        result=p
        result[1]=fma(q1,p[0],p[1])
        for i in range(2,wp.static(shape_degree+1)):
            result[i]=fma(q1,p[wp.static(i-1)],fma(q2,p[wp.static(i-2)],p[i]))
        return result

    def make_panel(endpoint):
        root_degree=4 if endpoint==0 else 3
        count=root_degree+2
        even=wp.types.vector(length=count,dtype=real)

        @wp.func
        def beta(n:int,previous:real,x:real):
            if wp.static(endpoint!=0):
                return (real(wp.static(2.*sqrt(2.)))-x-real(n)*previous)/(real(n)+real(1.5))
            if n%2==0:
                return real(2.)/real(n+1)
            return real(0.)

        @wp.func
        def panel(g:real,L:real,center:real,half:real,cap:real,kappa:real):
            step=half
            if wp.static(endpoint==1):
                step=-half
            left,near,right,far=center-g,center+g,L-center,L+center
            p=poly(real(0.))
            p[0]=real(1.)
            p=affine(affine(p,real(1.),step/near),real(1.),step/far)
            factor=near*far
            if wp.static(endpoint!=-1):
                p=affine(p,real(1.),step/left)
                factor*=left
            else:
                factor*=half
            if wp.static(endpoint!=1):
                p=affine(p,real(1.),-step/right)
                factor*=right
            else:
                factor*=half
            q=fma(center,center,real(eta2))
            q1,q2=(real(2.)*center*step)/q,(half*half)/q
            den=rational(p,q1,q2)
            derivative=poly(real(0.))
            for i in range(wp.static(root_degree)):
                derivative[i]=real(.5)*real(wp.static(i+1))*p[wp.static(i+1)]
            num=rational(derivative,q1,q2)
            num[0]-=q1
            for i in range(1,wp.static(count)):
                num[i]-=fma(q1,p[i],real(2.)*q2*p[wp.static(i-1)])
            shape=poly(real(0.))
            shape[0]=real(1.)
            if wp.static(kernel=='w2'):
                for j in range(3):
                    shape=affine(affine(shape,center,step),real(1.)-center,-step)
            else:
                for j in range(wp.static(depth_order)):
                    shape=affine(shape,real(1.)-center,-step)
                for j in range(wp.static(radial_order)):
                    shape=affine(shape,center,step)
            if wp.static(extra_order==1):
                shape=affine(shape,fma(real(5.),center,real(1.)),real(5.)*step)
            if wp.static(extra_order==2):
                q0=fma(fma(real(16.),center,real(7.)),center,real(1.))
                q1=fma(real(32.),center,real(7.))*step
                q2=real(16.)*step*step
                weighted_shape=shape*q0
                weighted_shape[1]=fma(q1,shape[0],weighted_shape[1])
                for j in range(2,wp.static(shape_degree+1)):
                    weighted_shape[j]=fma(q1,shape[wp.static(j-1)],
                                           fma(q2,shape[wp.static(j-2)],weighted_shape[j]))
                shape=weighted_shape
            if wp.static(second):
                extra=fma(center,center,kappa)
                linear_term=real(2.)*center*step
                weighted=shape*extra
                weighted[1]=fma(linear_term,shape[0],weighted[1])
                for j in range(2,wp.static(shape_degree+1)):
                    weighted[j]=fma(linear_term,shape[wp.static(j-1)],
                                    fma(half*half,shape[wp.static(j-2)],weighted[j]))
            # The recent analytic moments contract the whole polynomial shape.
            threshold=real(0.)
            x0=real(0.)
            if wp.static(endpoint==1):
                x0=(center-cap)/half
                ratio=wp.max(real(0.),(L-cap)/half)
                threshold=ratio*wp.sqrt(ratio)
            moment=poly(real(0.))
            previous=real(0.)
            x=threshold
            for j in range(wp.static(shape_degree+1)):
                previous=beta(j,previous,x)
                moment[j]=previous
                x*=x0
            total=pair(real(0.))
            if wp.static(first):
                total[0]=wp.dot(shape,moment)
            if wp.static(second):
                total[1]=wp.dot(weighted,moment)
            state=even(real(0.))
            state[0]=real(1.)
            n=int(1)
            while n<=wp.static(degree):
                coefficient=real(0.)
                for i in range(wp.static(count)):
                    w=fma(real(wp.static(i+1))-real(n),den[wp.static(i+1)],num[i])
                    coefficient=fma(w,state[i],coefficient)
                coefficient/=real(n)
                for i in range(wp.static(count-1)):
                    j=wp.static(count-i-1)
                    state[j]=state[wp.static(j-1)]
                state[0]=coefficient
                for j in range(wp.static(shape_degree)):
                    moment[j]=moment[wp.static(j+1)]
                previous=beta(n+wp.static(shape_degree),previous,x)
                x*=x0
                moment[wp.static(shape_degree)]=previous
                if wp.static(first):
                    total[0]=fma(coefficient,wp.dot(shape,moment),total[0])
                if wp.static(second):
                    total[1]=fma(coefficient,wp.dot(weighted,moment),total[1])
                n+=1
            return (half*wp.sqrt(factor)/q)*total

        return panel

    lower,regular,upper=make_panel(-1),make_panel(0),make_panel(1)

    @wp.func
    def near_wall(gap:real,outer:real,kappa:real):
        # t = sqrt(rho^2-g^2)/b removes both lower roots. The remaining
        # factor is sqrt(1-k*rho^2/b^2)/(1+a*rho^2/b^2).
        b=real(proximal)
        g=gap/b
        g2=g*g
        tip=wp.sqrt((real(1.)-g)*(real(1.)+g))
        k=(b/outer)*(b/outer)
        a=real(wp.static(proximal*proximal/eta2))
        d1,d2=a-k,-a*k
        n0,n1=-real(.5)*k-a,real(.5)*a*k
        radial=radial_state(real(0.))
        radial[0]=tip
        radial[1]=real(.5)*tip
        if g>real(0.):
            radial[1]=fma(real(.5)*g2,api.asinh(tip/g),radial[1])
        p2=fma(real(2.)*g2,radial[0],tip)/real(3.)
        if wp.static(radial_order==3):
            p3=fma(real(3.)*g2,radial[1],tip)/real(4.)
            radial[0]=p2
            radial[1]=p3
        else:
            radial[0]=radial[1]
            radial[1]=p2
        for i in range(2,wp.static(near_count)):
            order=real(wp.static(i+radial_order-1))
            radial[i]=fma(order*g2,radial[wp.static(i-2)],tip)/(order+real(1.))
        previous,current=real(0.),real(1.)
        total=pair(real(0.))
        for i in range(wp.static(near_degree)):
            if wp.static(kernel=='w2'):
                T0=fma(-g2,radial[0],radial[2])
                T1=fma(-g2,radial[1],radial[3])
                T2=fma(-g2,radial[2],radial[4])
                T3=fma(-g2,radial[3],radial[5])
                power=fma(-b,b*b*T3,fma(real(3.)*b,b*T2,fma(real(-3.)*b,T1,T0)))
                if wp.static(second):
                    U0=T2
                    U1=T3
                    U2=fma(-g2,radial[4],radial[6])
                    U3=fma(-g2,radial[5],radial[7])
                    two=fma(-b,b*b*U3,fma(real(3.)*b,b*U2,fma(real(-3.)*b,U1,U0)))
                    total[1]=fma(current,fma(kappa,power,b*b*two),total[1])
            else:
                power=real(0.)
                two=real(0.)
                for j in range(wp.static(radial_degree+1)):
                    weight=real(wp.static(proximal_shape[j]))
                    lower=fma(-g2,radial[j],radial[wp.static(j+2)])
                    power=fma(weight,lower,power)
                    if wp.static(second):
                        upper=fma(-g2,radial[wp.static(j+2)],radial[wp.static(j+4)])
                        two=fma(weight,upper,two)
                if wp.static(second):
                    total[1]=fma(current,fma(kappa,power,b*b*two),total[1])
            if wp.static(first):
                total[0]=fma(current,power,total[0])
            order=real(i)
            following=fma(fma(-d1,order,n0),current,fma(-d2,order-real(1.),n1)*previous)/(order+real(1.))
            previous,current=current,following
            order=fma(real(2.),order,real(wp.static(near_count+radial_order-1)))
            r0=fma(order*g2,radial[wp.static(near_count-2)],tip)/(order+real(1.))
            r1=fma((order+real(1.))*g2,radial[wp.static(near_count-1)],tip)/(order+real(2.))
            for j in range(wp.static(near_count-2)):
                radial[j]=radial[wp.static(j+2)]
            radial[wp.static(near_count-2)]=r0
            radial[wp.static(near_count-1)]=r1
        return real(wp.static(proximal**(radial_order+2)/eta2))*outer*total

    @wp.func
    def moment(radius:real,distance:real,gap:real,depth:real):
        if distance<=real(0.) or depth<=real(0.):
            return pair(real(0.))
        g=wp.abs(gap)
        L=radius+distance
        cap=wp.min(real(1.),L)
        kappa=real(0.)
        factor=real(wp.static(-normal))/distance
        scale=pair(factor,real(0.))
        if wp.static(second):
            kappa=gap*L
            scale[1]=factor/(real(2.)*distance)
        if g>=cap:
            return pair(real(0.))
        span=real(2.)*wp.min(radius,distance)
        if g>=real(.5) and depth<=real(.2)*span:
            half=real(.5)*depth
            value=lower(g,L,real(1.)-half,half,real(0.),kappa)
            return wp.cw_mul(scale,value)
        bridge=real(.5)*(L+g)
        if wp.static(kernel!='w2'):
            if cap<L and fma(radius,radius,distance*distance)>=real(1.):
                # Keep a clipped interval in its local chart if the upper
                # circle endpoint lies beyond the active support.
                bridge=cap
        start,total=real(proximal),pair(real(0.))
        if g<real(proximal)*real(.75):
            total=near_wall(g,L,kappa)
        else:
            start=wp.min(cap,wp.min(real(1.75)*g,bridge))
            half=real(.5)*(start-g)
            total=lower(g,L,g+half,half,real(0.),kappa)
        end=wp.min(cap,bridge)
        for j in range(9):
            if start>=end:
                break
            stop=wp.min(end,fma(real(1.5),start-g,start))
            half=real(.5)*(stop-start)
            total+=regular(g,L,start+half,half,real(0.),kappa)
            start=stop
        if start<cap:
            half=real(.5)*(L-start)
            total+=upper(g,L,L-half,half,cap,kappa)
        return wp.cw_mul(scale,total)

    return moment
