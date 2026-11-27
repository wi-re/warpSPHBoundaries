"""First- and second-order Cartesian moments of the disc projected tensor."""
from functools import lru_cache
from math import comb, pi, sqrt

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def alpha_harmonics(precision,first,second,kind='w2'):
    api=functions(precision)
    real=api.real
    fma=circle_functions(precision).fma
    result=wp.vec4 if precision=='float32' else wp.vec4d
    degree=28 if precision=='float32' else 53
    base_tensor=not (first or second)
    cubic=kind=='cubic'
    depth_order,shape,normal={
        'w2':(3,(1,),140./pi),
        'w4':(5,(1,5),168./pi),
        'w6':(7,(1,7,16),1716./(7*pi)),
        'cubic':(2,(1,),240./(7*pi)),
    }[kind]
    poly_degree=max(5,depth_order+len(shape)-1+(2 if base_tensor else 6 if second else 4))
    poly=wp.types.vector(length=poly_degree+1,dtype=real)
    proximal=.03125
    levels=5 if precision=='float32' else 8
    near_shape=tuple(sum(shape[j]*(-1)**(k-j)*comb(depth_order,k-j)
                         for j in range(len(shape)) if 0<=k-j<=depth_order)*proximal**k
                     for k in range(depth_order+len(shape)))
    near_size=len(near_shape)
    angular_polynomial=wp.types.vector(length=near_size,dtype=real)
    radial=wp.types.vector(length=2*levels+near_size+4,dtype=real)

    @wp.func
    def affine(p:poly,intercept:real,slope:real):
        out=p*intercept
        for i in range(1,wp.static(poly_degree+1)):
            out[i]=fma(slope,p[wp.static(i-1)],out[i])
        return out

    @wp.func
    def quadratic(p:poly,intercept:real,slope:real,second_order:real):
        out=p*intercept
        out[1]=fma(slope,p[0],out[1])
        for i in range(2,wp.static(poly_degree+1)):
            out[i]=fma(slope,p[wp.static(i-1)],fma(second_order,p[wp.static(i-2)],out[i]))
        return out

    def make_panel(endpoint):
        root_degree=3 if endpoint!=0 else 4
        count=root_degree+1
        state_type=wp.types.vector(length=count,dtype=real)

        @wp.func
        def beta(n:int,prev:real,threshold:real):
            if wp.static(endpoint!=0):
                return (real(wp.static(2*sqrt(2.)))-threshold-real(n)*prev)/(real(n)+real(1.5))
            if n%2==0:
                return real(2.)/(real(n)+real(1.))
            return real(0.)

        @wp.func
        def panel(g:real,L:real,m:real,b:real,kappa:real,cap:real):
            left,near,right,far=m-g,m+g,L-m,L+m
            step=b
            if wp.static(endpoint==1):
                step=-b
            root=poly(real(0.))
            root[0]=real(1.)
            root=affine(affine(root,real(1.),step/near),real(1.),step/far)
            scale=near*far
            if wp.static(endpoint!=-1):
                root=affine(root,real(1.),step/left)
                scale*=left
            else:
                scale*=b
            if wp.static(endpoint!=1):
                root=affine(root,real(1.),-step/right)
                scale*=right
            else:
                scale*=b
            inverse=step/m
            den=affine(root,real(1.),inverse)
            inverse_power=real(1.5)
            if wp.static(cubic):
                inverse_power=real(2.5)
            num=poly(real(0.))
            for j in range(wp.static(count)):
                num[j]=fma(real(.5)*real(wp.static(j+1)),den[wp.static(j+1)],-inverse_power*inverse*root[j])

            f=poly(real(0.))
            f[0]=real(1.)
            for i in range(wp.static(depth_order)):
                f=affine(f,real(1.)-m,-step)
            if wp.static(kind=='w4'):
                f=affine(f,fma(real(5.),m,real(1.)),real(5.)*step)
            elif wp.static(kind=='w6'):
                P=fma(m,fma(real(16.),m,real(7.)),real(1.))
                slope=step*fma(real(32.),m,real(7.))
                f=quadratic(f,P,slope,real(16.)*b*b)
            if wp.static(base_tensor):
                square=quadratic(f,fma(m,m,kappa),real(2.)*m*step,b*b)
            else:
                square=quadratic(f,m*m,real(2.)*m*step,b*b)
                chord=affine(affine(affine(affine(f,left,step),near,step),right,-step),far,step)
            if wp.static(second):
                q0=fma(m,m,kappa)
                q1=real(2.)*m*step
                second_square=quadratic(square,q0,q1,b*b)
                second_chord=quadratic(chord,q0,q1,b*b)

            moments=poly(real(0.))
            x0,threshold=real(0.),real(0.)
            if wp.static(endpoint==1):
                x0=(m-cap)/b
                ratio=wp.max(real(0.),(L-cap)/b)
                threshold=ratio*wp.sqrt(ratio)
            prev=real(0.)
            for j in range(wp.static(poly_degree+1)):
                prev=beta(j,prev,threshold)
                moments[j]=prev
                threshold*=x0
            total=result(real(0.))
            if wp.static(first or base_tensor):
                total[0]=wp.dot(square,moments)
            if wp.static(first):
                total[1]=wp.dot(chord,moments)
            if wp.static(second):
                total[2]=wp.dot(second_square,moments)
                total[3]=wp.dot(second_chord,moments)
            state=state_type(real(0.))
            state[0]=real(1.)
            n=int(1)
            while n<=wp.static(degree):
                coefficient=real(0.)
                for i in range(wp.static(count)):
                    factor=fma(real(wp.static(i+1))-real(n),den[wp.static(i+1)],num[i])
                    coefficient=fma(factor,state[i],coefficient)
                coefficient/=real(n)
                for i in range(wp.static(count-1)):
                    j=wp.static(count-i-1)
                    state[j]=state[wp.static(j-1)]
                state[0]=coefficient
                for j in range(wp.static(poly_degree)):
                    moments[j]=moments[wp.static(j+1)]
                prev=beta(n+wp.static(poly_degree),prev,threshold)
                threshold*=x0
                moments[wp.static(poly_degree)]=prev
                if wp.static(first or base_tensor):
                    total[0]=fma(coefficient,wp.dot(square,moments),total[0])
                if wp.static(first):
                    total[1]=fma(coefficient,wp.dot(chord,moments),total[1])
                if wp.static(second):
                    total[2]=fma(coefficient,wp.dot(second_square,moments),total[2])
                    total[3]=fma(coefficient,wp.dot(second_chord,moments),total[3])
                n+=1
            factor=b*wp.sqrt(scale)/m
            if wp.static(cubic):
                factor/=m
            return factor*total

        return panel

    lower,regular,upper=make_panel(-1),make_panel(0),make_panel(1)

    @wp.func
    def cubic_proximal(m:radial,k:int,a:real,tip:real,angle:real,hyperbolic:real):
        a2=a*a
        inverse_mass=real(0.)
        if k==0:
            inverse_mass=a2*hyperbolic
        else:
            inverse_mass=a2*m[k-1]
        inverse_cubic=real(0.)
        if k==0:
            inverse_cubic=a2*tip
        elif k==1:
            inverse_cubic=a2*a*angle
        elif k==2:
            inverse_cubic=a2*a2*hyperbolic
        else:
            inverse_cubic=a2*a2*m[k-3]
        trace=m[k+1]-inverse_mass
        cross=fma(real(-2.),inverse_mass,m[k+1])+inverse_cubic
        trace2=fma(-a2,m[k+1],m[k+3])
        cross2=fma(real(-2.)*a2,m[k+1],fma(a2,inverse_mass,m[k+3]))
        return result(trace,cross,trace2,cross2)

    @wp.func
    def proximal_panel(g:real,L:real,kappa:real):
        # The squared-radius substitution removes both proximal roots.
        # The rank-four correction also uses t^4/rho^2. Its only poles
        # are elementary atan/asinh seeds with factors a^3 and a^4.
        b=real(proximal)
        a=g/b
        a2=a*a
        a4=a2*a2
        t=wp.sqrt((real(1.)-a)*(real(1.)+a))
        m=radial(real(0.))
        m[0]=t
        m[1]=real(.5)*t
        correction0,correction1=real(0.),real(0.)
        cubic_atan,cubic_asinh=real(0.),real(0.)
        angle,hyperbolic=real(0.),real(0.)
        if a>real(0.):
            hyperbolic=api.asinh(t/a)
            if wp.static(cubic and not base_tensor):
                angle=wp.atan2(t,a)
            m[1]=fma(real(.5)*a2,hyperbolic,m[1])
            if wp.static(cubic):
                cubic_atan=a*wp.atan2(t,a)
                cubic_asinh=a2*hyperbolic
                correction0=hyperbolic-t
            elif wp.static(base_tensor):
                correction0=a*wp.atan2(t,a)
                correction1=a2*hyperbolic
            else:
                correction0=a*a2*wp.atan2(t,a)
                correction1=a4*hyperbolic
        for i in range(2,wp.static(2*levels+near_size+4)):
            n=real(i)
            m[i]=fma(n*a2,m[int(i)-int(2)],t)/(n+real(1.))
        near_profile=angular_polynomial(real(0.))
        for j in range(wp.static(near_size)):
            near_profile[j]=real(wp.static(near_shape[j]))
        square,product=real(1.),real(1.)
        variance=(b/L)*(b/L)
        value=result(real(0.))
        for i in range(wp.static(levels)):
            T,C=real(0.),real(0.)
            T2,C2=real(0.),real(0.)
            for j in range(wp.static(near_size)):
                k=2*int(i)+int(j)
                f=near_profile[j]
                a0=fma(-a2,m[k],m[k+2])
                a1=fma(-a2,m[k+2],m[k+4])
                opposite=real(0.)
                if k==0:
                    opposite=correction0
                elif k==1:
                    opposite=correction1
                else:
                    if wp.static(base_tensor):
                        opposite=a2*m[k-2]
                    else:
                        opposite=a4*m[k-2]
                if wp.static(cubic and base_tensor):
                    ordinary=real(0.)
                    weighted=real(0.)
                    if k==0:
                        ordinary=m[1]-cubic_asinh
                        weighted=correction0
                    else:
                        ordinary=fma(-a2,m[k-1],m[k+1])
                        if k==1:
                            weighted=m[0]-cubic_atan
                        elif k==2:
                            weighted=m[1]-cubic_asinh
                        else:
                            weighted=fma(-a2,m[k-3],m[k-1])
                    T=fma(f,fma(kappa,weighted,b*b*ordinary),T)
                elif wp.static(cubic):
                    local=cubic_proximal(m,k,a,t,angle,hyperbolic)
                    T=fma(f,local[0],T)
                    C=fma(f,local[1],C)
                    if wp.static(second):
                        T2=fma(f,local[2],T2)
                        C2=fma(f,local[3],C2)
                elif wp.static(base_tensor):
                    T=fma(f,fma(kappa,m[k]-opposite,b*b*a0),T)
                else:
                    c0=fma(real(-2.)*a2,m[k],m[k+2])+opposite
                    c1=fma(real(-2.)*a2,m[k+2],fma(a4,m[k],m[k+4]))
                    T=fma(f,a0,T)
                    C=fma(f,c0,C)
                    if wp.static(second):
                        T2=fma(f,a1,T2)
                        C2=fma(f,c1,C2)
            if wp.static(base_tensor):
                value[0]=fma(square,T,value[0])
            if wp.static(first):
                value[0]=fma(square,T,value[0])
                value[1]=fma(product,C,value[1])
            if wp.static(second):
                value[2]=fma(square,fma(kappa,T,b*b*T2),value[2])
                value[3]=fma(product,fma(kappa,C,b*b*C2),value[3])
            n=real(i)
            square*=variance*(n-real(.5))/(n+real(1.))
            product*=variance*(n-real(1.5))/(n+real(1.))
        seed=b*b*b*L
        if wp.static(cubic and base_tensor):
            seed=L
        elif wp.static(cubic):
            seed=b*b*L
        elif wp.static(base_tensor):
            seed=b*L
        extra=seed*L*L
        return wp.cw_mul(value,result(seed,extra,seed,extra))

    @wp.func
    def harmonics(radius:real,distance:real,gap:real,depth:real):
        g=wp.abs(gap)
        L=radius+distance
        kappa=gap*L
        value=result(real(0.))
        span=real(2.)*wp.min(radius,distance)
        cap=wp.min(real(1.),L)
        if g>=cap:
            return result(real(0.))
        if g>=real(.5) and (radius>=real(1.) or depth<=real(.2)*span):
            half=real(.5)*depth
            value=lower(g,L,real(1.)-half,half,kappa,real(0.))
        else:
            position=real(proximal)
            bridge=real(1.)
            if radius<real(1.) and fma(radius,radius,distance*distance)<real(1.):
                bridge=real(.5)*(L+g)
            stop=wp.min(bridge,cap)
            if g<real(proximal)*real(.75):
                value=proximal_panel(g,L,kappa)
            else:
                position=wp.min(stop,real(1.75)*g)
                half=real(.5)*(position-g)
                value=lower(g,L,g+half,half,kappa,real(0.))
            for j in range(9):
                if position>=stop:
                    break
                endpoint=wp.min(stop,fma(real(1.5),position-g,position))
                half=real(.5)*(endpoint-position)
                value+=regular(g,L,position+half,half,kappa,real(0.))
                position=endpoint
            if position<cap:
                half=real(.5)*(L-position)
                value+=upper(g,L,L-half,half,kappa,cap)
        base=real(wp.static(-normal))/distance
        d2=distance*distance
        if wp.static(base_tensor):
            return result(base*value[0]/(real(2.)*distance),real(0.),real(0.),real(0.))
        return wp.cw_mul(value,result(base,base/(real(12.)*d2),
                                     base/(real(2.)*distance),-base/(real(4.)*d2*distance)))

    return harmonics
