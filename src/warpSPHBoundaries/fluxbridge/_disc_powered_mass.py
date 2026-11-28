"""Positive Green primitive for the resolved fifth-power disc mass."""

from fractions import Fraction
from functools import lru_cache
from math import comb, factorial, pi, prod, sqrt

import warp as wp

from ._disc_circle import circle_functions
from ._disc_tensile import _beta
from .wp_func import functions


def _multiply(a,b):
    return tuple(sum(a[i]*b[j-i] for i in range(len(a)) if 0<=j-i<len(b))
                 for j in range(len(a)+len(b)-1))


def _powers(profile,count):
    result=[(1,)]
    for _ in range(count):
        result.append(_multiply(result[-1],profile))
    return result


def _radial_profile(kernel):
    if kernel=='cubic_outer':
        return 15,(1,),80./7.
    if kernel=='cubic_inner':
        # The first support continuation is O=(1-u/2)^3.
        # The physical spline on this half is I=O-(1-u)^3/2.
        outer=(1,Fraction(-3,2),Fraction(3,4),Fraction(-1,8))
        inner=(Fraction(1,2),0,Fraction(-3,4),Fraction(3,8))
        a,b=_powers(outer,4),_powers(inner,4)
        products=tuple(_multiply(a[4-j],b[j]) for j in range(5))
        profile=tuple(sum(p[j] for p in products)/2 for j in range(len(products[0])))
        return 3,profile,80./7.
    order,profile,normal={
        'w2':(4,(1,4),7.),
        'w4':(6,(1,6,Fraction(35,3)),9.),
        'w6':(8,(1,8,25,32),78./7.),
    }[kernel]
    return 5*order,_powers(profile,5)[-1],normal


@lru_cache(None)
def powered_mass(precision,kernel="w2", *, complement=False):
    api=functions(precision)
    real=api.real
    fma=circle_functions(precision).fma
    power_order,coefficient,kernel_normal=_radial_profile(kernel)
    deficit_order=power_order+1
    degree=28 if precision=='float32' else 52
    near_levels=5 if precision=='float32' else 8
    near_cut=.03125
    cap_start=.675 if kernel=='cubic_inner' else .5
    primitive_order=len(coefficient)

    def beta(i,j):
        return Fraction(factorial(j),prod(i+1+k for k in range(j+1)))

    primitive=tuple(float(sum(coefficient[i-1]*comb(i,j)*beta(i-j,power_order+j)
                              for i in range(max(1,j),primitive_order+1)))
                    for j in range(primitive_order+1))
    full=float(2*pi*primitive[0])
    normal=(kernel_normal/pi)**5
    near_shape=tuple(near_cut**j*float(sum((-1)**(j-i)*comb(power_order,j-i)*coefficient[i]
                                         for i in range(len(coefficient)) if 0<=j-i<=power_order))/(j+2)
                     for j in range(26))
    cap_seed=_beta(Fraction(-1,2),deficit_order)
    cap_order=primitive_order+2
    folded=not kernel.startswith('cubic')
    panel_order=cap_order if folded else cap_order+deficit_order
    poly=wp.types.vector(length=max(7,panel_order+1),dtype=real)
    short=wp.types.vector(length=cap_order+1,dtype=real)
    head=min(primitive_order,8)
    tail=primitive_order-head
    state=wp.types.vector(length=6,dtype=real)
    near_vector=wp.types.vector(length=2*near_levels+28,dtype=real)

    @wp.func
    def affine(shape:poly,constant:real,linear:real):
        out=shape*constant
        for j in range(1,wp.static(panel_order+1)):
            out[j]=fma(linear,shape[j-1],out[j])
        return out

    @wp.func
    def green_polynomial(c:real,b:real,axis:real):
        p=poly(real(0.))
        p[0]=real(wp.static(primitive[primitive_order]))
        for j in range(wp.static(head)):
            p=affine(p,c,b)
            p[0]+=real(wp.static(primitive[primitive_order-1-j]))
        for j in range(wp.static(tail)):
            p=affine(p,c,b)
            p[0]+=real(wp.static(primitive[tail-1-j]))
        c0=fma(-c,c,axis)
        c1=real(-2.)*c*b
        c2=-b*b
        q=p*c0
        q[1]=fma(c1,p[0],q[1])
        for j in range(2,wp.static(cap_order+1)):
            q[j]=fma(c1,p[j-1],fma(c2,p[j-2],q[j]))
        return q

    def make_series(root_degree,chart):
        powered_panel=chart!=2 and folded
        count=root_degree+(2 if powered_panel else 1)
        series_degree=degree+(deficit_order if powered_panel else 0)
        order=cap_order if chart==2 else panel_order
        moments_type=short if chart==2 else poly

        @wp.func
        def next_moment(n:int,old:real):
            if wp.static(chart==2):
                return (real(n)-real(.5))*old/(real(n)+real(wp.static(deficit_order+.5)))
            if wp.static(chart==1):
                return (real(wp.static(sqrt(2.)))-real(n)*old)/(real(n)+real(.5))
            if n%2==0:
                return real(2.)/real(n+1)
            return real(0.)

        @wp.func
        def contract(root:poly,inverse:real,deficit_shape:real,shape:poly):
            base=affine(root,real(1.),inverse)
            denominator=base
            pole=root
            if wp.static(powered_panel):
                denominator=affine(base,real(1.),-deficit_shape)
                pole=affine(root,real(1.),-deficit_shape)
            numerator=poly(real(0.))
            for j in range(wp.static(count)):
                # D=P*(rho/c)*U. For F=P^(-1/2)*(rho/c)^(-1)*U^n,
                # D F' = [-D'/2 - P U (rho/c)'/2 + (n+1/2) P (rho/c) U'] F.
                value=-real(.5)*(real(wp.static(j+1))*denominator[wp.static(j+1)]+inverse*pole[j])
                if wp.static(powered_panel):
                    value=fma(-real(wp.static(deficit_order+.5))*deficit_shape,base[j],value)
                numerator[j]=value
            moments=moments_type(real(0.))
            profile=moments_type(real(0.))
            previous=next_moment(0,real(0.))
            if wp.static(chart==2):
                previous=real(cap_seed)
            moments[0]=previous
            profile[0]=shape[0]
            for j in range(1,wp.static(order+1)):
                previous=next_moment(j,previous)
                moments[j]=previous
                profile[j]=shape[j]
            total=wp.dot(profile,moments)
            previous_terms=state(real(0.))
            previous_terms[0]=real(1.)
            n=int(1)
            while n<=wp.static(series_degree):
                term=real(0.)
                for j in range(wp.static(count)):
                    w=fma(real(wp.static(j+1))-real(n),denominator[wp.static(j+1)],numerator[j])
                    term=fma(w,previous_terms[j],term)
                term/=real(n)
                for j in range(1,wp.static(count)):
                    reverse=wp.static(count-j)
                    previous_terms[reverse]=previous_terms[wp.static(reverse-1)]
                previous_terms[0]=term
                for j in range(wp.static(order)):
                    moments[j]=moments[j+1]
                previous=next_moment(n+wp.static(order),previous)
                moments[wp.static(order)]=previous
                total=fma(term,wp.dot(profile,moments),total)
                n+=1
            return total

        return contract

    cap_contract=make_series(3,2)
    lower_contract=make_series(3,1)
    regular_contract=make_series(4,0)

    @wp.func
    def cap(r:real,d:real,gap:real,L:real,g:real,dep:real):
        left=real(2.)*g
        right=real(2.)*wp.min(r,d)
        far=real(2.)*wp.max(r,d)
        root=poly(real(0.))
        root[0]=real(1.)
        root=affine(affine(affine(root,real(1.),dep/left),real(1.),-dep/right),real(1.),dep/far)
        value=cap_contract(root,dep/g,real(0.),green_polynomial(g,dep,gap*L))
        power=api.power(dep,wp.static(deficit_order))
        return (real(2.)*power*wp.sqrt(dep)/(g*wp.sqrt(left*right*far)))*value

    def make_panel(endpoint):
        contract=lower_contract if endpoint else regular_contract

        @wp.func
        def panel(g:real,L:real,gap:real,c:real,b:real,depth:real):
            near,right,far=c+g,L-c,L+c
            product=near*right*far
            root=poly(real(0.))
            root[0]=real(1.)
            root=affine(affine(affine(root,real(1.),b/near),real(1.),-b/right),real(1.),b/far)
            if wp.static(endpoint):
                product*=b
            else:
                product*=c-g
                root=affine(root,real(1.),b/(c-g))
            shape=green_polynomial(c,b,gap*L)
            scale,slope=real(1.),real(0.)
            if wp.static(folded):
                scale=api.power(depth,wp.static(deficit_order))
                slope=b/depth
            else:
                for j in range(wp.static(deficit_order)):
                    shape=affine(shape,depth,-b)
            result=contract(root,b/c,slope,shape)
            return (real(2.)*b*scale/(c*wp.sqrt(product)))*result

        return panel

    lower,regular=make_panel(True),make_panel(False)

    @wp.func
    def proximal(g:real,L:real,gap:real):
        b=real(near_cut)
        a=g/b
        a2=a*a
        tip=wp.sqrt((real(1.)-a)*(real(1.)+a))
        moments=near_vector(real(0.))
        moments[0]=tip
        moments[1]=real(.5)*tip
        if a>real(0.):
            moments[1]+=real(.5)*a2*api.asinh(tip/a)
        for j in range(2,wp.static(2*near_levels+28)):
            n=real(j)
            moments[j]=fma(n*a2,moments[j-2],tip)/(n+real(1.))
        shape=near_vector(real(0.))
        for j in range(13):
            shape[j]=real(wp.static(near_shape[j]))
            shape[wp.static(j+13)]=real(wp.static(near_shape[j+13]))
        variance=(b/L)*(b/L)
        axis=gap*L
        coefficient,total=real(1.),real(0.)
        for i in range(wp.static(near_levels)):
            partial=real(0.)
            for j in range(26):
                index=2*int(i)+int(j)
                value=fma(-b*b,moments[index+2],axis*moments[index])
                partial=fma(shape[j],value,partial)
            total=fma(coefficient,partial,total)
            n=real(i)
            coefficient*=variance*(n+real(.5))/(n+real(1.))
        chord=(b-g)*(b+g)
        outer=(L-b)*(L+b)
        angle=wp.atan2(wp.sqrt(chord*outer),fma(b,b,axis))
        return fma(-real(2.)*b/L,total,real(wp.static(2*primitive[0]))*angle)

    @wp.func
    def mass(r:real,d:real,gap:real,depth:real):
        base=real(wp.static(full)) if gap<real(0.) else real(0.)
        if depth<=real(0.):
            return real(normal)*base
        if d==real(0.):
            current=real(wp.static(primitive[primitive_order]))
            for j in range(wp.static(head)):
                current=fma(r,current,real(wp.static(primitive[primitive_order-1-j])))
            for j in range(wp.static(tail)):
                current=fma(r,current,real(wp.static(primitive[tail-1-j])))
            deficit=real(wp.static(2*pi))*api.power(depth,wp.static(deficit_order))
            if wp.static(complement):
                return real(normal)*deficit*current
            return real(normal)*fma(-deficit,current,base)
        g=wp.abs(gap)
        L=r+d
        if g>=real(cap_start):
            if wp.static(complement):
                return -real(normal)*cap(r,d,gap,L,g,depth)
            return real(normal)*(base+cap(r,d,gap,L,g,depth))
        x=real(near_cut)
        if g<real(wp.static(.75*near_cut)):
            base=proximal(g,L,gap)
        else:
            x=wp.min(real(1.),real(1.625)*g)
            half=real(.5)*(x-g)
            base+=lower(g,L,gap,g+half,half,real(1.)-g-half)
        for j in range(8):
            if x>=real(1.):
                break
            end=wp.min(real(1.),fma(real(1.25),x-g,x))
            half=real(.5)*(end-x)
            base+=regular(g,L,gap,x+half,half,(real(1.)-x)-half)
            x=end
        return real(normal)*base

    return mass
