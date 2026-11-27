"""Harmonic circle flux for raw moments needed by cubic skeleton work."""

from functools import lru_cache
from math import comb,pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_wendland_mass import _coefficients,mass_functions
from .wp_func import functions


def _axial(degree,harmonics):
    result=[]
    for transverse in range(0,degree+1,2):
        axial=degree-transverse
        coefficients=[]
        for m in harmonics:
            value=sum((-1)**j*comb(axial,i)*comb(transverse,j) for i in range(axial+1) for j in range(transverse+1)
                      if degree-2*(i+j)==m)
            coefficients.append((1 if m==0 else 2)*(-1)**(transverse//2)*value/(2**degree))
        result.append(tuple(coefficients))
    return tuple(result)


@lru_cache(None)
def higher_moments(precision,kernel,degree,count):
    """Keep only the finite circle contour stencil and the specified rank."""
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    even=degree%2==0
    cubic=kernel=='cubic'
    trace_profile=kernel+'_radial'+str(degree)
    if even:
        trace_mass,_=mass_functions(precision,trace_profile)
        outer_full=_coefficients(trace_profile,1)[2]
        half_scale=2.**(-degree-3)
        full=outer_full*(1.-half_scale) if cubic else outer_full
    normal={'w2':14.,'w4':18.,'w6':156./7.,'cubic':160./7.}[kernel]/pi
    harmonics=tuple(range(degree%2,degree+1,2))
    transform=_axial(degree,harmonics)
    rank_type=wp.types.vector(length=degree+1,dtype=real)
    poly=wp.types.vector(length=count,dtype=real)
    index_type=wp.types.vector(length=len(harmonics),dtype=real)
    plan=tuple(tuple((a,b,comb(degree-j,a)*comb(j,b)) for a in range(degree-j+1) for b in range(j+1) if (a+b)%2==0)
               for j in range(degree+1))

    @wp.func
    def affine(poly_value:poly,base:real,slope:real):
        result=poly_value*base
        for i in range(1,wp.static(count)):
            result[i]=fma(slope,poly_value[i-1],result[i])
        return result

    @wp.func
    def transverse(poly_value:poly,scale:real,eta:real):
        result=poly(real(0.))
        result[1]=scale*poly_value[0]
        for i in range(2,wp.static(count)):
            result[i]=scale*fma(-eta,poly_value[i-2],poly_value[i-1])
        return result

    @wp.func
    def rotate(components:index_type,axis:vec):
        ex,ey,tx,ty=poly(real(1.)),poly(real(1.)),poly(real(1.)),poly(real(1.))
        for i in range(1,wp.static(degree+1)):
            ex[i]=ex[i-1]*axis[0]
            ey[i]=ey[i-1]*axis[1]
            tx[i]=-tx[i-1]*axis[1]
            ty[i]=ty[i-1]*axis[0]
        result=rank_type(real(0.))
        for j in range(wp.static(degree+1)):
            value=real(0.)
            for i in range(wp.static(len(plan[j]))):
                a,b,m=wp.static(plan[j][i][0]),wp.static(plan[j][i][1]),wp.static(plan[j][i][2])
                factor=((ex[wp.static(degree-j-a)]*ey[wp.static(j-b)])*tx[a])*ty[b]
                value=fma(real(wp.static(m))*factor,components[wp.static((a+b)//2)],value)
            result[j]=value
        return result

    @wp.func
    def read(radius:real,distance:real,gap:real,depth:real,axis:vec,j:poly):
        modes=index_type(real(0.))
        if wp.static(even):
            if depth<=real(0.):
                if gap<real(0.):modes[0]=real(wp.static(full))
            else:
                total=trace_mass(radius,distance,gap,depth)
                if wp.static(cubic):
                    twice=real(2.)*gap
                    tail=real(1.)-wp.abs(twice)
                    if twice<=real(-1.):
                        total-=real(wp.static(half_scale*outer_full))
                    elif tail>real(0.):
                        total=fma(real(wp.static(-half_scale)),trace_mass(real(2.)*radius,real(2.)*distance,twice,tail),total)
                modes[0]=total
        if distance>real(0.) and depth>real(0.):
            absolute=wp.abs(gap)
            extent=depth*(real(1.)+absolute)
            spread=extent/distance
            eta=spread/(real(4.)*radius)
            transverse_scale=radius*spread
            normal_scale=(real(wp.static(normal))*extent)*wp.sqrt(transverse_scale)
            for i in range(wp.static(len(harmonics))):
                harmonic=wp.static(harmonics[i])
                if wp.static(harmonic>0):
                    total=real(0.)
                    for k in range(wp.static((harmonic+1)//2)):
                        mode=poly(real(0.))
                        coefficient=real(wp.static((-1)**k*comb(harmonic,2*k+1)/harmonic))
                        mode[0]=coefficient
                        for u in range(wp.static((degree-harmonic)//2)):
                            mode=affine(mode,gap*gap,extent)
                        for u in range(wp.static(harmonic-2*k-1)):
                            mode=affine(mode,gap,real(.5)*spread)
                        mode=transverse(mode,real(1.),eta)
                        for u in range(wp.static(k)):
                            mode=transverse(mode,transverse_scale,eta)
                        total+=wp.dot(mode,j)
                    modes[i]=normal_scale*total
        components=index_type(real(0.))
        for i in range(wp.static(len(harmonics))):
            value=real(0.)
            for k in range(wp.static(len(harmonics))):
                value=fma(real(wp.static(transform[i][k])),modes[k],value)
            components[i]=value
        return rotate(components,axis)

    return read
