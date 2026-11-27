"""Resolved fourth spatial moments used by quadratic disc material work."""

from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_quadratic_boundary_moments import slope_moments
from ._disc_wendland_mass import mass_functions,_coefficients
from .wp_func import functions


@lru_cache(None)
def moments(precision,kernel):
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    cubic=kernel=='cubic'
    profile=kernel+'_radial4'
    outer_mass,_=mass_functions(precision,profile)
    outer_full=_coefficients(profile,1)[2]
    full=outer_full*(127./128.) if cubic else outer_full
    circle=slope_moments(precision,kernel+'_value',6)
    pack=wp.vec4 if precision=='float32' else wp.vec4d
    normal={'w2':14.,'w4':18.,'w6':156./7.,'cubic':160./7.}[kernel]/pi

    @wp.func
    def read(r:real,d:real,gap:real,depth:real):
        total=real(0.)
        left,right=real(0.),real(0.)
        if depth>real(0.):
            total=outer_mass(r,d,gap,depth)
            if wp.static(cubic):
                doubled=real(2.)*gap
                inner_depth=real(1.)-wp.abs(doubled)
                if doubled<=real(-1.):
                    total-=real(wp.static(outer_full/128.))
                elif inner_depth>real(0.):
                    correction=outer_mass(real(2.)*r,real(2.)*d,doubled,inner_depth)
                    total=fma(real(-1./128.),correction,total)
            if d>real(0.):
                absolute=wp.abs(gap)
                extent=depth*(real(1.)+absolute)
                spread=extent/d
                trans=r*spread
                a=real(.5)*spread
                eta=spread/(real(4.)*r)
                j=circle(r,d,absolute,extent)
                b=pack(real(0.))
                for i in range(4):
                    b[i]=fma(-eta,j[i+2],j[i+1])
                g2,a2=gap*gap,a*a
                eee=fma(g2*gap,b[0],fma(real(3.)*g2*a,b[1],fma(real(3.)*gap*a2,b[2],a2*a*b[3])))
                ett=trans*fma(gap,fma(-eta,b[2],b[1]),a*fma(-eta,b[3],b[2]))
                normalize=real(wp.static(normal))*extent*wp.sqrt(trans)
                left=normalize*(eee+ett)
                right=normalize*(eee-ett)
        elif gap<real(0.):
            total=real(wp.static(full))
        harmonic=real(.125)*right
        diagonal=fma(real(.375),total,harmonic)
        middle=fma(real(.125),total,-harmonic)
        return vec(fma(real(.5),left,diagonal),middle,fma(real(-.5),left,diagonal))

    return read
