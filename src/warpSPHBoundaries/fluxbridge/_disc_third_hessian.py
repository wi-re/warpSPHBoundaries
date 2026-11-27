"""Shared authored-circle flux for resolved cubic polynomial Hessians."""

from functools import lru_cache
from math import pi

import warp as wp

from ._disc_circle import circle_functions
from ._disc_quadratic_boundary_moments import slope_moments
from .wp_func import functions


@lru_cache(None)
def cubic_hessian_flux(precision,kernel):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    result=wp.types.vector(length=5,dtype=real)
    radial=slope_moments(precision,kernel,6)
    normal={'w2':-280./pi,'w4':-336./pi,'w6':-3432./(7*pi),'cubic':-480./(7*pi)}[kernel]

    @wp.func
    def flux(radius:real,distance:real,gap:real,depth:real):
        absolute=wp.abs(gap)
        extent=depth*(real(1.)+absolute)
        spread=extent/distance
        eta=spread/(real(4.)*radius)
        a=real(.5)*spread
        trans=radius*spread
        j=radial(radius,distance,absolute,extent)
        heads=result(real(0.))
        for i in range(5):
            heads[i]=fma(real(2.)*eta,j[i+1],-j[i])
        bulge=wp.vec4(real(0.)) if wp.static(precision=='float32') else wp.vec4d(real(0.))
        for i in range(4):
            bulge[i]=fma(-eta,j[i+2],j[i+1])
        g2,a2=gap*gap,a*a
        g3,a3=g2*gap,a2*a
        g4,a4=g2*g2,a2*a2
        eta2=eta*eta
        twice=real(2.)*eta
        eeee=fma(g4,heads[0],fma(real(4.)*g3*a,heads[1],fma(real(6.)*g2*a2,heads[2],
                 fma(real(4.)*gap*a3,heads[3],a4*heads[4]))))
        eett=trans*fma(g2,fma(-eta,heads[2],heads[1]),
                       fma(real(2.)*gap*a,fma(-eta,heads[3],heads[2]),a2*fma(-eta,heads[4],heads[3])))
        tttt=trans*trans*fma(eta2,heads[4],fma(-twice,heads[3],heads[2]))
        eeet=spread*fma(g3,bulge[0],fma(real(3.)*g2*a,bulge[1],fma(real(3.)*gap*a2,bulge[2],a3*bulge[3])))
        ettt=spread*trans*fma(gap,fma(eta2,j[4],fma(-twice,j[3],j[2])),a*fma(eta2,j[5],fma(-twice,j[4],j[3])))
        return (real(wp.static(normal))*wp.sqrt(trans))*result(eeee,eett,tttt,eeet,ettt)

    return flux
