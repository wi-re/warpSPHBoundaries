"""Unweighted cubic projected viscosity split at the half-support knot."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_alpha_moments import alpha_harmonics
from ._disc_circle import circle_functions
from ._disc_scalar import elliptic_arc_powers
from ._disc_wendland_mass import mass_functions
from ._disc_wide_arc import wide_function
from .wp_func import functions


@lru_cache(None)
def cubic_projection(precision):
    real=functions(precision).real
    fma=circle_functions(precision).fma
    pair=wp.vec2 if precision=='float32' else wp.vec2d
    powers=elliptic_arc_powers(precision,4)
    harmonics=alpha_harmonics(precision,False,False,'cubic')
    _,tail=mass_functions(precision,'cubic_alpha_trace')
    wide_tail=wide_function(precision,'cubic_alpha_trace',occupancy=True,gradient=False,hessian=False)
    normal=240./(7*pi)
    tail_start=.37 if precision=='float32' else .5

    @wp.func
    def external_profile(radius:real,distance:real,gap:real,depth:real):
        mass=real(0.)
        delta=real(0.)
        if distance==real(0.):
            cap=wp.min(radius,real(1.))
            seed=cap*fma(cap,fma(real(wp.static(1./3.)),cap,real(-1.)),real(1.))
            mass=real(wp.static(-2.*pi*normal))*seed
        elif depth<=real(0.):
            if gap<real(0.):
                mass=real(wp.static(-2.*pi*normal/3.))
        else:
            absolute=wp.abs(gap)
            L=radius+distance
            kappa=-gap*L
            scale=real(4.)*radius*distance
            sine,cosine,cap=real(1.),real(0.),L
            theta=real(0.)
            overflow=(wp.max(radius,distance)-real(1.))+wp.min(radius,distance)
            extent=depth*(real(1.)+absolute)
            if overflow>real(0.) and absolute>=real(tail_start) and (radius>=real(1.) or extent<=real(.5)*scale):
                mass=-tail(radius,distance,gap,depth)
            elif gap<=real(-.5):
                # Keep the support-depth factor when the circular arc is
                # wide or closed and its exterior contribution is small.
                mass=-wide_tail(radius,distance,gap,depth)[0]
            else:
                if overflow>real(0.):
                    far=overflow*(L+real(1.))
                    sine,cosine=wp.sqrt(extent/scale),wp.sqrt(far/scale)
                    theta=wp.atan2(wp.sqrt(extent*far),real(1.)-kappa)
                    cap=real(1.)
                moment,inverse=powers(absolute,scale,cap,sine,cosine)
                support=(real(2.)/real(3.))*theta
                arc=fma(real(wp.static(1./3.)),moment[3],
                        fma(fma(real(wp.static(1./3.)),kappa,real(1.)),moment[1],
                        fma(-kappa,moment[0],fma(kappa,inverse,support-moment[2]))))
                mass=real(wp.static(-normal))*arc
            delta=harmonics(radius,distance,gap,depth)[0]
        return pair(mass,delta)

    @wp.func
    def tensor(radius:real,distance:real,gap:real,depth:real):
        outer=external_profile(radius,distance,gap,depth)
        double_gap=real(2.)*gap
        inner=pair(real(0.))
        if distance==real(0.) or double_gap<real(1.):
            inner=external_profile(real(2.)*radius,real(2.)*distance,double_gap,real(1.)-wp.abs(double_gap))
        return outer-real(.5)*inner

    return tensor
