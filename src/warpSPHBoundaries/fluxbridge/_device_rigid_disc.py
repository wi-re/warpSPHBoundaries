"""Source-image contractions of the canonical analytic disc moments."""
from functools import lru_cache

import warp as wp

from ._disc_evaluate import terms
from .contract import RIGID_GRADIENT_REQUESTS, RIGID_MORRIS_REQUESTS
from .wp_func import functions


def _disc_terms(precision, kernel, periodic, requests, outside):
    channels = tuple((r.profile,r.alpha,r.derivative) for r in requests)
    action = terms(precision,channels,kernel,periodic,outside=outside)
    return action.contribution, action.columns


@lru_cache(None)
def gradient_function(precision, kernel, periodic, affine, outside=False):
    api = functions(precision)
    real, vec = api.real, api.vec
    contribution, slots = _disc_terms(precision,kernel,periodic,
                                      RIGID_GRADIENT_REQUESTS if affine else RIGID_GRADIENT_REQUESTS[:2],outside)

    @wp.func
    def gradient(q: vec, h: real, first: int, last: int, centres: wp.array(dtype=vec),
                 radii: wp.array(dtype=real), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                 direction: vec, status: wp.array(dtype=int)):
        G, A = vec(real(0.)), vec(real(0.))
        G_error, A_error = vec(real(0.)), vec(real(0.))
        lo,hi = first,last
        if wp.static(outside):
            lo,hi = 0,1
        for slot in range(lo,hi):
            e,lever = int(0),q
            if wp.static(not outside):
                e = int(elements[slot])
                lever = q-shifts[slot]
            value = contribution(lever,centres[e],radii[e],h,status)
            x,y = value[wp.static(slots[0])],value[wp.static(slots[1])]
            item = vec(x,y,lever[0]*y-lever[1]*x)-G_error
            updated = G+item
            G_error =(updated-G)-item
            G = updated
            if wp.static(affine):
                a = direction[0]*value[wp.static(slots[2])]+direction[1]*value[wp.static(slots[4])]
                b = direction[0]*value[wp.static(slots[3])]+direction[1]*value[wp.static(slots[5])]
                affine_item = vec(a,b,lever[0]*b-lever[1]*a)-A_error
                affine_updated = A+affine_item
                A_error = (affine_updated-A)-affine_item
                A = affine_updated
        return G,A

    return gradient


@lru_cache(None)
def morris_function(precision, kernel, periodic, include_occupancy=True, outside=False):
    api = functions(precision)
    real, vec = api.real, api.vec
    requests = RIGID_MORRIS_REQUESTS if include_occupancy else RIGID_MORRIS_REQUESTS[1:]
    selected_profile, slots = _disc_terms(precision,kernel,periodic,requests,outside)
    indices = slots if include_occupancy else (-1,*slots)
    result = wp.vec4 if precision == 'float32' else wp.vec4d

    @wp.func
    def morris(q: vec, h: real, first: int, last: int, centres: wp.array(dtype=vec),
               radii: wp.array(dtype=real), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
               selected: bool, selected_shift: vec, normal: vec, status: wp.array(dtype=int)):
        total, correction = result(), result()
        if not selected:
            return total
        lo,hi = first,last
        if wp.static(outside):
            lo,hi = 0,1
        for slot in range(lo,hi):
            e,shift = int(0),vec(real(0.))
            if wp.static(not outside):
                e = int(elements[slot])
                shift = vec(shifts[slot])
                if not shift == selected_shift:
                    continue
            value = selected_profile(q-shift,centres[e],radii[e],h,status)
            normal_second = (normal[0]*normal[0]*value[wp.static(indices[3])]
                             +real(2.)*normal[0]*normal[1]*value[wp.static(indices[4])]
                             +normal[1]*normal[1]*value[wp.static(indices[5])])
            mass = real(0.)
            if wp.static(include_occupancy):
                mass = value[wp.static(indices[0])]
            item = result(mass,value[wp.static(indices[1])],value[wp.static(indices[2])],normal_second)
            item -= correction
            updated = total+item
            correction = (updated-total)-item
            total = updated
        return total

    return morris
