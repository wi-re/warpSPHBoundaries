"""Normalized first moments of compact kernels raised to the fifth power.

The support-anchored radial tail Q has gradient -y*f. Both moment components
consume the same scalar integral of Q along each oriented edge.
"""
from functools import lru_cache

import warp as wp

from ._triangle_power5_terms import (
    first_tail_profiles, line_source, line_support_source, multiply_radius, prepare_source,
)


@lru_cache(None)
def first_moment_function(precision, kernel="w2"):
    real = getattr(wp, precision)
    vec = wp.vec2 if precision=='float32' else wp.vec2d
    seed = wp.types.vector(length=3, dtype=real)
    one = wp.types.vector(length=1, dtype=real)
    inner_tail, outer_tail, knot, _, normalizer = first_tail_profiles(kernel)
    coefficients = {0:multiply_radius(outer_tail, 1)}
    degree = len(coefficients[0])-1
    if kernel == 'cubic':
        # On the inner disk the line coordinate is scaled by knot. The
        # remaining mass there still includes the whole outer annulus.
        coefficients[1] = multiply_radius(inner_tail,1)
    knot = float(knot)

    @wp.func_native(prepare_source(precision, degree))
    def seeds(s: real, c: real, rational: bool) -> seed: ...
    @wp.func_native(line_source(precision, coefficients, degree, 0, degree))
    def prefix(s: real, c: real, left: real, right: real, kind: int) -> one: ...
    @wp.func_native(line_source(precision, {0:coefficients[0]}, degree, 0, degree, complete=True))
    def complete(s: real, c: real, left: real, right: real, kind: int) -> one: ...
    @wp.func_native(line_support_source(precision, {0:coefficients[0]}, degree, 0))
    def tail(deficit: real, c: real, kind: int, even: bool) -> one: ...
    @wp.func_native('return ::fmaf(a, b, c);' if precision=='float32' else 'return ::fma(a, b, c);')
    def fma(a:real, b:real, c: real) -> real: ...

    @wp.func
    def primitive(s: real, c: real, kind: int):
        seed_value = seeds(s, c, False)
        return prefix(s, c, seed_value[0], seed_value[1], kind)[0]

    @wp.func
    def deficit(s: real, c: real, cut2: real):
        return fma(-s, s, cut2)/(real(1)+wp.sqrt(fma(c, c, s*s)))

    @wp.func
    def line(lo: real, hi: real, c: real, cut2: real, dl: real, dh: real):
        # The existing positive basis line code chooses between a prefix and
        # the remaining integral at support. Common prefixes cancel first.
        largest_deficit = wp.max(dl, dh)
        if largest_deficit<=real(.9)*(real(1)-c) and real(1)-largest_deficit>=real(.5):
            lt = tail(dl, c, 0, True)[0]
            rt = tail(dh, c, 0, True)[0]
            if lo>=real(0):
                return lt-rt
            if hi<=real(0):
                return rt-lt
            cut = wp.sqrt(cut2)
            state = seeds(cut, c, False)
            return real(2)*complete(cut, c, state[0], state[1], 0)[0]-lt-rt
        return primitive(hi, c, 0)-primitive(lo, c, 0)

    @wp.func
    def clipped_line(lo: real, hi: real, c: real, cut2: real, dl: real, dh: real):
        if wp.static(kernel == 'cubic'):
            k = real(wp.static(knot))
            if c < k:
                cut = wp.sqrt((k-c)*(k+c))
                inner_lo = wp.max(lo,-cut)
                inner_hi = wp.min(hi,cut)
                if inner_hi > inner_lo:
                    value = k*(primitive(inner_hi/k,c/k,1)-primitive(inner_lo/k,c/k,1))
                    if inner_lo > lo:
                        value += line(lo,inner_lo,c,cut2,dl,real(1)-k)
                    if hi > inner_hi:
                        value += line(inner_hi,hi,c,cut2,real(1)-k,dh)
                    return value
        return line(lo,hi,c,cut2,dl,dh)

    @wp.func
    def endpoint_deficit(offset: vec, h: real):
        # Form the norm deficit in the original length units, so the
        # powered support factor does not amplify projection/division error.
        x = wp.max(wp.abs(offset[0]),wp.abs(offset[1]))
        y = wp.min(wp.abs(offset[0]),wp.abs(offset[1]))
        major = x/h
        minor = y/h
        gap2 = fma(-minor,minor,((h-x)/h)*(real(1)+major))
        radius = wp.sqrt(fma(major,major,minor*minor))
        return wp.max(real(0),gap2/(real(1)+radius))

    @wp.func
    def first_moments(a: vec, b: vec, c: vec, query: vec, h: real):
        u = b-a
        v = c-a
        scale = wp.max(wp.max(wp.abs(u[0]), wp.abs(u[1])), wp.max(wp.abs(v[0]), wp.abs(v[1])))
        u = u/scale
        v = v/scale
        orientation = real(1)
        if fma(u[0], v[1],-u[1]*v[0])<real(0):
            orientation = real(-1)
        total = vec(real(0))
        for face in range(3):
            left = a
            right = b
            if face==1:
                left = b
                right = c
            elif face==2:
                left = c
                right = a
            p_offset = left-query
            q_offset = right-query
            p = p_offset/h
            q = q_offset/h
            t = wp.normalize(right-left)
            base = p
            if wp.dot(q, q)<wp.dot(p, p):
                base = q
            height = wp.abs(fma(t[1], base[0],-t[0]*base[1]))
            if height<real(1):
                cut2 = (real(1)-height)*(real(1)+height)
                cut = wp.sqrt(cut2)
                lower = fma(t[0], p[0], t[1]*p[1])
                upper = fma(t[0], q[0], t[1]*q[1])
                lo = wp.max(lower,-cut)
                hi = wp.min(upper,cut)
                if hi>lo:
                    dl = real(0)
                    dh = real(0)
                    if wp.static(kernel == 'cubic'):
                        if lower > -cut:
                            dl = endpoint_deficit(p_offset,h)
                        if upper < cut:
                            dh = endpoint_deficit(q_offset,h)
                    else:
                        dl = deficit(lo,height,cut2)
                        dh = deficit(hi,height,cut2)
                    trace = clipped_line(lo,hi,height,cut2,dl,dh)
                    total+=vec(-t[1]*trace, t[0]*trace)
        return total*(orientation*real(wp.static(normalizer)))
    return first_moments
