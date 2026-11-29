"""Public analytic wall terms of one (query, element) pair.

A consumer composes these Warp functions in its own fused kernels. The library
owns the integrals and their kernel coefficients; the consumer owns the
physical assembly (which terms enter which equation, with which coefficients).
Every kernel coefficient comes from :mod:`warpSPHBoundaries.kernels`; callers
pass geometry, the query and its support radius only.

Each triangle term takes the vertices ``a, b, c``, the query ``q`` (all in the
same frame, ``q`` already shifted by the pair's periodic image) and the support
radius ``h``. ``pair`` reads those from the shared adjacency layout.
"""
from fractions import Fraction
from functools import lru_cache
from math import comb
from types import SimpleNamespace

import warp as wp

from .kernels import kernel as table_kernel, normalization as table_normalization

# Kernels whose full triangle term set exists. The cubic spline and the other
# table kernels follow with the generic integrals (PLAN.md step 6).
TRIANGLE_KERNELS = ("w2", "w4", "w6")


def _precision(precision):
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64'")
    return getattr(wp, precision)


@lru_cache(None)
def point(precision, kernel):
    """Point values of one table kernel at q = r/h.

    ``shape(q)`` is the unnormalised kernel shape and ``slope(q)`` its q
    derivative; ``normalization`` is C_2, so W = C_2 shape(q) / h² in 2D.
    """
    real = _precision(precision)
    k = table_kernel(kernel)
    normalization = real(table_normalization(k))
    # Coefficients are captured as Warp vector constants, which enter the module
    # hash; loop-indexed wp.static values would not, and kernels would collide.
    if k.spline:
        # One exact polynomial per knot interval: the innermost in q, every
        # other in its upper-knot distance v = k_j - q. Neither the slope near
        # q = 0 nor the shape near q = 1 then cancels in floating point.
        pieces, slopes = [], []
        for j, (lo, hi, c) in enumerate(k.pieces):
            poly = [x / k.c2_pi for x in c]
            if j:   # substitute q = hi - v and expand in v
                local = [Fraction(0)]*len(poly)
                for n, cn in enumerate(poly):
                    for m in range(n+1):
                        local[m] += cn*comb(n, m)*hi**(n-m)*(-1)**m
                poly = local
                derivative = [-(m+1)*poly[m+1] for m in range(len(poly)-1)]
            else:
                derivative = [(m+1)*poly[m+1] for m in range(len(poly)-1)]
            pieces.append(poly)
            slopes.append(derivative or [Fraction(0)])
        count, width = len(pieces), max(len(x) for x in pieces)
        pad = lambda rows: [[float(v) for v in row]+[0.0]*(width-len(row)) for row in rows]
        C = wp.types.matrix(shape=(count, width), dtype=real)(*[v for row in pad(pieces) for v in row])
        D = wp.types.matrix(shape=(count, width), dtype=real)(*[v for row in pad(slopes) for v in row])
        upper = wp.types.vector(length=count, dtype=real)(*[float(hi) for _, hi, _ in k.pieces])
        top = width-1

        @wp.func(module='unique')
        def interval(q: real):
            j = int(0)
            for i in range(count-1):
                if q >= upper[i]:
                    j = i+1
            x = q
            if j > 0:
                x = upper[j]-q
            return j, x

        @wp.func(module='unique')
        def shape(q: real):
            if q >= real(1) or q < real(0):
                return real(0)
            j, x = interval(q)
            value = C[j, top]
            for i in range(top):
                value = value*x+C[j, top-1-i]
            return value

        @wp.func(module='unique')
        def slope(q: real):
            if q >= real(1) or q < real(0):
                return real(0)
            j, x = interval(q)
            value = D[j, top]
            for i in range(top):
                value = value*x+D[j, top-1-i]
            return value
    else:
        exact = [Fraction(0)]*(1+max(p for p, _ in k.poly))
        for p, c in k.poly:
            exact[p] += c
        # dshape/dq = (1 - q)^(n-1) S(q) with S = (1 - q) P' - n P expanded
        # exactly, so its cancelling constant term never reaches floating point.
        dP = [i*exact[i] for i in range(1, len(exact))] + [Fraction(0)]
        S = [dP[i] - (dP[i-1] if i else 0) - k.n*exact[i] for i in range(len(exact))]
        while len(S) > 1 and S[-1] == 0:
            S.pop()
        degree, slope_degree, power, slope_power = len(exact)-1, len(S)-1, k.n, k.n-1
        P = wp.types.vector(length=len(exact), dtype=real)(*[float(c) for c in exact])
        dS = wp.types.vector(length=len(S), dtype=real)(*[float(c) for c in S])

        @wp.func(module='unique')
        def shape(q: real):
            # P(q) (1 - q)^n on q < 1, P by Horner; zero outside the support
            if q >= real(1):
                return real(0)
            value = P[degree]
            for i in range(degree):
                value = value*q+P[degree-1-i]
            u = real(1)-q
            for _ in range(power):
                value *= u
            return value

        @wp.func(module='unique')
        def slope(q: real):
            if q >= real(1):
                return real(0)
            value = dS[slope_degree]
            for i in range(slope_degree):
                value = value*q+dS[slope_degree-1-i]
            u = real(1)-q
            for _ in range(slope_power):
                value *= u
            return value

    return SimpleNamespace(kernel=k, real=real, normalization=normalization, shape=shape, slope=slope)


@lru_cache(None)
def triangle(precision, kernel):
    """Triangle-area wall terms for one table kernel.

    ``integral`` is the occupancy ∫_T W, ``gradient`` ∫_T ∇W, ``laplacian``
    ∫_T ∇²W-type mirror weight, ``covariance`` ∫_T (x-y)⊗∇W, ``first_gradient``
    and ``pressure_terms`` the hydrostatic actions along ``direction``,
    ``cone_gradient`` the gradient of the linear cone occupancy,
    ``sector_area`` and ``direction_extreme`` the support/sector geometry,
    and ``morris`` the Morris no-slip contractions about ``normal``.
    """
    real = _precision(precision)
    if kernel not in TRIANGLE_KERNELS:
        raise NotImplementedError(
            f"triangle wall terms exist for {TRIANGLE_KERNELS}; {kernel!r} needs the generic integrals")
    k = table_kernel(kernel)
    from .fluxbridge._triangle_direct_jets import functions as jet_functions
    from .fluxbridge._triangle_morris_local import functions as morris_functions
    from .fluxbridge._triangle_sector import functions as sector_functions

    api = jet_functions(precision, k.n)
    vec = api.vec
    vec3 = wp.vec3 if precision == "float32" else wp.vec3d
    radial = [0.0] * 4
    for power, value in k.poly:
        radial[power] = float(value)
    coefficients = api.polynomial(*radial)
    normalization = real(table_normalization(k))
    sector = sector_functions(precision)
    morris_contractions = morris_functions(precision, k.n).contractions

    @wp.func(module='unique')
    def pair(vertices: wp.array3d(dtype=real), positions: wp.array(dtype=vec3),
             shifts: wp.array(dtype=vec3), qi: int, e: int, p: int):
        a = vec(vertices[e, 0, 0], vertices[e, 0, 1])
        b = vec(vertices[e, 1, 0], vertices[e, 1, 1])
        c = vec(vertices[e, 2, 0], vertices[e, 2, 1])
        q = vec(positions[qi][0]-shifts[p][0], positions[qi][1]-shifts[p][1])
        return a, b, c, q

    @wp.func(module='unique')
    def integral(a: vec, b: vec, c: vec, q: vec, h: real):
        return api.integral(a, b, c, q, h, coefficients, normalization)

    @wp.func(module='unique')
    def gradient(a: vec, b: vec, c: vec, q: vec, h: real):
        return api.gradient(a, b, c, q, h, coefficients, normalization)

    @wp.func(module='unique')
    def laplacian(a: vec, b: vec, c: vec, q: vec, h: real):
        return api.laplacian(a, b, c, q, h, coefficients, normalization)

    @wp.func(module='unique')
    def covariance(a: vec, b: vec, c: vec, q: vec, h: real):
        return api.covariance(a, b, c, q, h, coefficients, normalization)

    @wp.func(module='unique')
    def first_gradient(a: vec, b: vec, c: vec, q: vec, h: real, direction: vec):
        return api.first_gradient(a, b, c, q, h, direction, coefficients, normalization)

    @wp.func(module='unique')
    def pressure_terms(a: vec, b: vec, c: vec, q: vec, h: real, direction: vec):
        return api.pressure_terms(a, b, c, q, h, direction, coefficients, normalization)

    @wp.func(module='unique')
    def cone_gradient(a: vec, b: vec, c: vec, q: vec, h: real):
        return api.cone_gradient(a, b, c, q, h)

    @wp.func(module='unique')
    def sector_area(a: vec, b: vec, c: vec, q: vec, h: real, direction: vec, half_angle: real):
        return sector.sector_area(a, b, c, q, h, direction, half_angle)

    @wp.func(module='unique')
    def direction_extreme(a: vec, b: vec, c: vec, q: vec, h: real, direction: vec):
        return sector.direction_extreme(a, b, c, q, h, direction)

    @wp.func(module='unique')
    def morris(a: vec, b: vec, c: vec, q: vec, h: real, normal: vec):
        return morris_contractions(a, b, c, q, h, normal, normalization)

    return SimpleNamespace(
        kernel=k, real=real, vec=vec, vec3=vec3, pair=pair, integral=integral, gradient=gradient,
        laplacian=laplacian, covariance=covariance, first_gradient=first_gradient,
        pressure_terms=pressure_terms, cone_gradient=cone_gradient, sector_area=sector_area,
        direction_extreme=direction_extreme, morris=morris)


def sums(precision, lanes, *, device=None, body=False, reverse=False, short_rows=False):
    """Compensated adjacency reductions for element and body loads.

    ``lanes`` is 1, a 4- or 8-lane group, or a full 32-lane CUDA warp. A group
    wider than one lane is reduced with warp shuffles, so it requires a CUDA
    ``device``; a CPU launch has no lane groups and uses ``lanes=1``.
    ``add`` is a compensated scalar sum, ``group_sum`` reduces one lane group,
    ``store`` writes or accumulates a reduced row, ``span`` and ``row_active``
    select the adjacency rows a worker visits and ``moment`` accumulates the
    lever-arm moment of a reaction about a body centre.
    """
    _precision(precision)
    if type(lanes) is not int or lanes not in (1, 4, 8, 32):
        raise ValueError('lanes must be the int 1, 4, 8 or 32')
    if lanes != 1 and (device is None or not wp.get_device(device).is_cuda):
        raise ValueError('lane groups wider than one lane reduce across a CUDA warp; '
                         'pass a CUDA device or use lanes=1')
    return _sums(precision, lanes, body, reverse, short_rows)


@lru_cache(None)
def _sums(precision, lanes, body, reverse, short_rows):
    from .fluxbridge._reductions import helpers
    return helpers(precision, lanes, body, reverse, short_rows)
