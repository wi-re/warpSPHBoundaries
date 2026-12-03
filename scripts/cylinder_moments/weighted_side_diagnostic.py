"""Finite-precision contraction study with externally supplied logarithmic moments.

Only for scripts/check_capped_weighted_side.py. Each row is a noncoaxial,
intersecting side control in unit-support coordinates.
"""
import csv
from fractions import Fraction

import warp as wp
import mpmath as mp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.capped_side_period import (
    SIDE_GRADIENT, SIDE_LAPLACIAN, SIDE_OCCUPANCY, _angular_moments, _axial_parts,
    _coincident_sphere, _contract, _side_profile,
)
from cylinder_moments.capped_wendland2 import (
    _laplacian_from_side, _occupancy_from_side, capped_wendland2_gradient_x,
    capped_wendland2_laplacian, capped_wendland2_occupancy,
)
from disc_moments.factored import times_linear
from disc_moments.power_coefficients import coeffs_t

_Moments = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def _prefix(radius: scalar_t, distance: scalar_t, height: scalar_t, moments: _Moments, term: int):
    zero, one = scalar_t(0), scalar_t(1)
    if height == zero:
        return zero
    gap = distance - radius
    a = gap * gap
    span = scalar_t(4) * radius * distance
    available = (one - wp.abs(gap)) * (one + wp.abs(gap))
    width = wp.min(span, available)
    fraction = width / span
    eta = wp.sqrt(fraction)
    profile = _side_profile(term)
    chord = (scalar_t(2) * radius) * eta
    v0 = -gap * chord
    v1 = width * eta
    weight0 = -scalar_t(2) * radius * gap
    weight1 = one
    if term == wp.static(SIDE_GRADIENT):
        v0 = chord
        v1 = -scalar_t(2) * fraction * chord
        weight0 = scalar_t(2) * radius
        weight1 = -one / distance

    # Contract u*ell against a polynomial in T=(u-a)/width of degree <= 3.
    poly = coeffs_t()
    poly[0] = scalar_t(5)/scalar_t(16) * profile[5]
    poly = times_linear(poly, 0, a, width)
    poly[0] += scalar_t(3)/scalar_t(8) * profile[3]
    poly = times_linear(poly, 1, a, width)
    poly[0] += profile[1]/scalar_t(2)
    poly = times_linear(poly, 2, v0, v1)
    value = scalar_t(0)
    for k in range(4):
        value += poly[k] * moments[k]

    cap_width = wp.min(span, wp.max(zero, available - height*height))
    if cap_width > zero:
        h2 = height*height
        even, odd = _axial_parts(profile, a, h2, zero)
        elementary, unused = _angular_moments(zero, cap_width, span, one, one, False, zero, zero)
        elliptic, unused = _angular_moments(zero, cap_width, span, a+h2, one, True, zero, zero)
        even = times_linear(even, 2, weight0, weight1)
        odd = times_linear(times_linear(odd, 2, weight0, weight1), 3, a+h2, one)
        value += height * (_contract(even, elementary, 3) + _contract(odd, elliptic, 4))
    sphere_width = width - cap_width
    if sphere_width > zero:
        even, odd = _axial_parts(profile, a, available, -one)
        sphere = times_linear(even+odd, 2, weight0, weight1)
        far = radius + distance
        if far == one:
            value += _coincident_sphere(sphere, coeffs_t(), a, sphere_width, available)
        else:
            separation = wp.abs((far-one)*(far+one))
            elliptic, unused = _angular_moments(width, sphere_width, width, separation, -one, True, zero, zero)
            value += _contract(times_linear(sphere, 3, available, -one), elliptic, 4)
    return value


@wp.func
def _solid(radius: scalar_t, distance: scalar_t, lo: scalar_t, hi: scalar_t,
           left: _Moments, right: _Moments, term: int):
    side = (wp.sign(hi) * _prefix(radius, distance, wp.abs(hi), right, term)
            - wp.sign(lo) * _prefix(radius, distance, wp.abs(lo), left, term))
    if term == wp.static(SIDE_OCCUPANCY):
        return _occupancy_from_side(radius, distance, lo, hi, side)
    if term == wp.static(SIDE_LAPLACIAN):
        return _laplacian_from_side(radius, distance, lo, hi, side)
    return eval_C_d(3, wp.static(KernelFunctions.Wendland2.value)) * side


def measure(folder, device, terms):
    with (folder / "reference.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    points = wp.array([[float(Fraction(row[k])) for k in ("radius","distance","lower","upper")]
                       for row in rows], dtype=scalar_t, device=device)
    moments = wp.array([[float(row[f"{face}-{k}"]) for k in range(4)] for row in rows
                        for face in ("lower","upper")], dtype=_Moments, device=device)
    out = wp.empty(len(rows), dtype=scalar_t, device=device)

    @wp.kernel(enable_backward=False)
    def physical(points: wp.array2d(dtype=scalar_t), logs: wp.array(dtype=_Moments), term: int,
                 values: wp.array(dtype=scalar_t)):
        i = wp.tid()
        values[i] = _solid(points[i,0], points[i,1], points[i,2], points[i,3], logs[2*i], logs[2*i+1], term)

    @wp.kernel(enable_backward=False)
    def baseline(points: wp.array2d(dtype=scalar_t), term: int, values: wp.array(dtype=scalar_t)):
        i = wp.tid()
        r, d, lo, hi = points[i,0], points[i,1], points[i,2], points[i,3]
        if term == wp.static(SIDE_OCCUPANCY):
            values[i] = capped_wendland2_occupancy(r,d,lo,hi)
        elif term == wp.static(SIDE_GRADIENT):
            values[i] = capped_wendland2_gradient_x(r,d,lo,hi)
        else:
            values[i] = capped_wendland2_laplacian(r,d,lo,hi)

    path = folder / f"{device.replace(':','-')}-{scalar_t.__name__}.csv"
    with path.open("w") as stream, mp.workdps(48):
        writer = csv.writer(stream)
        writer.writerow(["case","term","value","maple","absolute_error","geometry_only","geometry_only_error"])
        for term, index in zip(terms,(SIDE_OCCUPANCY,SIDE_GRADIENT,SIDE_LAPLACIAN),strict=True):
            wp.launch(baseline, len(rows), inputs=[points,index], outputs=[out], device=device)
            prior = out.numpy().copy()
            wp.launch(physical, len(rows), inputs=[points,moments,index], outputs=[out], device=device)
            for row, value, original in zip(rows, out.numpy(), prior, strict=True):
                ref = mp.mpf(row[term])
                writer.writerow([row["case"],term,float(value),row[term],mp.nstr(abs(float(value)-ref),12),
                                 float(original),mp.nstr(abs(float(original)-ref),12)])
