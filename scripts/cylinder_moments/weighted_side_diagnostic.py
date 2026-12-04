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

from cylinder_moments.capped_solid import (
    GRADIENT, LAPLACIAN, OCCUPANCY, _algebraic_flux, _cap, _profile, capped_solid,
)
from cylinder_moments.capped_volume import capped_support_volume
from cylinder_moments.side_log_moments import side_algebraic_moments
from warpSPHBoundaries.fluxbridge.discs.factored import times_linear
from disc_moments.power_coefficients import coeffs_t
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers

_Moments = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def _prefix(radius: scalar_t, distance: scalar_t, height: scalar_t, moments: _Moments, term: int):
    zero, one = scalar_t(0), scalar_t(1)
    if height == zero:
        return zero
    coeff = kernel_layers(wp.static(KernelFunctions.Wendland2.value)).coefficients[0]
    profile, unused_tail, unused_volume = _profile(coeff, 5, term)
    degree = wp.where(term == wp.static(LAPLACIAN), 3, 5)
    unused_corrections, cap, sphere = side_algebraic_moments(radius, distance, height)
    value, unused_log, v0, v1, unused_upper = _algebraic_flux(
        radius, distance, height, profile, degree, term, cap, sphere)
    gap = distance - radius
    a = gap * gap
    w = wp.min(scalar_t(4) * radius * distance, (one - wp.abs(gap)) * (one + wp.abs(gap)))
    # J_j includes the factor u. The Wendland2 log polynomial divided by u is quadratic.
    poly = coeffs_t()
    poly[0] = scalar_t(5) / scalar_t(16) * profile[6]
    poly = times_linear(poly, 0, a, w)
    poly[0] += scalar_t(3) / scalar_t(8) * profile[4]
    poly = times_linear(poly, 1, a, w)
    poly[0] += profile[2] / scalar_t(2)
    poly = times_linear(poly, 2, v0, v1)
    for j in range(4):
        value += poly[j] * moments[j]
    return value


@wp.func
def _solid(r: scalar_t, d: scalar_t, lo: scalar_t, hi: scalar_t,
           left: _Moments, right: _Moments, term: int):
    value = (wp.sign(hi) * _prefix(r, d, wp.abs(hi), right, term)
             - wp.sign(lo) * _prefix(r, d, wp.abs(lo), left, term))
    kernel = wp.static(KernelFunctions.Wendland2.value)
    if term != wp.static(GRADIENT):
        unused, tail, volume = _profile(kernel_layers(kernel).coefficients[0], 5, term)
        degree = wp.where(term == wp.static(OCCUPANCY), 7, 5)
        value += _cap(r, d, hi, degree, tail) - _cap(r, d, lo, degree, tail)
        if term == wp.static(OCCUPANCY):
            value += volume * capped_support_volume(r, d, lo, hi)
    return eval_C_d(3, kernel) * value


def measure(folder, device, terms):
    with (folder / "reference.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    points = wp.array([[float(Fraction(row[k])) for k in ("radius", "distance", "lower", "upper")]
                       for row in rows], dtype=scalar_t, device=device)
    moments = wp.array([[float(row[f"{face}-{k}"]) for k in range(4)] for row in rows
                        for face in ("lower", "upper")], dtype=_Moments, device=device)
    out = wp.empty(len(rows), dtype=scalar_t, device=device)

    @wp.kernel(enable_backward=False)
    def physical(points: wp.array2d(dtype=scalar_t), logs: wp.array(dtype=_Moments), term: int,
                 values: wp.array(dtype=scalar_t)):
        i = wp.tid()
        values[i] = _solid(points[i, 0], points[i, 1], points[i, 2], points[i, 3], logs[2 * i], logs[2 * i + 1], term)

    @wp.kernel(enable_backward=False)
    def baseline(points: wp.array2d(dtype=scalar_t), term: int, values: wp.array(dtype=scalar_t)):
        i = wp.tid()
        r, d, lo, hi = points[i, 0], points[i, 1], points[i, 2], points[i, 3]
        values[i] = capped_solid(r, d, lo, hi, wp.static(KernelFunctions.Wendland2.value), term)

    path = folder / f"{device.replace(':', '-')}-{scalar_t.__name__}.csv"
    with path.open("w") as stream, mp.workdps(48):
        writer = csv.writer(stream)
        writer.writerow(["case", "term", "value", "maple", "absolute_error", "geometry_only", "geometry_only_error"])
        for term, index in zip(terms, (OCCUPANCY, GRADIENT, LAPLACIAN), strict=True):
            wp.launch(baseline, len(rows), inputs=[points, index], outputs=[out], device=device)
            prior = out.numpy().copy()
            wp.launch(physical, len(rows), inputs=[points, moments, index], outputs=[out], device=device)
            for row, value, original in zip(rows, out.numpy(), prior, strict=True):
                ref = mp.mpf(row[term])
                writer.writerow([row["case"], term, float(value), row[term], mp.nstr(abs(float(value) - ref), 12),
                                 float(original), mp.nstr(abs(float(original) - ref), 12)])
