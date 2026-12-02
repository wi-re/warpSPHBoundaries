"""Source operation model for the standalone Appell diagnostics."""

from statistics import mean

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.cylinder_appell import (
    _BACKWARD_LIMIT, _BETA_SEED_TERMS, _FP32, _TERMS, _UPPER_TERMS,
)
from warpSPHBoundaries.fluxbridge.math.dilogarithm import _SMALL_IMAG, _TERMS as _DILOG_TERMS
from warpSPHBoundaries.fluxbridge.math.elliptic import _DUPLICATION_LIMIT

from check_carlson import duplication_rounds


@wp.func
def _carlson_ops(first: scalar_t, distinguished: scalar_t, rd: bool) -> int:
    rounds = duplication_rounds(first, scalar_t(1), distinguished)
    # Same spread, duplication and tail convention as check_carlson.source_work.
    return (2 * wp.min(rounds + 1, wp.static(_DUPLICATION_LIMIT)) + 13 * rounds
            + 26 + (5 * rounds + 49) * int(rd))


@wp.func
def _dilog_ops(x: scalar_t, y: scalar_t) -> int:
    # Same branches and Horner count as check_dilogarithm.source_work.
    if y == scalar_t(0):
        return 0
    horner = wp.static(15 + 7 * (_DILOG_TERMS - 1))
    if wp.abs(y) < scalar_t(wp.static(_SMALL_IMAG)):
        return wp.where(x > scalar_t(0.5), 4, horner + 4)
    if x > scalar_t(0.5):
        return horner + wp.where(x == scalar_t(1), 20, 23)
    return horner + 15


@wp.func
def _log_plus_ops(t: scalar_t) -> int:
    return wp.where(scalar_t(1) + t == scalar_t(1), 1, 5)


@wp.func
def _affine_ops(cosine: scalar_t, ratio: scalar_t, inverse: bool, direct: bool) -> int:
    if not (inverse or direct):
        return 0
    if ratio == scalar_t(0):
        return 5 * int(direct)
    return (4 + 2 * int(inverse) + 7 * int(direct)
            + _carlson_ops((ratio * cosine) * cosine, ratio, direct))


@wp.func
def _lower_ops(root_ratio: scalar_t, ratio: scalar_t, sine: scalar_t, cosine: scalar_t,
               log: bool, inverse: bool, direct: bool) -> int:
    outputs = int(log) + int(inverse) + int(direct)
    terms = wp.static(_TERMS)
    short_arc = sine * sine <= scalar_t(0.5)
    # Split out recurrence work and the two multiply/add operations per live weight.
    if short_arc:
        inner = 5 + wp.static(int(_FP32)) + 2 * outputs
        work = 2 + outputs + terms * (3 + 2 * outputs + terms * inner)
    else:
        work = 7 + terms * (12 + 2 * outputs)
    # The polar angle belongs to the conic seed or the logarithm.
    work += 2 * int(log or not short_arc)
    work += _affine_ops(cosine, ratio, inverse, direct)
    work += int(log) + 2 * (int(inverse) + int(direct))
    if log:
        eta = (scalar_t(1) - root_ratio) / (scalar_t(1) + root_ratio)
        real_z = eta * (scalar_t(1) - scalar_t(2) * sine * sine)
        imag_z = scalar_t(2) * eta * sine * cosine
        work += 10
        if real_z > scalar_t(0.5):
            log_arg = scalar_t(2) * root_ratio / (scalar_t(1) - root_ratio)
            work += 19 + _log_plus_ops(log_arg) + wp.static(15 + 7 * (_DILOG_TERMS - 1))
        else:
            work += 5 + _log_plus_ops(root_ratio) + _dilog_ops(real_z, imag_z)
    return work


@wp.func
def _cubic_ops(log: bool, inverse: bool, direct: bool) -> int:
    return wp.static(_TERMS) * (11 + 2 * int(log) + 2 * int(inverse) + 3 * int(direct))


@wp.func
def _beta_ops(log: bool, inverse: bool, direct: bool) -> int:
    # Count both Gauss polynomials, three seed contractions, the backward
    # cubic and its homogeneous response, and each live output contraction.
    terms = wp.static(_TERMS)
    outputs = int(log) + int(inverse) + int(direct)
    return (wp.static(41 + 4*(_BETA_SEED_TERMS-1) + 18*_UPPER_TERMS + 14*(terms-1))
            + int(direct) + 3*outputs + terms*(2 + 6*outputs + 4*int(direct)))


@wp.func
def clipped_ops(a: scalar_t, x: scalar_t, log: bool, inverse: bool, direct: bool) -> int:
    one = scalar_t(1)
    half = scalar_t(0.5)
    if a == one or x == scalar_t(0):
        return 0
    y = one - a
    tangent = x == one
    regular_log = log and not tangent
    angles = inverse or direct
    work = int(log or angles)  # y = 1-a
    if log and tangent:
        eta = y / ((one + wp.sqrt(a)) * (one + wp.sqrt(a)))
        work += 8 + _dilog_ops(scalar_t(0), wp.sqrt(eta))
    if not (regular_log or angles):
        return work

    remaining = wp.max(half - a, scalar_t(0))
    work += 1
    if x <= scalar_t(wp.static(_BACKWARD_LIMIT)):
        work += _beta_ops(regular_log, inverse, direct)
    else:
        end = wp.min(y, half)
        h = y * ((one - x) / x)
        work += 11 + _cubic_ops(regular_log, inverse, direct)
        if h == scalar_t(0):
            work += 4
        else:
            ratio = h / (h + end)
            work += 16 + _carlson_ops(ratio * (remaining / y), ratio, True)

    if a < half:
        forward = remaining / y
        sqrt_x = wp.sqrt(x)
        sine = wp.sqrt(forward) * sqrt_x
        cosine = wp.sqrt(one - x * forward)
        root_ratio = wp.sqrt(a) * sqrt_x / wp.sqrt(a * x + y)
        work += 7 + 7 * int(regular_log) + int(angles)
        work += _lower_ops(root_ratio, scalar_t(2) * a, sine, cosine, regular_log, inverse, direct)
        work += int(regular_log) + int(inverse) + int(direct)
    return work


@wp.func
def whole_ops(lam: scalar_t, q: scalar_t, log: bool, inverse: bool, direct: bool) -> int:
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    if q == zero:
        return 0
    angles = inverse or direct
    if lam == one:
        work = 3 + 2 * int(angles) + 2 * (int(inverse) + int(direct))
        if log:
            work += 4 + _log_plus_ops(wp.sqrt(one - q))
        return work

    tangent = q == one
    regular_log = log and not tangent
    work = int(0)
    if log and tangent:
        root_a = wp.sqrt(lam)
        eta = (one - lam) / ((one + root_a) * (one + root_a))
        work += 8 + _dilog_ops(zero, wp.sqrt(eta))
    if not (regular_log or angles):
        return work

    width = q * (one - lam)
    split_gap = width + (half - q)
    work += 4
    if split_gap > zero:
        ratio = lam
        z = one
        cosine = zero
        if q > half:
            ratio = scalar_t(2) * (lam * q)
            z = split_gap / width
            cosine = wp.sqrt((q - half) / width)
            work += 4 + int(angles)
        work += 2 + 2 * int(regular_log)
        work += _lower_ops(wp.sqrt(lam), ratio, wp.sqrt(z), cosine, regular_log, inverse, direct)
    if q > half:
        lo = one - q
        hi = wp.min(lo + width, half)
        cosine = zero
        if split_gap > zero:
            cosine = wp.sqrt(split_gap / width)
            work += 5
        work += 9 + int(lo > zero) + int(regular_log) + int(inverse) + int(direct)
        work += _affine_ops(cosine, lo / hi, lo > zero, True)
        work += _cubic_ops(regular_log, inverse, direct)
    return work


@wp.kernel(enable_backward=False)
def _count_clipped(chart: wp.array2d(dtype=scalar_t), out: wp.array(dtype=wp.vec4i)):
    i = wp.tid()
    a, x = chart[i, 0], chart[i, 1]
    out[i] = wp.vec4i(clipped_ops(a, x, True, False, False), clipped_ops(a, x, False, True, False),
                     clipped_ops(a, x, False, False, True), clipped_ops(a, x, True, True, True))


@wp.kernel(enable_backward=False)
def _count_whole(chart: wp.array2d(dtype=scalar_t), out: wp.array(dtype=wp.vec4i)):
    i = wp.tid()
    lam, q = chart[i, 0], chart[i, 1]
    out[i] = wp.vec4i(whole_ops(lam, q, True, False, False), whole_ops(lam, q, False, True, False),
                     whole_ops(lam, q, False, False, True), whole_ops(lam, q, True, True, True))


def count_operations(chart, regime, count):
    out = wp.empty(count, dtype=wp.vec4i, device=chart.device)
    wp.launch(_count_clipped if regime == "clipped" else _count_whole, count, inputs=[chart],
              outputs=[out], device=chart.device)
    return out.list()


def mean_operations(chart, regime, count, names):
    rows = count_operations(chart, regime, count)
    return {
        "sample_count": count,
        "mean_work": {name: {"ops": mean(row[i] for row in rows)} for i, name in enumerate(names)},
        "shared_mean": {"ops": mean(row[3] for row in rows)},
    }
