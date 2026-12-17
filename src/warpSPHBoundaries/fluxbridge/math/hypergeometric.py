"""Real Gauss hypergeometric evaluation at Core precision."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .elementary import log1p
from .elliptic import legendre_fe


# Fixed cap on the terms of one generic series chart.
_CAP = 128 if scalar_t == wp.float32 else 256
# Limit cancellation by screening the absolute term mass against the sum.
# This ratio alone cannot bound the errors in the individual terms.
_MASS_LIMIT = 64.0
_FRACTION_PAIRS = 8 if scalar_t == wp.float32 else 12
_UNIT_ROUNDOFF = 2.0**(-24 if scalar_t == wp.float32 else -53)
_POSITIVE_SERIES_RADIUS = _UNIT_ROUNDOFF**(1.0/_CAP)
_MIN_NORMAL = 2.0**(-126 if scalar_t == wp.float32 else -1022)
_TWO_OVER_PI = 0.63661977236758134308
_GAMMA_LIMIT = 20 if scalar_t == wp.float32 else 32
_GAMMA_RATIO_BOUND = 2.0**(30 if scalar_t == wp.float32 else 250)
_GAMMA_RATIO_STEP = _GAMMA_RATIO_BOUND*_GAMMA_RATIO_BOUND
_PI = 3.14159265358979323846
_EXP_EULER = 1.7810724179901979852
_GAMMA_CENTER = 0.56145948356688516982
_GAMMA_CENTER_ERROR = 1.8507291639647682148e-9 if scalar_t == wp.float32 else 3.8457112988689247625e-17
_LOG_INV_ROUNDOFF = (24 if scalar_t == wp.float32 else 53)*0.69314718055994530942
# Taylor coefficients of 1/Gamma(1+t) after the constant term.
# Maple 75 derives them and checks both value and divided-difference tails.
_RECIPROCAL_GAMMA = (
    5.7721566490153286061e-01, -6.5587807152025388108e-01, -4.2002635034095235529e-02,
    1.6653861138229148950e-01, -4.2197734555544336748e-02, -9.6219715278769735621e-03,
    7.2189432466630995424e-03, -1.1651675918590651121e-03, -2.1524167411495097282e-04,
    1.2805028238811618615e-04, -2.0134854780788238656e-05, -1.2504934821426706573e-06,
    1.1330272319816958824e-06, -2.0563384169776071035e-07, 6.1160951044814158179e-09,
    5.0020076444692229301e-09, -1.1812745704870201446e-09, 1.0434267116911005105e-10,
    7.7822634399050712540e-12, -3.6968056186422057082e-12, 5.1003702874544759790e-13,
)[:13 if scalar_t == wp.float32 else 21][::-1]  # Horner order


@wp.func
def _terminating_degree(parameter: scalar_t) -> int:
    if scalar_t(-wp.static(_CAP)) <= parameter and parameter <= scalar_t(0) and wp.floor(parameter) == parameter:
        return int(-parameter)
    return wp.static(_CAP+1)


@wp.func
def _power_of_complement(exponent: scalar_t, z: scalar_t) -> scalar_t:
    one = scalar_t(1)
    if wp.abs(z) <= scalar_t(0.25):
        return wp.exp(exponent*log1p(-z))
    base = one-z
    value = wp.pow(base, exponent)
    if base == scalar_t(0) or not wp.isfinite(value):
        return value
    # First-order correction for the rounding of 1-z. The residual
    # uses the larger addend in the first subtraction.
    residual = wp.where(wp.abs(z) <= one, (one-base)-z, (-z-base)+one)
    return value + value*(exponent*(residual/base))


@wp.func
def _transform_value(value: scalar_t, exponent: scalar_t, z: scalar_t) -> scalar_t:
    scale = _power_of_complement(exponent, z)
    result = value*scale
    if scale < scalar_t(wp.static(_MIN_NORMAL)) or not wp.isfinite(result):
        return scalar_t(wp.nan)
    return result


@wp.func
def _local_series(a: scalar_t, a_error: scalar_t, b: scalar_t, b_error: scalar_t, c: scalar_t,
                  c_error: scalar_t, z: scalar_t, degree: int) -> tuple[scalar_t, scalar_t]:
    """Return the Gauss series and its absolute term mass; NaN if unresolved.

    The errors are rounding residuals of the parameters. They are added to
    each affine factor, so that a factor such as c+n that cancels to a small
    value keeps its accuracy.
    """
    zero, one = scalar_t(0), scalar_t(1)
    bad = scalar_t(wp.nan)
    if z == zero or degree == 0:
        return one, one
    terminates = degree <= wp.static(_CAP)
    if not terminates and (wp.abs(z) >= one or c <= scalar_t(-wp.static(_CAP))):
        return bad, bad
    term, total, mass = scalar_t(1), scalar_t(1), scalar_t(1)
    normalizer = scalar_t(1)
    compensation = scalar_t(0)
    start = int(0)
    c_initial = c+c_error
    if wp.abs(c_initial) < scalar_t(wp.static(_MIN_NORMAL)):
        # Sum (c/u) F so the first ratio cannot overflow before
        # multiplication by the other numerator factor.
        scale = scalar_t(wp.static(1/_UNIT_ROUNDOFF))
        normalizer = c_initial*scale
        term = (a+a_error)*(z*((b+b_error)*scale))
        total = normalizer+term
        mass = wp.abs(normalizer)+wp.abs(term)
        compensation = (total-normalizer)-term
        start = 1
    converged = bool(terminates)
    argument = wp.abs(z)
    # For k >= 1 these affine factors lie between zero and one.
    bounded_by_argument = (c_initial > zero and
                           ((a+one)+a_error) >= zero and ((a-one)+a_error) <= zero and
                           ((b+one)+b_error) >= zero and ((b-c)+(b_error-c_error)) <= zero)
    for i in range(start, wp.static(_CAP)):
        if terminates and i >= degree:
            break
        n = scalar_t(i)
        term *= (((a+n)+a_error)/((c+n)+c_error))*((z*((b+n)+b_error))/(n+one))
        mass += wp.abs(term)
        corrected = term-compensation
        following = total+corrected
        compensation = (following-total)-corrected
        total = following
        if not terminates:
            ratio = argument
            if not bounded_by_argument:
                # Each affine ratio is monotone before taking its absolute
                # value; use its value at the next index or at infinity.
                k = n+one
                next_c = (c+k)+c_error
                ratio = one
                if next_c > zero:
                    next_a, next_b = wp.abs((a+k)+a_error), wp.abs((b+k)+b_error)
                    first = wp.max(one, next_a/next_c)*wp.max(one, next_b/(k+one))
                    second = wp.max(one, next_b/next_c)*wp.max(one, next_a/(k+one))
                    ratio = argument*wp.min(first, second)
            if ratio < one and wp.abs(term)*ratio <= (one-ratio)*scalar_t(wp.static(_UNIT_ROUNDOFF))*mass:
                converged = True
                break
    if not converged or not wp.isfinite(mass):
        return bad, bad
    return total/normalizer, mass/wp.abs(normalizer)


@wp.func
def _local_polynomial(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t, degree: int) -> scalar_t:
    zero = scalar_t(0)
    total, mass = _local_series(a, zero, b, zero, c, zero, z, degree)
    if mass > scalar_t(wp.static(_MASS_LIMIT))*wp.abs(total):
        return scalar_t(wp.nan)
    return total


@wp.func
def _beta_fraction(b: scalar_t, c: scalar_t, z: scalar_t) -> scalar_t:
    """Gauss's fraction for F(1,b;c;z), bracketed by two terminal tails."""
    one = scalar_t(1)
    pairs = scalar_t(wp.static(_FRACTION_PAIRS))
    denominator = c+scalar_t(2)*pairs-one
    even = pairs/denominator
    lower = wp.where(z < scalar_t(0), scalar_t(0), one)
    upper = wp.where(z < scalar_t(0), one, one/(one-z*((c+pairs-one)/denominator)))
    gap = c-b
    condition = scalar_t(0)
    for i in range(wp.static(_FRACTION_PAIRS), 0, -1):
        m = scalar_t(i-1)
        denominator = c+scalar_t(2)*m
        odd = (b+m)/denominator
        complement = (gap+m)/denominator
        previous = scalar_t(0)
        previous_complement = one
        if i > 1:
            previous = m/(denominator-one)
            previous_complement = (c+(m-one))/(denominator-one)
        coefficient = z*complement*even
        lower = one/(one-coefficient*lower)
        upper = one/(one-coefficient*upper)
        gain = wp.max(wp.abs(lower-one), wp.abs(upper-one))
        condition = scalar_t(2)+(scalar_t(3)+condition)*gain
        coefficient = z*previous_complement*odd
        lower = one/(one-coefficient*lower)
        upper = one/(one-coefficient*upper)
        gain = wp.max(wp.abs(lower-one), wp.abs(upper-one))
        condition = scalar_t(2)+(scalar_t(3)+condition)*gain
        even = previous
    value = lower + scalar_t(0.5)*(upper-lower)
    if (value > scalar_t(0) and wp.isfinite(value) and condition <= scalar_t(12)
            and wp.abs(upper-lower) <= scalar_t(wp.static(2*_UNIT_ROUNDOFF))*value):
        return value
    return scalar_t(wp.nan)


@wp.func
def _chart(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t, degree: int) -> scalar_t:
    value = _local_polynomial(a, b, c, z, degree)
    if not wp.isnan(value):
        return value
    if z < scalar_t(1):
        if a == scalar_t(1) and scalar_t(0) < b and b < c:
            return _beta_fraction(b, c, z)
        if b == scalar_t(1) and scalar_t(0) < a and a < c:
            return _beta_fraction(a, c, z)
    return scalar_t(wp.nan)


@wp.func
def _reciprocal_gamma_polynomial(t: scalar_t) -> scalar_t:
    polynomial = wp.static(scalar_t(_RECIPROCAL_GAMMA[0]))
    for i in range(1, wp.static(len(_RECIPROCAL_GAMMA))):
        polynomial = t*polynomial+wp.static(scalar_t(_RECIPROCAL_GAMMA[i]))
    return polynomial


@wp.func
def _reciprocal_gamma(x: scalar_t, error: scalar_t) -> scalar_t:
    """Reciprocal gamma on the bounded interval used by the connection formula."""
    nearest = wp.round(x)
    t = (x-nearest)+error
    value = scalar_t(1)+t*_reciprocal_gamma_polynomial(t)
    shift = int(nearest)-1
    correction = scalar_t(0)
    if shift > 0:
        factor = scalar_t(1)
        for i in range(1, shift+1):
            distance = x-scalar_t(i)
            factor *= distance
            correction += error/distance
        value /= factor
        return value-value*correction
    if shift < 0:
        for i in range(-shift-1):
            distance = x+scalar_t(i)
            value *= distance
            correction += error/distance
        value *= t
    return value+value*correction


@wp.func
def _addition_error(a: scalar_t, b: scalar_t, total: scalar_t) -> scalar_t:
    # TwoSum: recover the residual of a+b without assuming an addend order.
    part = total-a
    return (a-(total-part))+(b-part)


@wp.func
def _positive_ratio_increment(x: scalar_t, error: scalar_t, e: scalar_t) -> scalar_t:
    """Return (G(x+e)/G(x)-1)/e for positive x, including e=0."""
    one = scalar_t(1)
    nearest = wp.round(x+(error+scalar_t(0.5)*e))
    t = (x-nearest)+error
    u = t+e
    p = wp.static(scalar_t(_RECIPROCAL_GAMMA[0]))
    divided = scalar_t(0)
    for i in range(1, wp.static(len(_RECIPROCAL_GAMMA))):
        divided = u*divided+p
        p = t*p+wp.static(scalar_t(_RECIPROCAL_GAMMA[i]))
    q = (u*divided+p)/(one+t*p)
    if nearest == scalar_t(0):
        return q+(one+e*q)/(x+error)
    for i in range(1, int(nearest)):
        q -= (one+e*q)/((x-scalar_t(i))+(error+e))
    return q


@wp.func
def _gamma_pair(a: scalar_t, a_error: scalar_t, order: int, e: scalar_t) -> tuple[scalar_t, scalar_t]:
    """Return G(a) and (a)_m [G(a+m+e)-G(a+m)]/e, including e=0."""
    m = scalar_t(order)
    x = a+m
    error = a_error+_addition_error(a, m, x)
    if x >= scalar_t(0.5):
        value = _reciprocal_gamma(a, a_error)
        return value, value*_positive_ratio_increment(x, error, e)

    # G(t) = t G(t+1), so its divided difference satisfies
    # D(t) = G(t+1) + (t+e) D(t+1). This stays regular at every zero
    # of G, where forming the ratio G(t+e)/G(t) would be singular.
    steps = int(wp.ceil(scalar_t(0.5)-x))
    shifted = x+scalar_t(steps)
    residual = error+_addition_error(x, scalar_t(steps), shifted)
    value = _reciprocal_gamma(shifted, residual)
    delta = value*_positive_ratio_increment(shifted, residual, e)
    for j in range(steps):
        k = scalar_t(steps-1-j)
        t = x+k
        t += error+_addition_error(x, k, t)
        delta = value+(t+e)*delta
        value *= t
    # Multiply G(x) and D(x) by the same (a)_m, with x = a+m.
    for j in range(order):
        factor = (a+scalar_t(j))+a_error
        value *= factor
        delta *= factor
    return value, delta


@wp.func
def _zero_gap_power(w: scalar_t, e: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t]:
    """Return the ordinary, divided-difference, and mass factors of w^e G(1+e)."""
    one = scalar_t(1)
    gamma = wp.static(scalar_t(_RECIPROCAL_GAMMA[-1]))
    polynomial = wp.static(scalar_t(_RECIPROCAL_GAMMA[0]))
    for i in range(1, wp.static(len(_RECIPROCAL_GAMMA)-1)):
        polynomial = e*polynomial+wp.static(scalar_t(_RECIPROCAL_GAMMA[i]))
    delta = e*polynomial
    q = gamma+delta
    x = e*q
    residual = scalar_t(0)
    if e != scalar_t(0):
        residual = (log1p(x)-x)/e
    center = scalar_t(wp.static(_GAMMA_CENTER))
    if w >= scalar_t(0.5)*center:
        # w-center is exact by Sterbenz's lemma. Preserve the small
        # first-order logarithm when w is adjacent to exp(-gamma).
        delta_w = (w-center)-scalar_t(wp.static(_GAMMA_CENTER_ERROR))
        main = log1p(delta_w/center)
    else:
        argument = w
        offset = scalar_t(0)
        if w < scalar_t(wp.static(_MIN_NORMAL)):
            argument = w*scalar_t(wp.static(1/_UNIT_ROUNDOFF))
            offset = scalar_t(wp.static(_LOG_INV_ROUNDOFF))
        main = wp.log(argument*scalar_t(wp.static(_EXP_EULER)))-offset
    logarithm = main+(delta+residual)
    power = wp.exp(e*logarithm)
    exponential_ratio = scalar_t(1)
    if power != one:
        exponential_ratio = (power-one)/wp.log(power)
    divided = logarithm*exponential_ratio
    mass = wp.abs(exponential_ratio)*(wp.abs(main)+wp.abs(delta)+wp.abs(residual))
    return power, divided, mass


@wp.func
def _normalized_zero_gap_seed(a: scalar_t, a_error: scalar_t, b: scalar_t, b_error: scalar_t,
                              xe: scalar_t, ye: scalar_t, c: scalar_t, w: scalar_t,
                              e: scalar_t) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t]:
    """The zero-gap paired seeds divided by G(c) and an optional common scale."""
    one = scalar_t(1)
    aa, bb = a+a_error, b+b_error
    ua = one+aa*_reciprocal_gamma_polynomial(aa)
    ub = one+bb*_reciprocal_gamma_polynomial(bb)
    ux = one+xe*_reciprocal_gamma_polynomial(xe)
    uy = one+ye*_reciprocal_gamma_polynomial(ye)
    uc = one+c*_reciprocal_gamma_polynomial(c)
    u = one+a
    v = one+b
    da = ua*_positive_ratio_increment(u, _addition_error(one, a, u)+a_error, e)
    db = ub*_positive_ratio_increment(v, _addition_error(one, b, v)+b_error, e)
    first = da*ub
    second = ux*db
    third = -(ux*uy)*_reciprocal_gamma_polynomial(-e)
    regular = ux*uy+e*third
    product = ua*ub
    power, divided, power_mass = _zero_gap_power(w, e)

    if wp.abs(aa) > wp.abs(bb):
        aa, bb = bb, aa
    denominator = c
    if wp.abs(c) < scalar_t(wp.static(_MIN_NORMAL)):
        factor = scalar_t(wp.static(1/_UNIT_ROUNDOFF))
        denominator *= factor
        bb *= factor
    ratio = (aa/denominator)*bb
    normalization = wp.max(one, wp.abs(ratio))
    weight = ratio/normalization
    constant = regular/normalization
    difference = (constant+weight*((first+second+third)-product*divided))/uc
    ordinary = (weight*product*power)/uc
    mass = (wp.abs(constant)+wp.abs(weight)*(wp.abs(first)+wp.abs(second)+wp.abs(third)
            +wp.abs(product)*power_mass))/wp.abs(uc)
    return difference, ordinary, mass, normalization


@wp.func
def _integer_gap(a: scalar_t, a_error: scalar_t, b: scalar_t, b_error: scalar_t,
                 xe: scalar_t, xe_error: scalar_t, ye: scalar_t, ye_error: scalar_t,
                 c: scalar_t, w: scalar_t, order: int, e: scalar_t) -> scalar_t:
    """Pair the two Frobenius series for c-a-b near a nonnegative integer.

    xe=a+m+e and ye=b+m+e are passed with their residuals: they equal
    parameters of the caller (c-b and c-a), and adding e to a+m would lose
    their relative accuracy when they are small.
    """
    zero, one = scalar_t(0), scalar_t(1)
    bad = scalar_t(wp.nan)
    m = scalar_t(order)
    x, y = a+m, b+m
    x_error = a_error+_addition_error(a, m, x)
    y_error = b_error+_addition_error(b, m, y)
    # First m terms of the regular branch, before pairing begins.
    prefix = scalar_t(0)
    weight = scalar_t(1)
    g = _reciprocal_gamma(c, zero)
    prefix_mass = scalar_t(0)
    if order > 0:
        me = m+e
        coefficient = _reciprocal_gamma(xe, xe_error)
        coefficient *= _reciprocal_gamma(ye, ye_error)
        coefficient /= g*_reciprocal_gamma(me, _addition_error(m, e, me))
        term = coefficient
        prefix += coefficient
        prefix_mass += wp.abs(coefficient)
        weight = w
        for i in range(1, order):
            n = scalar_t(i)
            previous = n-one
            term *= (w*((a+previous)+a_error)/((n-m)-e))*(((b+previous)+b_error)/n)
            prefix += term
            prefix_mass += wp.abs(term)
            weight *= w/(n+one)

    normalization = scalar_t(1)
    actual_xe, actual_ye = xe+xe_error, ye+ye_error
    half = scalar_t(0.5)
    if (order == 0 and wp.max(wp.abs(a+a_error), wp.abs(b+b_error)) <= half
            and wp.max(wp.abs(actual_xe), wp.abs(actual_ye)) <= half and wp.abs(c) <= half):
        # In this polynomial interval use G(t)=t G(1+t).
        # (a+e)(b+e)-ab=e c isolates the common denominator.
        difference, ordinary, mass, normalization = _normalized_zero_gap_seed(
            a, a_error, b, b_error, actual_xe, actual_ye, c, w, e)
        scale = scalar_t(1)
    else:
        # Absorb G(a)G(b) into the two Frobenius branches before dividing
        # their difference. The divided differences are regular at poles.
        ga, da = _gamma_pair(a, a_error, order, e)
        gb, db = _gamma_pair(b, b_error, order, e)
        product = ga*gb
        shifted_a, shifted_b = ga+e*da, gb+e*db
        first = da*gb
        second = shifted_a*db
        third = -(shifted_a*shifted_b)*_reciprocal_gamma_polynomial(-e)
        if order == 0:
            power, divided, coefficient_mass = _zero_gap_power(w, e)
            qb = product*divided
            qb_mass = wp.abs(product)*coefficient_mass
            ordinary = product*power
        else:
            qm = _positive_ratio_increment(m+one, zero, e)
            log_w = wp.log(w)
            power = wp.exp(e*log_w)
            qw = log_w
            if power != one:
                qw *= (power-one)/wp.log(power)
            qb = product*(qw+power*qm)
            qb_mass = wp.abs(product)*(wp.abs(qw)+wp.abs(power*qm))
            ordinary = product*power*(one+e*qm)
        difference = (first+second+third)-qb
        mass = wp.abs(first)+wp.abs(second)+wp.abs(third)+qb_mass
        scale = weight/g
    angle = scalar_t(wp.static(_PI))*e
    square = angle*angle
    # sin(angle)/angle on [-pi/8, pi/8], including its value at zero.
    sinc_tail = wp.static(scalar_t(-1.0/5040.0))
    if wp.static(scalar_t == wp.float64):
        sinc_tail += square*(wp.static(scalar_t(1.0/362880.0))
                             +square*(wp.static(scalar_t(-1.0/39916800.0))
                                      +square*wp.static(scalar_t(1.0/6227020800.0))))
    sinc = one+square*(wp.static(scalar_t(-1.0/6.0))
                       +square*(wp.static(scalar_t(1.0/120.0))+square*sinc_tail))
    scale /= sinc
    if order % 2 != 0:
        scale = -scale

    total = difference
    compensation = scalar_t(0)
    converged = bool(False)
    for i in range(wp.static(_CAP)):
        n = scalar_t(i)
        lower, upper = n+one, n+one+m
        ax = ((x+n)+x_error)/upper
        ay = ((y+n)+y_error)/(lower-e)
        bx = ((xe+n)+xe_error)/(upper+e)
        by = ((ye+n)+ye_error)/lower
        dx = ((a-one)+a_error)/(upper*(upper+e))
        dy = ((ye-one)+ye_error)/((lower-e)*lower)
        difference = (w*(ax*ay))*difference+(w*(dx*ay+bx*dy))*ordinary
        ordinary *= w*(bx*by)
        mass += wp.abs(difference)
        corrected = difference-compensation
        following = total+corrected
        compensation = (following-total)-corrected
        total = following

        # Bound both step ratios and their divided difference beyond
        # this term by the affine factors at the next index or their limit one.
        k = n+one
        lower, upper = k+one, k+one+m
        ax = wp.max(one, wp.abs((x+k)+x_error)/upper)
        ay = wp.max(one, wp.abs((y+k)+y_error)/(lower-e))
        bx = wp.max(one, wp.abs((xe+k)+xe_error)/(upper+e))
        by = wp.max(one, wp.abs((ye+k)+ye_error)/lower)
        q = w*wp.max(ax*ay, bx*by)
        if q < one:
            r = w*(wp.abs((a-one)+a_error)*ay/(upper*(upper+e))
                   +bx*wp.abs((ye-one)+ye_error)/((lower-e)*lower))
            tail = (wp.abs(difference)*q+r*wp.abs(ordinary)/(one-q))/(one-q)
            if wp.abs(scale)*tail <= scalar_t(wp.static(_UNIT_ROUNDOFF))*wp.abs(prefix+scale*total):
                converged = True
                break
    value = prefix+scale*total
    if (not converged or not wp.isfinite(value)
            or prefix_mass+wp.abs(scale)*mass > scalar_t(wp.static(_MASS_LIMIT))*wp.abs(value)):
        return bad
    return value*normalization


@wp.func
def _scale_gap_power(value: scalar_t, w: scalar_t, gap: scalar_t, error: scalar_t) -> scalar_t:
    # Splitting the power retains a normal product when w**gap alone
    # underflows or overflows.
    half_power = wp.pow(w, scalar_t(0.5)*gap)
    value = (value*half_power)*half_power
    if error != scalar_t(0):
        value += value*(error*wp.log(w))
    return value


@wp.func
def _balance_gamma_factor(value: scalar_t) -> tuple[scalar_t, int]:
    """Keep a nonzero gamma factor in range using exact powers of two."""
    exponent = int(0)
    for _ in range(2):
        if wp.abs(value) < scalar_t(wp.static(1/_GAMMA_RATIO_BOUND)):
            value *= scalar_t(wp.static(_GAMMA_RATIO_STEP))
            exponent -= 1
        elif wp.abs(value) > scalar_t(wp.static(_GAMMA_RATIO_BOUND)):
            value *= scalar_t(wp.static(1/_GAMMA_RATIO_STEP))
            exponent += 1
        else:
            break
    return value, exponent


@wp.func
def _near_one(a: scalar_t, b: scalar_t, b_error: scalar_t, c: scalar_t, w: scalar_t) -> scalar_t:
    """Connection formula in w=1-z; b_error is the rounding residual of b."""
    zero, one = scalar_t(0), scalar_t(1)
    bad = scalar_t(wp.nan)
    limit = scalar_t(wp.static(_GAMMA_LIMIT))
    if ((c <= zero and wp.floor(c) == c) or wp.abs(c) > limit or wp.max(wp.abs(a), wp.abs(b)) > limit
            or w >= scalar_t(1)):
        return bad
    left, right = c-a, c-b
    # c-b recovers a small parameter of a Pfaff caller; keep its residual.
    right_error = _addition_error(c, -b, right)-b_error
    d = right-a
    error = right_error+_addition_error(right, -a, d)
    gap = d+error
    if w == zero and gap <= zero:
        if a > zero and b > zero and (c > zero or int(wp.floor(c)) % 2 == 0):
            return scalar_t(wp.inf)
        return bad
    if wp.max(wp.abs(gap), wp.max(wp.abs(left), wp.abs(right))) > limit:
        return bad
    shift = (d-gap)+error
    left_error = _addition_error(c, -a, left)
    if w == zero:
        first = _reciprocal_gamma(left, left_error)
        second = _reciprocal_gamma(right, right_error)
        base = _reciprocal_gamma(c, zero)
        difference = _reciprocal_gamma(gap, shift)
        numerator = first*second
        denominator = base*difference
        normal = scalar_t(wp.static(_MIN_NORMAL))
        if (wp.abs(numerator) >= normal and wp.abs(denominator) >= normal
                and wp.isfinite(numerator) and wp.isfinite(denominator)):
            value = numerator/denominator
        elif first == zero or second == zero:
            value = zero
        elif base != zero and difference != zero:
            first, first_exponent = _balance_gamma_factor(first)
            second, second_exponent = _balance_gamma_factor(second)
            base, base_exponent = _balance_gamma_factor(base)
            difference, difference_exponent = _balance_gamma_factor(difference)
            value = (first*second)/(base*difference)
            exponent = first_exponent+second_exponent-base_exponent-difference_exponent
            power_step = wp.where(exponent > 0, scalar_t(wp.static(_GAMMA_RATIO_STEP)),
                                  scalar_t(wp.static(1/_GAMMA_RATIO_STEP)))
            for _ in range(wp.abs(exponent)):
                value *= power_step
        else:
            return bad
        return wp.where(wp.isfinite(value), value, bad)
    nearest = wp.round(gap)
    e = (d-nearest)+error
    distance = wp.abs(e)
    overlap = scalar_t(0.125)
    if distance <= overlap:
        flip = nearest < zero
        # a+m+e and b+m+e are c-b and c-a, or a and b after Euler's transformation.
        value = _integer_gap(wp.where(flip, right, a), wp.where(flip, right_error, zero),
                             wp.where(flip, left, b), wp.where(flip, left_error, b_error),
                             wp.where(flip, a, right), wp.where(flip, zero, right_error),
                             wp.where(flip, b, left), wp.where(flip, b_error, left_error),
                             c, w, int(wp.abs(nearest)), wp.where(flip, -e, e))
        if flip:
            value = _scale_gap_power(value, w, gap, shift)
        if wp.isfinite(value):
            return value
    # The general formula also serves a rejected pairing, for instance at a
    # gamma pole of a+m. Its branch cancellation grows like 1/|e| and is
    # rejected by the mass screen.
    below, above = one-gap, one+gap
    below_error = _addition_error(one, -gap, below)-shift
    above_error = _addition_error(one, gap, above)+shift
    first, first_mass = _local_series(a, zero, b, b_error, below, below_error, w,
                                      wp.min(_terminating_degree(a), _terminating_degree(b)))
    second, second_mass = _local_series(left, left_error, right, right_error, above, above_error, w,
                                        wp.min(_terminating_degree(left), _terminating_degree(right)))
    if wp.isnan(first) or wp.isnan(second):
        return bad
    g = _reciprocal_gamma(c, zero)
    regular_scale = ((_reciprocal_gamma(left, left_error)*_reciprocal_gamma(right, right_error))
                     /(g*_reciprocal_gamma(gap, shift)))
    singular_scale = _scale_gap_power((_reciprocal_gamma(a, zero)*_reciprocal_gamma(b, zero))
                                      /(g*_reciprocal_gamma(-gap, -shift)), w, gap, shift)
    value = first*regular_scale+second*singular_scale
    # Screen cancellation within and between both branches against the result.
    mass = wp.abs(regular_scale)*first_mass+wp.abs(singular_scale)*second_mass
    if not wp.isfinite(value) or mass > scalar_t(wp.static(_MASS_LIMIT))*wp.abs(value):
        return bad
    return value


_vec4 = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def _pochhammer_ratio(x: scalar_t, y: scalar_t, degree: int) -> scalar_t:
    """(x)_m/(y)_m for m = degree."""
    value = scalar_t(1)
    for k in range(degree):
        value *= (x+scalar_t(k))/(y+scalar_t(k))
    return value


@wp.func
def _no_denominator_zero(c: scalar_t, degree: int) -> bool:
    # (c)_k is nonzero for k <= degree unless c is an integer in [1-degree, 0].
    return not (wp.floor(c) == c and c <= scalar_t(0) and c > -scalar_t(degree))


@wp.func
def _polynomial_candidate(form: int, m: int, b: scalar_t, c: scalar_t, z: scalar_t) -> scalar_t:
    """F(-m,b;c;z) in one of four exact polynomial forms, NaN if not usable.

    0: z. 1: Pfaff, (1-z)^m F(-m,c-b;c;z/(z-1)). 2: DLMF 15.8.7,
    ((c-b)_m/(c)_m) F(-m,b;b-c-m+1;1-z). 3: DLMF 15.8.6,
    ((b)_m/(c)_m)(-z)^m F(-m,1-c-m;1-b-m;1/z).
    """
    one = scalar_t(1)
    bad = scalar_t(wp.nan)
    em = scalar_t(m)
    zero = scalar_t(0)
    shift = scalar_t(m-1)
    numerator, denominator, w, ratio, base = b, c, z, one, one
    numerator_error, denominator_error = zero, zero
    # Carry the residuals of the transformed parameters: the series factors
    # at the last orders cancel back to b, c or b-c.
    if form == 1:
        if z == one:
            return bad
        numerator, w, base = c-b, z/(z-one), one-z
        numerator_error = _addition_error(c, -b, numerator)
    elif form == 2:
        difference = b-c
        denominator, w = difference-shift, one-z
        denominator_error = _addition_error(b, -c, difference)+_addition_error(difference, -shift, denominator)
        ratio = _pochhammer_ratio(c-b, c, m)
    elif form == 3:
        if z == zero:
            return bad
        numerator, denominator, w, base = -c-shift, -b-shift, one/z, -z
        numerator_error = _addition_error(-c, -shift, numerator)
        denominator_error = _addition_error(-b, -shift, denominator)
        ratio = _pochhammer_ratio(b, c, m)
    if denominator_error == zero and not _no_denominator_zero(denominator, m):
        return bad
    total, mass = _local_series(-em, zero, numerator, numerator_error, denominator, denominator_error, w, m)
    if mass > scalar_t(wp.static(_MASS_LIMIT))*wp.abs(total):
        return bad
    # Apply base**m as two half powers so that a representable result does
    # not overflow in the power alone.
    half = wp.pow(wp.abs(base), scalar_t(0.5)*em)
    value = ((ratio*total)*half)*half
    if base < scalar_t(0) and m % 2 != 0:
        value = -value
    return value


@wp.func
def _polynomial(m: int, b: scalar_t, c: scalar_t, z: scalar_t) -> scalar_t:
    """Terminating F(-m,b;c;z) by the exact form with the smallest argument."""
    one = scalar_t(1)
    magnitude = _vec4(
        wp.abs(z), wp.where(z == one, scalar_t(wp.inf), wp.abs(z/(z-one))), wp.abs(one-z),
        wp.where(z == scalar_t(0), scalar_t(wp.inf), one/wp.abs(z)))
    # Try the four forms in order of increasing argument magnitude.
    tried = int(0)
    value = scalar_t(wp.nan)
    for _ in range(4):
        best = int(-1)
        for form in range(4):
            if (tried >> form) & 1 == 0 and (best < 0 or magnitude[form] < magnitude[best]):
                best = form
        tried |= 1 << best
        value = _polynomial_candidate(best, m, b, c, z)
        if not wp.isnan(value):
            return value
    return value


@wp.func
def _euler(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t, degree: int) -> scalar_t:
    """Euler's transformation (1-z)^(c-a-b) F(c-a,c-b;c;z) for z < 1."""
    left, right = c-a, c-b
    value = _chart(left, right, c, z, degree)
    if wp.isnan(value):
        return value
    exponent = left-b
    error = _addition_error(c, -a, left)+_addition_error(left, -b, exponent)
    rounded = exponent+error
    value = _transform_value(value, rounded, z)
    shift = (exponent-rounded)+error
    if shift != scalar_t(0):
        value += value*(shift*log1p(-z))
    return value


@wp.func
def hyp2f1(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t) -> scalar_t:
    """Return principal real 2F1 at Core precision, or NaN if unresolved.

    The coverage target is |a|, |b|, |c| <= 2 and terminating F(-m,b;c;z)
    with m <= 16 and |b|, |c| <= 2, at relative condition number <= 64.
    The term-mass and convergence screens do not prove accuracy or coverage
    for all such inputs. See docs/derivations/gauss-hypergeometric.md.
    """
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    bad = scalar_t(wp.nan)
    if not (wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c) and wp.isfinite(z)):
        return bad
    a, b = wp.min(a, b), wp.max(a, b)
    degree = wp.min(_terminating_degree(a), _terminating_degree(b))
    if z == zero:
        return one
    if c <= zero and wp.floor(c) == c:
        if degree > wp.static(_CAP) or scalar_t(degree) > -c:
            return bad
        return _local_polynomial(a, b, c, z, degree)
    if degree == 0:
        return one
    if degree <= wp.static(_CAP):
        return _polynomial(degree, wp.where(_terminating_degree(a) == degree, b, a), c, z)
    if z <= one:
        if a == c or b == c:
            exponent = -wp.where(a == c, b, a)
            return _power_of_complement(exponent, z)
        if c == one and b == half and (a == half or a == -half):
            if z < zero:
                complement = one/(one-z)
                first, second = legendre_fe(one, zero, complement)
                root = wp.sqrt(one-z)
                return scalar_t(wp.static(_TWO_OVER_PI))*wp.where(a == half, first/root, second*root)
            first, second = legendre_fe(one, zero, one-z)
            return scalar_t(wp.static(_TWO_OVER_PI))*wp.where(a == half, first, second)
        if a == one and b == one and c == scalar_t(2):
            return -log1p(-z)/z
        if c == scalar_t(1.5):
            if (a == half and b == half) or (a == one and b == one):
                root = wp.sqrt(wp.abs(z))
                angle = wp.atan2(root, wp.sqrt(one-z))
                if z < zero:
                    angle = log1p(root+(-z)/(one+wp.sqrt(one-z)))
                value = angle/root
                if a == one:
                    value /= wp.sqrt(one-z)
                return value
            if a == half and b == one:
                if z < zero:
                    root = wp.sqrt(-z)
                    return wp.atan(root)/root
                if z == one:
                    return scalar_t(wp.inf)
                root = wp.sqrt(z)
                return log1p(((scalar_t(2)*root)*(one+root))/(one-z))/(scalar_t(2)*root)
        if z == one and (a == one or b == one):
            parameter = wp.where(a == one, b, a)
            if zero < parameter and parameter < c:
                # Subtract the quantity close to c first to preserve a
                # small positive c-parameter-1 even when c-parameter rounds to 1.
                gap = wp.where(c <= scalar_t(2), (c-one)-parameter, (c-parameter)-one)
                if gap <= zero:
                    return scalar_t(wp.inf)
                return (c-one)/gap

    if z > one:
        return bad
    if z == one:
        return _near_one(a, b, zero, c, zero)
    # A local series converges like |z|^n. Try it first only for |z| <= 1/2;
    # otherwise transformations with smaller arguments go first and the long
    # local charts are the last resort.
    short = wp.abs(z) <= half
    local_first = short or (zero < z and zero < a and zero < c
                            and z <= scalar_t(wp.static(_POSITIVE_SERIES_RADIUS)))
    if local_first:
        value = _chart(a, b, c, z, degree)
        if not wp.isnan(value):
            return value
    if c > zero and (c == scalar_t(2)*a or c == scalar_t(2)*b):
        other = wp.where(c == scalar_t(2)*a, b, a)
        left, right = half*other, half*other+half
        argument = z/(scalar_t(2)-z)
        value = _chart(left, right, half*c+half, argument*argument,
                       wp.min(_terminating_degree(left), _terminating_degree(right)))
        if not wp.isnan(value):
            return _transform_value(value, -other, half*z)
    if z < zero:
        # Pfaff. Prefer the orientation that retains the unit numerator
        # parameter for Gauss's fraction. Otherwise retain the smaller exponent.
        swap = b == one or (a != one and wp.abs(b) < wp.abs(a))
        retained = wp.where(swap, b, a)
        difference = c-wp.where(swap, a, b)
        pfaff_degree = wp.min(_terminating_degree(retained), _terminating_degree(difference))
        argument = z/(z-one)
        value = _transform_value(_chart(retained, difference, c, argument, pfaff_degree), -retained, z)
        if not wp.isnan(value):
            return value
        if z < -one:
            # Pfaff to z/(z-1), then continue near one in 1/(1-z).
            complement = one/(one-z)
            value = _transform_value(_near_one(a, c-b, _addition_error(c, -b, c-b), c, complement), -a, z)
            if not wp.isnan(value):
                return value
            value = _transform_value(_near_one(b, c-a, _addition_error(c, -a, c-a), c, complement), -b, z)
            if not wp.isnan(value):
                return value
        if not swap and a < zero and zero < b and b < c:
            # The symmetric Pfaff orientation has nonnegative coefficients.
            value = _transform_value(_chart(b, c-a, c, argument, wp.static(_CAP+1)), -b, z)
            if not wp.isnan(value):
                return value
        if short or z < -one:
            return bad
        return _chart(a, b, c, z, degree)
    # Euler's form is useful when it reduces the numerator magnitudes.
    left, right = c-a, c-b
    euler_degree = wp.min(_terminating_degree(left), _terminating_degree(right))
    euler = euler_degree <= wp.static(_CAP) or wp.max(wp.abs(left), wp.abs(right)) < wp.max(wp.abs(a), wp.abs(b))
    positive_euler = a < zero and b < c and c > zero
    early_euler = euler_degree <= wp.static(_CAP) or ((euler and short) or
                  (positive_euler and z <= scalar_t(wp.static(_POSITIVE_SERIES_RADIUS))))
    if early_euler:
        value = _euler(a, b, c, z, euler_degree)
        if not wp.isnan(value):
            return value
    value = _near_one(wp.min(a, b), wp.max(a, b), zero, c, one-z)
    if not wp.isnan(value) or short:
        return value
    if not local_first:
        value = _chart(a, b, c, z, degree)
        if not wp.isnan(value):
            return value
    if early_euler or not (euler or positive_euler):
        return bad
    return _euler(a, b, c, z, euler_degree)
