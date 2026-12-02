"""Bounded real Gauss hypergeometric evaluation at Core precision."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .elementary import log1p
from .elliptic import legendre_fe


_DEGREE = 9 if scalar_t == wp.float32 else 13
_FRACTION_PAIRS = 8 if scalar_t == wp.float32 else 12
_RATIONAL_ORDER = 13 if scalar_t == wp.float32 else 26
_RATIONAL_FIRST_CHECK = 8 if scalar_t == wp.float32 else 12
_UNIT_ROUNDOFF = 2.0**(-24 if scalar_t == wp.float32 else -53)
_MIN_NORMAL = 2.0**(-126 if scalar_t == wp.float32 else -1022)
_TWO_OVER_PI = 0.63661977236758134308
_GAMMA_LIMIT = 16
_PI = 3.14159265358979323846
# Chebyshev fits to (1/Gamma(1+t)-1)/t for |t| <= 9/16, in Horner order.
_RECIPROCAL_GAMMA = (
    0.00012697836278256091, -0.00023070686574017422, -0.0011648635598738925,
    0.0072231840870564215, -0.0096220062512160548, -0.042198211713074389,
    0.16653861276218456, -0.042002616199125609, -0.65587807152899392, 0.57721566478238740,
) if scalar_t == wp.float32 else (
    -1.1702705323792286e-9, 5.1383747927111553e-9, 6.1099042969794832e-9,
    -2.0570863078050259e-7, 1.1330290648263272e-6, -1.2504716115516631e-6,
    -0.000020134855088813284, 0.00012805027873836605,
    -0.00021524167408563471, -0.0011651675915132005, 0.0072189432466616214,
    -0.0096219715278943654, -0.042197734555544303, 0.16653861138229188,
    -0.042002635034095236, -0.65587807152025388, 0.57721566490153286,
)


@wp.func
def _terminating_degree(parameter: scalar_t) -> int:
    if scalar_t(-wp.static(_DEGREE)) <= parameter and parameter <= scalar_t(0) and wp.floor(parameter) == parameter:
        return int(-parameter)
    return wp.static(_DEGREE+1)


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
def _local_polynomial(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t, degree: int) -> scalar_t:
    one = scalar_t(1)
    bad = scalar_t(wp.nan)
    terminates = degree <= wp.static(_DEGREE)
    if not terminates and (wp.abs(z) >= one or c <= scalar_t(-wp.static(_DEGREE))):
        return bad
    term, total, mass = scalar_t(1), scalar_t(1), scalar_t(1)
    compensation = scalar_t(0)
    for i in range(wp.static(_DEGREE)):
        if terminates and i >= degree:
            break
        n = scalar_t(i)
        term *= ((a+n)/(c+n))*((z*(b+n))/(n+one))
        mass += wp.abs(term)
        corrected = term-compensation
        following = total+corrected
        compensation = (following-total)-corrected
        total = following
    if not wp.isfinite(mass) or mass > scalar_t(2)*wp.abs(total):
        return bad
    if terminates:
        return total
    # Each affine ratio is monotone before taking its absolute value.
    # Its supremum beyond n is therefore at n or at infinity.
    n = scalar_t(wp.static(_DEGREE))
    first = wp.max(one, wp.abs(a+n)/(c+n))*wp.max(one, wp.abs(b+n)/(n+one))
    second = wp.max(one, wp.abs(b+n)/(c+n))*wp.max(one, wp.abs(a+n)/(n+one))
    ratio = wp.abs(z)*wp.min(first, second)
    return wp.where(ratio < one and wp.abs(term)*ratio <= (one-ratio)*scalar_t(wp.static(_UNIT_ROUNDOFF))*wp.abs(total),
                    total, bad)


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
def _reciprocal_gamma_ratio_increment(x: scalar_t, error: scalar_t, e: scalar_t) -> scalar_t:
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
def _integer_gap(a: scalar_t, a_error: scalar_t, b: scalar_t, b_error: scalar_t,
                 c: scalar_t, w: scalar_t, order: int, e: scalar_t) -> scalar_t:
    """Pair the two Frobenius series for c-a-b near a nonnegative integer."""
    zero, one = scalar_t(0), scalar_t(1)
    bad = scalar_t(wp.nan)
    m = scalar_t(order)
    x, y = a+m, b+m
    x_error = a_error+_addition_error(a, m, x)
    y_error = b_error+_addition_error(b, m, y)
    if wp.min(x, x+e) < scalar_t(0.125) or wp.min(y, y+e) < scalar_t(0.125):
        return bad

    # First m terms of the regular branch, before pairing begins.
    prefix = scalar_t(0)
    weight = scalar_t(1)
    g = _reciprocal_gamma(c, zero)
    prefix_mass = scalar_t(0)
    if order > 0:
        xe, ye, me = x+(x_error+e), y+(y_error+e), m+e
        coefficient = _reciprocal_gamma(xe, _addition_error(x, x_error+e, xe))
        coefficient *= _reciprocal_gamma(ye, _addition_error(y, y_error+e, ye))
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

    # A and B both start at one when e=0. Compose their increments
    # before subtraction, keeping the removable singularity analytic.
    qa = _reciprocal_gamma_ratio_increment(x, x_error, e)
    qb = _reciprocal_gamma_ratio_increment(y, y_error, e)
    qa += (one+e*qa)*qb
    qa -= (one+e*qa)*_reciprocal_gamma_polynomial(-e)
    qm = _reciprocal_gamma_ratio_increment(m+one, zero, e)
    log_w = wp.log(w)
    power = wp.exp(e*log_w)
    qw = log_w
    if power != one:
        qw *= (power-one)/wp.log(power)
    qb = qw+power*qm
    ordinary = power*(one+e*qm)
    difference = qa-qb
    scale = weight*(_reciprocal_gamma(a, a_error)*_reciprocal_gamma(b, b_error)/g)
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

    # Include cancellation in the seed when screening the combined sum.
    mass = wp.abs(qa)+wp.abs(qw)+wp.abs(power*qm)
    total = difference
    compensation = scalar_t(0)
    for i in range(wp.static(_DEGREE)):
        n = scalar_t(i)
        lower, upper = n+one, n+one+m
        ax = ((x+n)+x_error)/upper
        ay = ((y+n)+y_error)/(lower-e)
        bx = ((x+n)+(x_error+e))/(upper+e)
        by = ((y+n)+(y_error+e))/lower
        dx = ((a-one)+a_error)/(upper*(upper+e))
        dy = ((y-one)+(y_error+e))/((lower-e)*lower)
        difference = (w*(ax*ay))*difference+(w*(dx*ay+bx*dy))*ordinary
        ordinary *= w*(bx*by)
        mass += wp.abs(difference)
        corrected = difference-compensation
        following = total+corrected
        compensation = (following-total)-corrected
        total = following

    n = scalar_t(wp.static(_DEGREE))
    lower, upper = n+one, n+one+m
    ax = wp.max(one, ((x+n)+x_error)/upper)
    ay = wp.max(one, ((y+n)+y_error)/(lower-e))
    bx = wp.max(one, ((x+n)+(x_error+e))/(upper+e))
    by = wp.max(one, ((y+n)+(y_error+e))/lower)
    q = w*wp.max(ax*ay, bx*by)
    if q >= one:
        return bad
    r = w*(wp.abs((a-one)+a_error)*ay/(upper*(upper+e))
           +bx*wp.abs((y-one)+(y_error+e))/((lower-e)*lower))
    tail = (wp.abs(difference)*q+r*wp.abs(ordinary)/(one-q))/(one-q)
    value = prefix+scale*total
    if (not wp.isfinite(value) or prefix_mass+wp.abs(scale)*mass > scalar_t(2)*wp.abs(value)
            or wp.abs(scale)*tail > scalar_t(wp.static(_UNIT_ROUNDOFF))*wp.abs(value)):
        return bad
    return value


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
def _near_one(a: scalar_t, b: scalar_t, c: scalar_t, w: scalar_t) -> scalar_t:
    zero, one = scalar_t(0), scalar_t(1)
    bad = scalar_t(wp.nan)
    limit = scalar_t(wp.static(_GAMMA_LIMIT))
    if c <= zero or c > limit or wp.max(wp.abs(a), wp.abs(b)) > limit or w > scalar_t(0.125):
        return bad
    left, right = c-a, c-b
    right_error = _addition_error(c, -b, right)
    d = right-a
    error = right_error+_addition_error(right, -a, d)
    gap = d+error
    if w == zero and gap <= zero:
        if a > zero and b > zero:
            return scalar_t(wp.inf)
        return bad
    if wp.max(wp.abs(gap), wp.max(wp.abs(left), wp.abs(right))) > limit:
        return bad
    shift = (d-gap)+error
    left_error = _addition_error(c, -a, left)
    if w == zero:
        numerator = _reciprocal_gamma(left, left_error)*_reciprocal_gamma(right, right_error)
        value = numerator/(_reciprocal_gamma(c, zero)*_reciprocal_gamma(gap, shift))
        return wp.where(wp.isfinite(value), value, bad)
    nearest = wp.round(gap)
    e = (d-nearest)+error
    distance = wp.abs(e)
    overlap = scalar_t(0.125)
    if distance <= overlap:
        flip = nearest < zero
        value = _integer_gap(wp.where(flip, right, a), wp.where(flip, right_error, zero),
                             wp.where(flip, left, b), wp.where(flip, left_error, zero),
                             c, w, int(wp.abs(nearest)), wp.where(flip, -e, e))
        if flip:
            value = _scale_gap_power(value, w, gap, shift)
        if wp.isfinite(value):
            return value
        if distance < overlap:
            return bad
    first = _local_polynomial(a, b, one-gap, w, wp.min(_terminating_degree(a), _terminating_degree(b)))
    second = _local_polynomial(left, right, one+gap, w, wp.min(_terminating_degree(left), _terminating_degree(right)))
    if wp.isnan(first) or wp.isnan(second):
        return bad
    g = _reciprocal_gamma(c, zero)
    regular = first*((_reciprocal_gamma(left, left_error)*_reciprocal_gamma(right, right_error))
                     /(g*_reciprocal_gamma(gap, shift)))
    singular = second*((_reciprocal_gamma(a, zero)*_reciprocal_gamma(b, zero))
                       /(g*_reciprocal_gamma(-gap, -shift)))
    singular = _scale_gap_power(singular, w, gap, shift)
    value = regular+singular
    if not wp.isfinite(value) or wp.abs(regular)+wp.abs(singular) > scalar_t(2)*wp.abs(value):
        return bad
    return value


@wp.func
def _negative_rational(a: scalar_t, b: scalar_t, c: scalar_t, u: scalar_t, v: scalar_t) -> scalar_t:
    # Luke's four-term recurrence for the rational approximants at -u/v.
    # Both polynomials at order n carry the common scale v**n.
    zero, one, two = scalar_t(0), scalar_t(1), scalar_t(2)
    bad = scalar_t(wp.nan)
    if a >= c or b >= c or wp.max(a, b) <= zero:
        return bad
    product = a*b
    numerator_sum = a+b
    linear = u*(product/c)
    first = u*((a+one)*(b+one)/(two*c))
    second = u*((a+two)*(b+two)/(two*(c+one)))
    oldest_denominator = scalar_t(1)
    previous_denominator = v+first
    denominator = v*v+second*(v+first/scalar_t(3))
    oldest_ratio = scalar_t(1)
    first_change = linear/previous_denominator
    second_change = linear*(first*(c/(c+one))-v-second)/denominator
    previous_ratio = one-first_change
    value = one+second_change
    if (one+wp.abs(first_change) > scalar_t(6)*wp.abs(previous_ratio)
            or one+wp.abs(second_change) > scalar_t(6)*wp.abs(value)):
        return bad
    root = wp.sqrt(v)
    tolerance = scalar_t(wp.static(6*_UNIT_ROUNDOFF))*((two*root)/(one+root))
    for order in range(3, wp.static(_RATIONAL_ORDER+1)):
        n = scalar_t(order)
        k = n-one
        p = (a+k)*(b+k)
        d = c+k
        m = two*k-one
        leading = n*(scalar_t(3)*n-scalar_t(6))+two-product
        scale = (scalar_t(0.5)*u)/(m*d)
        shifted = scale*p/(d-one)
        f1 = v+scale*(leading+numerator_sum*(n-two))
        f2 = -shifted*((k-c)*v+scalar_t(0.5)*u*(leading-n*numerator_sum)/(m+two))
        f3 = (scalar_t(0.25)*u*u)*shifted*((a+k-one)*(b+k-one))*((k-one-a)*(k-one-b))/(m*(m-two)*(d-two))
        left, middle, right = f1*denominator, f2*previous_denominator, f3*oldest_denominator
        next_denominator = left+middle+right
        if (not wp.isfinite(next_denominator) or next_denominator == zero
                or wp.abs(left)+wp.abs(middle)+wp.abs(right) > scalar_t(3)*wp.abs(next_denominator)):
            return bad
        # Subtract the current ratio before forming the correction. This
        # avoids rounding both polynomial sequences independently after
        # their ratio has converged.
        middle *= previous_ratio-value
        right *= oldest_ratio-value
        inverse = one/next_denominator
        next_value = value+(middle+right)*inverse
        mass = wp.abs(value)+(wp.abs(middle)+wp.abs(right))*wp.abs(inverse)
        if not wp.isfinite(next_value) or mass > scalar_t(3)*wp.abs(next_value):
            return bad
        if order >= wp.static(_RATIONAL_FIRST_CHECK):
            low = wp.min(wp.min(oldest_ratio, previous_ratio), wp.min(value, next_value))
            high = wp.max(wp.max(oldest_ratio, previous_ratio), wp.max(value, next_value))
            if low > zero and high-low <= tolerance*next_value:
                return next_value
        oldest_denominator, previous_denominator, denominator = previous_denominator, denominator, next_denominator
        oldest_ratio, previous_ratio, value = previous_ratio, value, next_value
    return bad


@wp.func
def hyp2f1(a: scalar_t, b: scalar_t, c: scalar_t, z: scalar_t) -> scalar_t:
    """Return principal real 2F1 at Core precision.

    NaN means the input has no resolved value in the implemented charts.
    Terminating polynomials are real across the usual branch cut.
    """
    zero, half, one = scalar_t(0), scalar_t(0.5), scalar_t(1)
    bad = scalar_t(wp.nan)
    if not (wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c) and wp.isfinite(z)):
        return bad
    a, b = wp.min(a, b), wp.max(a, b)
    degree = wp.min(_terminating_degree(a), _terminating_degree(b))
    if c <= zero and wp.floor(c) == c:
        if degree > wp.static(_DEGREE) or scalar_t(degree) > -c:
            return bad
        return _local_polynomial(a, b, c, z, degree)
    if z == zero or degree == 0:
        return one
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

    value = _chart(a, b, c, z, degree)
    if not wp.isnan(value) or z > one:
        return value
    if z == one:
        return _near_one(a, b, c, zero)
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
        degree = wp.min(_terminating_degree(retained), _terminating_degree(difference))
        value = _transform_value(_chart(retained, difference, c, z/(z-one), degree), -retained, z)
        if not wp.isnan(value):
            return value
        complement = one/(one-z)
        return _negative_rational(a, b, c, (-z)*complement, complement)
    # Euler's form is useful when it reduces the numerator magnitudes.
    left, right = c-a, c-b
    new_degree = wp.min(_terminating_degree(left), _terminating_degree(right))
    if new_degree <= wp.static(_DEGREE) or wp.max(wp.abs(left), wp.abs(right)) < wp.max(wp.abs(a), wp.abs(b)):
        value = _chart(left, right, c, z, new_degree)
        if not wp.isnan(value):
            exponent = left-b
            error = _addition_error(c, -a, left)+_addition_error(left, -b, exponent)
            rounded = exponent+error
            value = _transform_value(value, rounded, z)
            shift = (exponent-rounded)+error
            if shift != zero:
                value += value*(shift*log1p(-z))
            return value
    if wp.abs(b) < wp.abs(a):
        a, b = b, a
    value = _negative_rational(a, c-b, c, z, one-z)
    value = _transform_value(value, -a, z)
    if not wp.isnan(value):
        return value
    return _near_one(wp.min(a, b), wp.max(a, b), c, one-z)
