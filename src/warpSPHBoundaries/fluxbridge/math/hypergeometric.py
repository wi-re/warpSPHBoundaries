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
    if not wp.isnan(value) or z >= one:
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
            return _transform_value(value, (c-a)-b, z)
    if wp.abs(b) < wp.abs(a):
        a, b = b, a
    value = _negative_rational(a, c-b, c, z, one-z)
    return _transform_value(value, -a, z)
