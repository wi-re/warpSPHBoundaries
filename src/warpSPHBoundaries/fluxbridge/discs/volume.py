"""Exact disc volume moments at unit support, in the outward radial frame."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from .factored import integrate, poly, radial_measure, times_linear, trace_layer
from ..math.kernel_layers import KernelLayers, kernel_layers

# Indices follow the mathematical columns in the independent Maple reference.
OCCUPANCY = wp.constant(0)
FIRST_MASS = wp.constant(1)
MORRIS = wp.constant(2)
GRADIENT_XX = wp.constant(3)
GRADIENT_YY = wp.constant(4)
RADIAL_SECOND = wp.constant(5)
FIRST_LAPLACIAN = wp.constant(6)
LAPLACIAN_XX = wp.constant(7)
LAPLACIAN_YY = wp.constant(8)
LAPLACIAN_TRACE = wp.constant(9)
_WEIGHTED_QUADRATIC_LAPLACIAN = wp.constant(10)


@wp.func
def integer_power(x: scalar_t, degree: int):
    result = scalar_t(1)
    for _ in range(degree):
        result *= x
    return result


@wp.func
def radial_integral(rim: scalar_t, knot: scalar_t, radial_power: int, deficit_power: int):
    """Integral of r**radial_power * (knot-r)**deficit_power from 0 to rim."""
    # Expand the deficit as (knot-rim) + (rim-r). Its binomial terms times
    # the corresponding beta integral give the following positive sum.
    weight = scalar_t(1) / scalar_t(radial_power + 1)
    if rim == knot:
        for j in range(1, deficit_power + 1):
            weight *= scalar_t(j) / scalar_t(radial_power + j + 1)
        return weight * integer_power(rim, radial_power + deficit_power + 1)
    excess = knot - rim
    total = weight * integer_power(excess, deficit_power)
    rim_power = scalar_t(1)
    for j in range(1, deficit_power + 1):
        weight *= scalar_t(deficit_power - j + 1) / scalar_t(radial_power + j + 1)
        rim_power *= rim
        total += weight * rim_power * integer_power(excess, deficit_power - j)
    return total * integer_power(rim, radial_power + 1)


@wp.func
def laplacian_coefficient(layers: KernelLayers, layer: int, degree: int):
    """Coefficient of (knot-r)**degree in r*W_rr + W_r."""
    n = degree + 1
    coefficient = -scalar_t(n*n)*layers.coefficients[layer,n]
    if n < layers.degree:
        coefficient += layers.radii[layer]*scalar_t(n*(n+1))*layers.coefficients[layer,n+1]
    return coefficient


@wp.func
def rim_contribution(layers: KernelLayers, layer: int, rim: scalar_t,
                     theta: scalar_t, cone_product: scalar_t, term: int,
                     radial_weight: scalar_t, tangent_weight: scalar_t):
    total = scalar_t(0)
    if term == FIRST_MASS or term == FIRST_LAPLACIAN:
        return total
    knot = layers.radii[layer]
    if term == _WEIGHTED_QUADRATIC_LAPLACIAN:
        angular = (radial_weight+tangent_weight)*theta+(radial_weight-tangent_weight)*cone_product
        for n in range(layers.degree):
            total += laplacian_coefficient(layers,layer,n)*radial_integral(rim,knot,2,n)
        return angular*total
    for n in range(layers.degree + 1):
        c = layers.coefficients[layer, n]
        if c != scalar_t(0):
            if term == OCCUPANCY:
                total += c * radial_integral(rim, knot, 1, n)
            elif term == RADIAL_SECOND:
                if n > 1:
                    total += scalar_t(n - 1) * (scalar_t(n)*c) * radial_integral(rim,knot,1,n-2)
            elif n > 0:
                power = 0 if term == MORRIS else 2
                total += scalar_t(n)*c * radial_integral(rim,knot,power,n-1)
    if term == GRADIENT_XX:
        return (theta+cone_product)*total
    if term == GRADIENT_YY:
        return (theta-cone_product)*total
    return scalar_t(2)*theta*total


@wp.func
def layer_polynomial(layers: KernelLayers, layer: int, derivative: int,
                     remainder: scalar_t, half_width: scalar_t, profile: poly):
    """Finite centred coefficients of W, -W_r or W_rr for one power layer."""
    for j in range(derivative, layers.degree + 1):
        n = layers.degree - j + derivative
        if j > derivative:
            profile = times_linear(profile, j - derivative - 1, remainder, -half_width)
        coefficient = layers.coefficients[layer, n]
        if derivative >= 1:
            coefficient *= scalar_t(n)
        if derivative == 2:
            coefficient *= scalar_t(n - 1)
        profile[0] += coefficient
    return profile


@wp.func
def euler_polynomial(layers: KernelLayers, layer: int, derivative: int, radial_power: int,
                     near: scalar_t, remainder: scalar_t, half_width: scalar_t, profile: poly,
                     laplacian: bool):
    """Collect the regular Euler primitive by Horner in the original deficit."""
    # knot-t*r = knot*(1-t)+(knot-r)*t. Each contribution to the
    # coefficient of (knot-r)^j has the same ratio to its (j+1)
    # coefficient. Sum first: B_j=(knot*(j+1) B_(j+1)+c_j)/(p+j+1).
    knot = layers.radii[layer]
    endpoint = scalar_t(0)
    weight = scalar_t(0)
    tail = knot-near
    degree = layers.degree-derivative
    for j in range(degree, -1, -1):
        n = j+derivative
        c = layers.coefficients[layer, n]
        if derivative >= 1:
            c *= scalar_t(n)
        if derivative == 2:
            c *= scalar_t(n-1)
        if laplacian:
            c = laplacian_coefficient(layers,layer,j)
        weight = (knot*scalar_t(j+1)*weight+c)/scalar_t(radial_power+j+1)
        if j < degree:
            profile = times_linear(profile, degree-j-1, remainder, -half_width)
        profile[0] += weight
        endpoint = tail*endpoint + weight
    return profile, endpoint


@wp.func
def normal_polynomial(profile: poly, degree: int, near: scalar_t,
                      mid: scalar_t, half_width: scalar_t, normal: scalar_t):
    shifted = times_linear(profile,degree,half_width,half_width)
    return normal*profile + times_linear(shifted,degree+1,mid+near,half_width)


@wp.func
def angular_quotient(profile: poly, degree: int, near: scalar_t, far: scalar_t,
                       mid: scalar_t, half_width: scalar_t, diameter: scalar_t, lower: scalar_t):
    """Angular polynomial after removing the factor v carried by the measure."""
    profile = times_linear(profile,degree,mid+near,half_width)
    profile = times_linear(profile,degree+1,scalar_t(.5)*(scalar_t(1)+lower),-half_width/diameter)
    return times_linear(profile,degree+2,scalar_t(1)+half_width/(far+near),half_width/(far+near))


@wp.func
def _arc_cover(rho: scalar_t, near: scalar_t, far: scalar_t, width: scalar_t,
               diameter: scalar_t, lower: scalar_t, measure: scalar_t, moments: poly):
    """Axial unit-vector integral from the sin²-weighted physical arc."""
    profile = type(moments)()
    profile[0] = scalar_t(1)
    half = width / scalar_t(2)
    axial = angular_quotient(profile,0,near,far,near+half,half,diameter,lower)
    return scalar_t(4)*rho*width*measure*wp.dot(axial,moments)


_cover_moments = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def disc_cover(rho: scalar_t, d: scalar_t) -> scalar_t:
    """Only the four angular moments needed for a standalone cover request."""
    zero = scalar_t(0)
    one = scalar_t(1)
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = centre-half_span
    diameter = scalar_t(2)*half_span
    width = wp.min(diameter,(wp.max(one,half_span)-centre)+wp.min(one,half_span))
    if diameter <= zero or width <= zero:
        return zero
    lower = wp.max(zero,(centre-one)+half_span)/diameter
    far = rho+d
    total = scalar_t(2)*near+width
    sine = wp.sqrt((width/diameter)*(total/(far+near)))
    _, moments = radial_measure(scalar_t(2)*near/total,lower,one+width/(far+near),_cover_moments())
    return _arc_cover(rho,near,far,width,diameter,lower,scalar_t(2)*sine/total,moments)


@wp.func
def _disc_volume_moment(signed_rho: scalar_t, d: scalar_t, kernel: int, term: int, moments: poly,
                        radial_weight: scalar_t, tangent_weight: scalar_t, with_support: bool):
    """Evaluate the unit-support disc moment in the outward radial frame."""
    result = scalar_t(0)
    cover = scalar_t(0)
    along = scalar_t(0)
    across = scalar_t(0)
    zero = scalar_t(0)
    one = scalar_t(1)
    exterior = signed_rho < zero
    rho = wp.abs(signed_rho)
    gap = rho - d
    if exterior:
        if gap >= one:
            return zero, cover, along, across
        if gap <= -one:
            if term == OCCUPANCY:
                return one, cover, along, across
            return scalar_t(2)*scalar_t(wp.pi)*eval_C_d(2,kernel)*eval_k(zero,2,kernel), cover, along, across
    if rho <= zero or gap <= -one:
        return result, cover, along, across
    norm = eval_C_d(2, kernel)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan), cover, along, across
    half_circle = wp.atan2(zero, -one)
    if d == zero or gap >= one:
        if exterior:
            for layer in range(layers.count):
                knot = layers.radii[layer]
                tail = knot - rho
                if tail > zero:
                    for n in range(layers.degree + 1):
                        c = layers.coefficients[layer,n]
                        if term == OCCUPANCY:
                            result += c * integer_power(tail,n+1) * (rho/scalar_t(n+1)
                                      + tail/scalar_t((n+1)*(n+2)))
                        elif n > 0:
                            result += c * integer_power(tail,n)
            return norm*scalar_t(2)*half_circle*result, cover, along, across
        if term == FIRST_MASS or term == FIRST_LAPLACIAN:
            return zero, cover, along, across
        rim_term = term
        if rho >= one:
            if term == OCCUPANCY or term == GRADIENT_XX or term == GRADIENT_YY:
                return one, cover, along, across
            if term == _WEIGHTED_QUADRATIC_LAPLACIAN:
                # Integration by parts on the whole support gives 2∫W per axis.
                return scalar_t(2)*(radial_weight+tangent_weight), cover, along, across
            # Integral of W_rr equals the Morris scalar on the full support.
            rim_term = MORRIS
        for layer in range(layers.count):
            rim = wp.min(rho, layers.radii[layer])
            result += rim_contribution(layers,layer,rim,half_circle,zero,rim_term,
                                       radial_weight,tangent_weight)
        return norm*result, cover, along, across

    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = wp.abs(gap)
    far = d+rho
    diameter = scalar_t(2)*half_span
    normal = scalar_t(2)*rho*gap
    rf = zero
    have_whole_arc = bool(False)
    for layer in range(layers.count):
        knot = layers.radii[layer]
        if gap >= knot:
            if not exterior:
                result += rim_contribution(layers,layer,knot,half_circle,zero,term,
                                           radial_weight,tangent_weight)
            continue
        margin = (wp.max(knot,half_span)-centre)+wp.min(knot,half_span)
        if margin <= zero:
            if exterior:
                result += rim_contribution(layers,layer,knot,half_circle,zero,term,
                                          radial_weight,tangent_weight)
            continue
        excess = (centre-knot)+half_span
        if exterior:
            # Use the exterior rim angle directly, including at internal
            # tangency. Reverse the physical circle flux below.
            theta = half_circle
            if excess > zero:
                opposite = wp.sqrt(margin*(knot+near))*wp.sqrt(excess*(far+knot))
                theta = wp.atan2(opposite,gap*far-knot*knot)
            result += rim_contribution(layers,layer,knot,theta,zero,term,
                                      radial_weight,tangent_weight)
        elif excess > zero and term != FIRST_MASS and term != FIRST_LAPLACIAN:
            opposite = wp.sqrt(margin*(knot+near))*wp.sqrt(excess*(far+knot))
            adjacent = knot*knot-gap*far
            theta = wp.atan2(opposite,adjacent)
            sine = opposite/(scalar_t(2)*d*knot)
            cosine = adjacent/(scalar_t(2)*d*knot)
            result += rim_contribution(layers,layer,knot,theta,sine*cosine,term,
                                       radial_weight,tangent_weight)

        q = wp.min(far,knot)
        width = wp.min(diameter,margin)
        half_width = scalar_t(.5)*width
        mid = near+half_width
        sine = one
        lower = zero
        if excess > zero:
            sine = wp.sqrt((width/diameter)*((q+near)/(far+near)))
            lower = excess/diameter
        if excess > zero or not have_whole_arc:
            rf,moments = radial_measure(scalar_t(2)*near/(near+q),lower,one+width/(far+near),moments)
            have_whole_arc = excess <= zero
        measure = scalar_t(2)*sine/(q+near)
        if with_support:
            # Wendland C2 and C4 each have one layer, at unit radius.
            cover = _arc_cover(rho,near,far,width,diameter,lower,measure,moments)
            along, across = trace_layer(layers,layer,rho,d,near,far,margin,excess,
                                        width,measure,rf,moments)
        remainder = wp.max(zero,-excess)+half_width
        degree = layers.degree

        if term == OCCUPANCY or term == MORRIS or term == RADIAL_SECOND:
            derivative = 0
            if term == MORRIS:
                derivative = 1
            elif term == RADIAL_SECOND:
                derivative = 2
            radial_power = 0 if term == MORRIS else 1
            profile, endpoint = euler_polynomial(layers,layer,derivative,radial_power,near,
                                                 remainder,half_width,type(moments)(),False)
            flux = normal_polynomial(profile,degree-derivative,near,mid,half_width,normal)
            arc = scalar_t(2)*measure*integrate(flux,normal*endpoint,near,width,rf,moments,term==MORRIS)
            result += -arc if exterior else arc
        elif term == GRADIENT_XX or term == GRADIENT_YY or term == _WEIGHTED_QUADRATIC_LAPLACIAN:
            if term != _WEIGHTED_QUADRATIC_LAPLACIAN:
                radial_weight = one if term == GRADIENT_XX else zero
                tangent_weight = one-radial_weight
            quadratic, endpoint = euler_polynomial(layers,layer,1,2,near,remainder,half_width,
                                                   type(moments)(),term == _WEIGHTED_QUADRATIC_LAPLACIAN)
            quadratic = normal_polynomial(quadratic,degree-1,near,mid,half_width,normal)
            arc_total = zero
            if radial_weight != tangent_weight:
                angular = angular_quotient(quadratic,degree+1,near,far,mid,half_width,diameter,lower)
                transverse = scalar_t(8)*rho*rho*sine*sine/(q+near)*measure*wp.dot(angular,moments)
                arc_total = (tangent_weight-radial_weight)*transverse
            if radial_weight != zero:
                trace = times_linear(times_linear(quadratic,degree+1,mid,half_width),degree+2,mid,half_width)
                trace_value = scalar_t(2)*measure*integrate(trace,normal*endpoint*near*near,
                                                           near,width,rf,moments,True)
                arc_total += radial_weight*trace_value
            result += arc_total
        else:
            # Integration by parts gives a sin²-weighted trace for a first moment.
            first_factor = scalar_t(4)*rho*width*measure
            if term == FIRST_MASS:
                value = layer_polynomial(layers,layer,0,remainder,half_width,type(moments)())
                axial = angular_quotient(value,degree,near,far,mid,half_width,diameter,lower)
                # This integral uses du. Restore r=mid+half_width*z in the du/r measure.
                axial = times_linear(axial,degree+3,mid,half_width)
                result -= first_factor*wp.dot(axial,moments)
            else:
                value = layer_polynomial(layers,layer,2,remainder,half_width,type(moments)())
                laplacian = times_linear(value,degree-2,mid,half_width)-layer_polynomial(
                    layers,layer,1,remainder,half_width,type(moments)())
                axial = angular_quotient(laplacian,degree-1,near,far,mid,half_width,diameter,lower)
                result -= first_factor*wp.dot(axial,moments)
    if exterior:
        # Both exposed scalar weights are nonnegative. At grazing contact
        # the rim and arc can coincide to working precision.
        result = wp.max(zero,result)
    return norm*result, cover, along, across


@wp.func
def disc_support_moments(rho: scalar_t, d: scalar_t, kernel: int, moments: poly):
    """Joint Wendland request sharing the Carlson endpoint of the unit layer."""
    return _disc_volume_moment(rho,d,kernel,OCCUPANCY,moments,scalar_t(0),scalar_t(0),True)


@wp.func
def disc_weighted_quadratic_laplacian(rho: scalar_t, d: scalar_t, kernel: int, moments: poly,
                                      radial_weight: scalar_t, tangent_weight: scalar_t):
    """Contract the two diagonal disc-frame moments with the supplied weights."""
    result, _, _, _ = _disc_volume_moment(rho,d,kernel,_WEIGHTED_QUADRATIC_LAPLACIAN,moments,
                                radial_weight,tangent_weight,False)
    return result


@wp.func
def disc_volume_moment(rho: scalar_t, d: scalar_t, kernel: int, term: int, moments: poly):
    """Evaluate one named scalar request in the outward radial frame."""
    if term < OCCUPANCY or term > LAPLACIAN_TRACE:
        return scalar_t(wp.nan)
    if rho < scalar_t(0) and term != OCCUPANCY and term != MORRIS:
        return scalar_t(wp.nan)
    if term >= LAPLACIAN_XX:
        one = scalar_t(1)
        zero = scalar_t(0)
        radial_weight = one if term != LAPLACIAN_YY else zero
        tangent_weight = one if term != LAPLACIAN_XX else zero
        return disc_weighted_quadratic_laplacian(rho,d,kernel,moments,radial_weight,tangent_weight)
    result, _, _, _ = _disc_volume_moment(rho,d,kernel,term,moments,scalar_t(0),scalar_t(0),False)
    return result
