"""Exact unit-support disc volume moment probe, with the disc centred at (-d,0)."""
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.factored import WIDTH, integrate, poly, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers

# Indices follow the mathematical columns in the independent Maple reference.
OCCUPANCY = wp.constant(0)
FIRST_MASS = wp.constant(1)
MORRIS = wp.constant(2)
GRADIENT_XX = wp.constant(3)
GRADIENT_YY = wp.constant(4)
RADIAL_SECOND = wp.constant(5)
FIRST_LAPLACIAN = wp.constant(6)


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
def rim_contribution(layers: KernelLayers, layer: int, rim: scalar_t,
                     theta: scalar_t, cone_product: scalar_t, term: int):
    total = scalar_t(0)
    if term == FIRST_MASS or term == FIRST_LAPLACIAN:
        return total
    knot = layers.radii[layer]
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
                     remainder: scalar_t, half_width: scalar_t, coefficients: poly):
    """Finite centred coefficients of W, -W_r or W_rr for one power layer."""
    profile = type(coefficients)()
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
                     near: scalar_t, remainder: scalar_t, half_width: scalar_t,
                     coefficients: poly):
    """Collect the regular Euler primitive by Horner in the original deficit."""
    # knot-t*r = knot*(1-t)+(knot-r)*t. Each contribution to the
    # coefficient of (knot-r)^j has the same ratio to its (j+1)
    # coefficient. Sum first: B_j=(knot*(j+1) B_(j+1)+c_j)/(p+j+1).
    profile = type(coefficients)()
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
def angular_polynomial(profile: poly, degree: int, near: scalar_t, far: scalar_t,
                       mid: scalar_t, half_width: scalar_t, diameter: scalar_t, lower: scalar_t):
    profile = times_linear(profile,degree,scalar_t(.5),scalar_t(.5))
    profile = times_linear(profile,degree+1,mid+near,half_width)
    profile = times_linear(profile,degree+2,scalar_t(.5)*(scalar_t(1)+lower),-half_width/diameter)
    return times_linear(profile,degree+3,scalar_t(1)+half_width/(far+near),half_width/(far+near))


@wp.func
def disc_volume_moment(rho: scalar_t, d: scalar_t, kernel: int, term: int, coefficients: poly):
    """Evaluate the requested scalar over the unit-support disc lens, +x outward."""
    result = scalar_t(0)
    zero = scalar_t(0)
    one = scalar_t(1)
    gap = rho - d
    if rho <= zero or gap <= -one:
        return result
    norm = eval_C_d(2, kernel)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    half_circle = wp.atan2(zero, -one)
    if d == zero or gap >= one:
        if term == FIRST_MASS or term == FIRST_LAPLACIAN:
            return zero
        rim_term = term
        if rho >= one:
            if term == OCCUPANCY or term == GRADIENT_XX or term == GRADIENT_YY:
                return one
            # Integral of W_rr equals the Morris scalar on the full support.
            rim_term = MORRIS
        for layer in range(layers.count):
            rim = wp.min(rho, layers.radii[layer])
            result += rim_contribution(layers, layer, rim, half_circle, zero, rim_term)
        return norm*result

    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = wp.abs(gap)
    far = d+rho
    diameter = scalar_t(2)*half_span
    normal = scalar_t(2)*rho*gap
    moments = type(coefficients)()
    rf = zero
    have_whole_arc = bool(False)
    for layer in range(layers.count):
        knot = layers.radii[layer]
        if gap >= knot:
            result += rim_contribution(layers, layer, knot, half_circle, zero, term)
            continue
        margin = (wp.max(knot,half_span)-centre)+wp.min(knot,half_span)
        if margin <= zero:
            continue
        excess = (centre-knot)+half_span
        if excess > zero and term != FIRST_MASS and term != FIRST_LAPLACIAN:
            opposite = wp.sqrt(margin*(knot+near))*wp.sqrt(excess*(far+knot))
            adjacent = knot*knot-gap*far
            theta = wp.atan2(opposite,adjacent)
            sine = opposite/(scalar_t(2)*d*knot)
            cosine = adjacent/(scalar_t(2)*d*knot)
            result += rim_contribution(layers, layer, knot, theta, sine*cosine, term)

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
                                                 remainder,half_width,coefficients)
            flux = normal_polynomial(profile,degree-derivative,near,mid,half_width,normal)
            result += scalar_t(2)*measure*integrate(flux,normal*endpoint,near,width,rf,moments,term==MORRIS)
        elif term == GRADIENT_XX or term == GRADIENT_YY:
            quadratic, endpoint = euler_polynomial(layers,layer,1,2,near,remainder,half_width,coefficients)
            quadratic = normal_polynomial(quadratic,degree-1,near,mid,half_width,normal)
            angular = angular_polynomial(quadratic,degree+1,near,far,mid,half_width,diameter,lower)
            transverse = scalar_t(8)*rho*rho*sine*sine/(q+near)*measure*integrate(
                angular,zero,near,width,rf,moments,True)
            if term == GRADIENT_YY:
                result += transverse
            else:
                trace = times_linear(times_linear(quadratic,degree+1,mid,half_width),degree+2,mid,half_width)
                trace_value = scalar_t(2)*measure*integrate(trace,normal*endpoint*near*near,
                                                           near,width,rf,moments,True)
                result += trace_value-transverse
        else:
            # Integration by parts gives a sin²-weighted trace for a first moment.
            first_factor = scalar_t(4)*rho*width*measure
            if term == FIRST_MASS:
                value = layer_polynomial(layers,layer,0,remainder,half_width,coefficients)
                axial = angular_polynomial(value,degree,near,far,mid,half_width,diameter,lower)
                result -= first_factor*integrate(axial,zero,near,width,rf,moments,False)
            else:
                value = layer_polynomial(layers,layer,2,remainder,half_width,coefficients)
                laplacian = times_linear(value,degree-2,mid,half_width)-layer_polynomial(
                    layers,layer,1,remainder,half_width,coefficients)
                axial = angular_polynomial(laplacian,degree-1,near,far,mid,half_width,diameter,lower)
                result -= first_factor*integrate(axial,zero,near,width,rf,moments,True)
    return norm*result


def measurement_kernel(name, term):
    """Compile a single scalar request and size the arc polynomial for its integrand."""
    kernel = KernelFunctions[name].value
    degree = WIDTH[name] - (3 if name.startswith("Wendland") else 4)
    # The normal flux raises the degree by two, the angular weight by four.
    widths = {OCCUPANCY: degree+3, FIRST_MASS: degree+5, MORRIS: degree+2,
              GRADIENT_XX: degree+6, GRADIENT_YY: degree+6, RADIAL_SECOND: degree+1,
              FIRST_LAPLACIAN: degree+4}
    coefficients = wp.types.vector(length=widths[term], dtype=scalar_t)

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), output: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        output[i,0] = disc_volume_moment(chart[i,0],chart[i,1],wp.static(kernel),wp.static(term),coefficients())

    return measure
