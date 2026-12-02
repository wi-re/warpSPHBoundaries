"""Exact unit-support disc volume moment probe, with the disc centred at (-d,0)."""
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.factored import WIDTH, integrate, poly, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers

# Occupancy, axial first mass, Morris K1, axial and transverse quadratic
# K1, scalar Wrr, axial first Laplacian. The off-diagonal vanishes by parity.
volume_moments = wp.types.vector(length=7, dtype=scalar_t)
# Degree 10 in the quadratic K1 primitive, two powers of r in its
# normal flux, and four powers in its transverse geometric factor.
arc_polynomial = wp.types.vector(length=max(WIDTH.values()) + 3, dtype=scalar_t)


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
                     theta: scalar_t, cone_product: scalar_t):
    result = volume_moments()
    knot = layers.radii[layer]
    for n in range(layers.degree + 1):
        c = layers.coefficients[layer, n]
        if c != scalar_t(0):
            result[0] += c * radial_integral(rim, knot, 1, n)
            if n > 0:
                first = scalar_t(n)*c
                result[2] += first * radial_integral(rim, knot, 0, n - 1)
                result[3] += first * radial_integral(rim, knot, 2, n - 1)
                if n > 1:
                    result[5] += scalar_t(n - 1) * first * radial_integral(rim, knot, 1, n - 2)
    result[4] = (theta-cone_product)*result[3]
    result[3] *= theta+cone_product
    result[0] *= scalar_t(2)*theta
    result[2] *= scalar_t(2)*theta
    result[5] *= scalar_t(2)*theta
    return result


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
def _evaluate_volume(rho: scalar_t, d: scalar_t, kernel: int, coefficients: poly):
    """Unit-support volume moments in the radial frame, +x outward."""
    result = volume_moments()
    zero = scalar_t(0)
    one = scalar_t(1)
    gap = rho - d
    if rho <= zero or gap <= -one:
        return result
    norm = eval_C_d(2, kernel)
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return volume_moments(scalar_t(wp.nan))
    half_circle = wp.atan2(zero, -one)
    if d == zero or gap >= one:
        for layer in range(layers.count):
            rim = wp.min(rho, layers.radii[layer])
            result += rim_contribution(layers, layer, rim, half_circle, zero)
        result *= norm
        if rho >= one:
            # Exact normalization and radial integration by parts on full support.
            result[0] = one
            result[3] = one
            result[4] = one
            result[5] = result[2]
        return result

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
            result += rim_contribution(layers, layer, knot, half_circle, zero)
            continue
        margin = (wp.max(knot,half_span)-centre)+wp.min(knot,half_span)
        if margin <= zero:
            continue
        excess = (centre-knot)+half_span
        if excess > zero:
            opposite = wp.sqrt(margin*(knot+near))*wp.sqrt(excess*(far+knot))
            adjacent = knot*knot-gap*far
            theta = wp.atan2(opposite,adjacent)
            sine = opposite/(scalar_t(2)*d*knot)
            cosine = adjacent/(scalar_t(2)*d*knot)
            result += rim_contribution(layers, layer, knot, theta, sine*cosine)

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

        # Euler lens flux: both physical half-arcs supply 2(r^2+delta)du.
        mass, mass_at_near = euler_polynomial(layers,layer,0,1,near,remainder,half_width,coefficients)
        mass = normal_polynomial(mass,degree,near,mid,half_width,normal)
        result[0] += scalar_t(2)*measure*integrate(mass,normal*mass_at_near,near,width,rf,moments,False)

        morris, morris_at_near = euler_polynomial(layers,layer,1,0,near,remainder,half_width,coefficients)
        morris = normal_polynomial(morris,degree-1,near,mid,half_width,normal)
        result[2] += scalar_t(2)*measure*integrate(morris,normal*morris_at_near,near,width,rf,moments,True)

        hessian, hessian_at_near = euler_polynomial(layers,layer,2,1,near,remainder,half_width,coefficients)
        hessian = normal_polynomial(hessian,degree-2,near,mid,half_width,normal)
        result[5] += scalar_t(2)*measure*integrate(hessian,normal*hessian_at_near,near,width,rf,moments,False)

        # r^2 times the regular primitive supplies the trace; sin^2(phi)
        # supplies the transverse entry without subtracting powers over d^2.
        quadratic, quadratic_at_near = euler_polynomial(layers,layer,1,2,near,remainder,half_width,coefficients)
        quadratic = normal_polynomial(quadratic,degree-1,near,mid,half_width,normal)
        trace = times_linear(times_linear(quadratic,degree+1,mid,half_width),degree+2,mid,half_width)
        trace_value = scalar_t(2)*measure*integrate(trace,normal*quadratic_at_near*near*near,
                                                  near,width,rf,moments,True)
        angular = angular_polynomial(quadratic,degree+1,near,far,mid,half_width,diameter,lower)
        transverse = scalar_t(8)*rho*rho*sine*sine/(q+near)*measure*integrate(
            angular,zero,near,width,rf,moments,True)
        result[3] += trace_value-transverse
        result[4] += transverse

        # Q_f(r)=int_r^knot t f(t)dt has gradient -y f(r). Integration
        # by parts in the physical arc angle expresses both first moments
        # as compact sin^2(phi) traces of their original radial profiles.
        first_factor = scalar_t(4)*rho*width*measure
        value = layer_polynomial(layers,layer,0,remainder,half_width,coefficients)
        first_mass = angular_polynomial(value,degree,near,far,mid,half_width,diameter,lower)
        result[1] -= first_factor*integrate(first_mass,zero,near,width,rf,moments,False)
        value = layer_polynomial(layers,layer,2,remainder,half_width,coefficients)
        laplacian = times_linear(value,degree-2,mid,half_width)-layer_polynomial(
            layers,layer,1,remainder,half_width,coefficients)
        first_laplacian = angular_polynomial(laplacian,degree-1,near,far,mid,half_width,diameter,lower)
        result[6] -= first_factor*integrate(first_laplacian,zero,near,width,rf,moments,True)
    return norm*result


@wp.func
def disc_volume(rho: scalar_t, d: scalar_t, kernel: int):
    return _evaluate_volume(rho, d, kernel, arc_polynomial())


@wp.kernel(enable_backward=False)
def measure_volume(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    moments = disc_volume(chart[i,0],chart[i,1],int(chart[i,2]))
    for slot in range(wp.static(len(volume_moments))):
        out[i,slot] = moments[slot]


def measurement_kernel(name):
    """Use the exact polynomial width of the selected volume profile."""
    kernel = KernelFunctions[name].value
    # The quadratic K1 primitive's degree is k-1, with two normal powers
    # and four transverse powers. Flux widths are k+3 for the Wendlands
    # and k+4 for the splines, whose derivative keeps a separate 1/r factor.
    extra = 3 if name.startswith("Wendland") else 2
    coefficients = wp.types.vector(length=WIDTH[name] + extra, dtype=scalar_t)

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), output: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        moments = _evaluate_volume(chart[i,0], chart[i,1], wp.static(kernel), coefficients())
        for slot in range(wp.static(len(volume_moments))):
            output[i,slot] = moments[slot]

    return measure
