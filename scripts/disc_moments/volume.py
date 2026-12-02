"""Exact unit-support disc volume moment probe, with the disc centred at (-d,0)."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.factored import integrate, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers

# Occupancy, axial first mass, Morris K1, axial and transverse quadratic
# K1, scalar Wrr, axial first Laplacian. The off-diagonal vanishes by parity.
volume_moments = wp.types.vector(length=7, dtype=scalar_t)
# Degree 10 in the quadratic K1 primitive, two powers of r in its
# normal flux, and four powers in its transverse geometric factor.
arc_polynomial = wp.types.vector(length=17, dtype=scalar_t)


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
                     remainder: scalar_t, half_width: scalar_t):
    """Finite centred coefficients of W, -W_r or W_rr for one power layer."""
    profile = arc_polynomial()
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
def beta_polynomial(power: int, radial_power: int, near: scalar_t, mid: scalar_t,
                    tail: scalar_t, remainder: scalar_t, half_width: scalar_t):
    """Centred polynomial and endpoint of int_0^1 t^p (knot-t*r)^k dt."""
    # The factor of r^j*(knot-r)^(k-j) is binomial(k,j) Beta(p+1,j+1).
    # Start with j=k and descend via Horner while growing the deficit power.
    weight = scalar_t(1) / scalar_t(radial_power + 1)
    for j in range(1,power+1):
        weight *= scalar_t(j) / scalar_t(radial_power+j+1)
    value = arc_polynomial()
    value[0] = weight
    deficit = arc_polynomial()
    deficit[0] = scalar_t(1)
    endpoint = weight
    tail_power = scalar_t(1)
    for j in range(1,power+1):
        weight *= scalar_t(radial_power+power-j+2) / scalar_t(j)
        deficit = times_linear(deficit,j-1,remainder,-half_width)
        value = times_linear(value,j-1,mid,half_width) + weight*deficit
        tail_power *= tail
        endpoint = near*endpoint + weight*tail_power
    return value, endpoint


@wp.func
def euler_polynomial(layers: KernelLayers, layer: int, derivative: int, radial_power: int,
                     near: scalar_t, mid: scalar_t, remainder: scalar_t, half_width: scalar_t):
    """Regular Euler primitive, retaining the separate 1/r factor for K1."""
    profile = arc_polynomial()
    endpoint = scalar_t(0)
    tail = layers.radii[layer]-near
    for n in range(derivative, layers.degree + 1):
        coefficient = layers.coefficients[layer, n]
        if coefficient == scalar_t(0):
            continue
        if derivative >= 1:
            coefficient *= scalar_t(n)
        if derivative == 2:
            coefficient *= scalar_t(n - 1)
        polynomial, value = beta_polynomial(n-derivative,radial_power,near,mid,tail,
                                           remainder,half_width)
        profile += coefficient*polynomial
        endpoint += coefficient*value
    return profile, endpoint


@wp.func
def normal_polynomial(profile: arc_polynomial, degree: int, near: scalar_t,
                      mid: scalar_t, half_width: scalar_t, normal: scalar_t):
    shifted = times_linear(profile,degree,half_width,half_width)
    return normal*profile + times_linear(shifted,degree+1,mid+near,half_width)


@wp.func
def angular_polynomial(profile: arc_polynomial, degree: int, near: scalar_t, far: scalar_t,
                       mid: scalar_t, half_width: scalar_t, diameter: scalar_t, lower: scalar_t):
    profile = times_linear(profile,degree,scalar_t(.5),scalar_t(.5))
    profile = times_linear(profile,degree+1,mid+near,half_width)
    profile = times_linear(profile,degree+2,scalar_t(.5)*(scalar_t(1)+lower),-half_width/diameter)
    return times_linear(profile,degree+3,scalar_t(1)+half_width/(far+near),half_width/(far+near))


@wp.func
def disc_volume(rho: scalar_t, d: scalar_t, kernel: int):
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
    moments = arc_polynomial()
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
        mass, mass_at_near = euler_polynomial(layers,layer,0,1,near,mid,remainder,half_width)
        mass = normal_polynomial(mass,degree,near,mid,half_width,normal)
        result[0] += scalar_t(2)*measure*integrate(mass,normal*mass_at_near,near,width,rf,moments,False)

        morris, morris_at_near = euler_polynomial(layers,layer,1,0,near,mid,remainder,half_width)
        morris = normal_polynomial(morris,degree-1,near,mid,half_width,normal)
        result[2] += scalar_t(2)*measure*integrate(morris,normal*morris_at_near,near,width,rf,moments,True)

        hessian, hessian_at_near = euler_polynomial(layers,layer,2,1,near,mid,remainder,half_width)
        hessian = normal_polynomial(hessian,degree-2,near,mid,half_width,normal)
        result[5] += scalar_t(2)*measure*integrate(hessian,normal*hessian_at_near,near,width,rf,moments,False)

        # r^2 times the regular primitive supplies the trace; sin^2(phi)
        # supplies the transverse entry without subtracting powers over d^2.
        quadratic, quadratic_at_near = euler_polynomial(layers,layer,1,2,near,mid,remainder,half_width)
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
        value = layer_polynomial(layers,layer,0,remainder,half_width)
        first_mass = angular_polynomial(value,degree,near,far,mid,half_width,diameter,lower)
        result[1] -= first_factor*integrate(first_mass,zero,near,width,rf,moments,False)
        value = layer_polynomial(layers,layer,2,remainder,half_width)
        laplacian = times_linear(value,degree-2,mid,half_width)-layer_polynomial(
            layers,layer,1,remainder,half_width)
        first_laplacian = angular_polynomial(laplacian,degree-1,near,far,mid,half_width,diameter,lower)
        result[6] -= first_factor*integrate(first_laplacian,zero,near,width,rf,moments,True)
    return norm*result


@wp.kernel(enable_backward=False)
def measure_volume(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    moments = disc_volume(chart[i,0],chart[i,1],int(chart[i,2]))
    for slot in range(wp.static(len(volume_moments))):
        out[i,slot] = moments[slot]
