"""Elementary moments of one directed edge of an oriented planar face at unit support."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.edges.line_moments import (
    divided_log1p, inverse_radius_interval, signed_chord_angle,
)
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers, moments_t

vec3 = wp.types.vector(length=3, dtype=scalar_t)
vec2 = wp.types.vector(length=2, dtype=scalar_t)


edge_values = wp.types.vector(length=7, dtype=scalar_t)


@wp.func
def solid_interval(a: scalar_t, w: scalar_t, lo: scalar_t, hi: scalar_t,
                   c: scalar_t, r0: scalar_t, r1: scalar_t) -> scalar_t:
    v0 = wp.abs(w)/(c+a) * (lo/(r0+c))
    v1 = wp.abs(w)/(c+a) * (hi/(r1+c))
    return wp.sign(w)*(scalar_t(2)*wp.atan2(v1-v0, scalar_t(1)+v0*v1))


@wp.func
def scaled_seeds(radius: scalar_t, a: scalar_t, c: scalar_t, w: scalar_t,
                 lo: scalar_t, hi: scalar_t, r0: scalar_t, r1: scalar_t) -> vec3:
    width = hi-lo
    length = r0+r1
    left,right = r0+lo,r1-hi
    if lo < scalar_t(0):
        left = c*(c/(r0-lo))
    if hi > scalar_t(0):
        right = c*(c/(r1+hi))
    cross = left+right
    # Split the definite inverse-radius logarithm into two positive
    # increments, then evaluate the deficit with the common width factored.
    if cross > scalar_t(0) and wp.isfinite(width/cross):
        x = width/length
        plus = divided_log1p(x)
        minus = divided_log1p(width/cross)
        one = scalar_t(1)
        h_excess = scalar_t(0.5)*((plus-one)+(minus-one+x)*(length/cross))
        radial_delta = lo*(lo/(r0+c))+hi*(hi/(r1+c))
        line_deficit = (radius-c)+c*(radial_delta-scalar_t(2)*c*h_excess)/length

        product = (lo/(r0+c))*(hi/(r1+c))
        eta = wp.abs(w)/(c+a)
        etasq = eta*eta
        angle_den = scalar_t(1)+etasq*product
        angle_deficit = scalar_t(0)
        angle = scalar_t(0)
        eta_x = eta*x
        if eta_x != scalar_t(0):
            numerator = eta_x*(scalar_t(1)-product)
            argument = numerator/angle_den
            if argument > scalar_t(0) and wp.isfinite(argument):
                angle = wp.atan(argument)
                angle_deficit = ((one+etasq)*product
                                 +(one-product)*(argument-angle)/argument)/angle_den
            else:
                angle = wp.atan2(numerator,angle_den)
                angle_deficit = one-angle/eta_x
        weighted_deficit = (scalar_t(2)*w/length)*((c+a)*h_excess-scalar_t(0.5)*radial_delta+a*angle_deficit)
        return vec3(line_deficit,weighted_deficit,scalar_t(2)*wp.sign(w)*angle)
    inverse = inverse_radius_interval(lo,hi,r0,r1,c)/width
    solid = solid_interval(a,w,lo,hi,c,r0,r1)
    return vec3(radius-c*c*inverse,(c+a)*(w*inverse-a*(solid/width))-w,solid)


@wp.func
def edge_moments(height: scalar_t, w: scalar_t, lo: scalar_t, hi: scalar_t,
                 layers: KernelLayers, layer: int, inventory: bool) -> edge_values:
    """Return T[1], U[1], line W, line tW, line J, face J and compact occupancy.

    The historical face probe requests only T and U. The isolated edge probe
    requests all seven and shares the same endpoint and finite moment recurrence.
    """
    radius = layers.radii[layer]
    zero = scalar_t(0)
    one = scalar_t(1)
    a = wp.abs(height)
    result = edge_values(zero)
    if a >= radius or (not inventory and w == zero):
        return result

    c = wp.sqrt(a*a + w*w)
    volume = moments_t()
    if inventory and height != zero and w != zero:
        # F(r) = integral_0^1 v^2 W(v*r) dv inside this layer.
        tail = zero
        for j in range(layers.degree+1):
            k = layers.degree-j
            n = scalar_t(k+1)
            tail = radius*tail + layers.coefficients[layer,k]/(n*(n+one)*(n+scalar_t(2)))
            volume[k] = n*(n+one)*tail
    mass = radius*radius*radius*volume[0]
    # On the interior use the divided difference (A^k-u^k)/(A-u),
    # A=R-a, u=R-r. The exterior carries the saturated radial primitive.
    A = radius - a
    chord2 = (radius-c)*(radius+c)
    left = lo
    right = lo
    chord = zero
    if chord2 > zero:
        chord = wp.sqrt(chord2)
        left = wp.clamp(-chord, lo, hi)
        right = wp.clamp(chord, lo, hi)
    outside = signed_chord_angle(w, lo, left) + signed_chord_angle(w, right, hi)
    length = right-left
    trace = zero
    deficit = zero
    weighted = zero
    weighted_deficit = zero
    u0 = zero
    u1 = zero
    solid = zero
    delta_u = zero
    if right > left:
        trace = one
        deficit = radius
        r0 = wp.sqrt(c*c + left*left)
        r1 = wp.sqrt(c*c + right*right)
        u0 = (chord-left)*(chord+left)/(radius+r0)
        u1 = (chord-right)*(chord+right)/(radius+r1)
        delta_u = -(left+right)/(r0+r1)
        if c > zero:
            seed = scaled_seeds(radius,a,c,w,left,right,r0,r1)
            deficit = seed[0]
            weighted_deficit = seed[1]
            solid = seed[2]
            weighted = (weighted_deficit+w*trace)/(c+a)

    powerA = one
    divdiff = zero
    difference = zero
    if inventory and w != zero and height != zero:
        result[6] = wp.sign(height)*mass*((a/radius-one)*outside - solid)
    h_prev = zero
    h_prev2 = zero
    power0 = one
    power1 = one
    degree_limit = layers.degree+3
    if inventory:
        degree_limit += 2
    for k in range(degree_limit):
        basis = powerA*outside + divdiff*length
        # F_U(u)=u^j, F_T(u)=R*u^(j+1)/(j+1)-u^(j+2)/(j+2).
        if k <= layers.degree:
            result[1] += layers.coefficients[layer,k]*basis
            if inventory:
                result[2] += layers.coefficients[layer,k]*trace
        h = zero
        if k > 0:
            coef = zero
            if k-1 <= layers.degree:
                coef = radius*layers.coefficients[layer,k-1]
            if k >= 2 and k-2 <= layers.degree:
                coef -= layers.coefficients[layer,k-2]
            h = coef/scalar_t(k)
            result[0] += coef*basis/scalar_t(k)
            if inventory:
                result[3] -= h*difference
                result[4] -= h*trace
                result[5] += (h_prev2-radius*h_prev)*basis/scalar_t(k)
                flux = zero
                if k-1 <= layers.degree:
                    flux = radius*volume[k-1]
                if k>=2 and k-2 <= layers.degree:
                    flux -= volume[k-2]
                result[6] += height*flux*basis/scalar_t(k)
        h_prev2 = h_prev
        h_prev = h
        # Divide the endpoint differences by the chord width before
        # propagating the moments. Recover the physical line measure once.
        difference = u0*difference+delta_u*power1
        power0 *= u0
        power1 *= u1
        order = scalar_t(k+1)
        divdiff = A*divdiff + weighted
        next_trace = (power0+right*difference + order*deficit)/(order+one)
        # Evolve the line and weighted deficits with the same trace state.
        # They differ from the original moments by exact linear combinations.
        deficit = radius*(next_trace+deficit)-chord2*trace
        weighted_deficit = (radius+a)*weighted_deficit+w*((radius-c)*trace-next_trace)
        if c+a > zero:
            weighted = (weighted_deficit+w*next_trace)/(c+a)
        trace = next_trace
        powerA *= A
    result[2] *= length
    result[3] *= length
    result[4] *= length
    return result


@wp.kernel(enable_backward=False)
def edge_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
              kernel: int, values: wp.array(dtype=edge_values)):
    i = wp.tid()
    q = queries[i]
    # Edge along +x in z=0, outward face conormal along -y.
    a = -q[2]
    lo = points[0][0] - q[0]
    hi = points[1][0] - q[0]
    layers = kernel_layers(kernel)
    total = edge_values(scalar_t(0))
    for layer in range(layers.count):
        total += edge_moments(a, q[1], lo, hi, layers, layer, True)
    values[i] = eval_C_d(3, kernel) * total
