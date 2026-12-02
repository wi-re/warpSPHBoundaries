"""Elementary research evaluator for the W and -W_r/r traces of one 3D face.

Coordinates use the query origin and unit support. Both profiles use the
same knot intersections and elementary endpoint terms. See polyhedral-moments.md.
"""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.line_moments import inverse_radius_interval, signed_chord_angle
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers

vec3 = wp.types.vector(length=3, dtype=scalar_t)
vec2 = wp.types.vector(length=2, dtype=scalar_t)


@wp.func
def edge_layer(a: scalar_t, w: scalar_t, lo: scalar_t, hi: scalar_t,
               layers: KernelLayers, layer: int) -> vec2:
    radius = layers.radii[layer]
    zero = scalar_t(0)
    one = scalar_t(1)
    if a >= radius or w == zero:
        return vec2(zero)

    # On the interior use the divided difference (A^k-u^k)/(A-u),
    # A=R-a, u=R-r. The exterior carries the saturated radial primitive.
    A = radius - a
    c = wp.sqrt(a*a + w*w)
    chord2 = (radius-c)*(radius+c)
    left = lo
    right = lo
    chord = zero
    if chord2 > zero:
        chord = wp.sqrt(chord2)
        left = wp.clamp(-chord, lo, hi)
        right = wp.clamp(chord, lo, hi)
    outside = signed_chord_angle(w, lo, left) + signed_chord_angle(w, right, hi)
    trace = right-left
    inverse = zero
    weighted = zero
    u0 = zero
    u1 = zero
    if right > left:
        r0 = wp.sqrt(c*c + left*left)
        r1 = wp.sqrt(c*c + right*right)
        u0 = (chord-left)*(chord+left)/(radius+r0)
        u1 = (chord-right)*(chord+right)/(radius+r1)
        inverse = inverse_radius_interval(left, right, r0, r1, c)
        # Integrate w/(r+a) by the hyperbolic half-angle coordinate.
        v0 = wp.abs(w)/(c+a) * (left/(r0+c))
        v1 = wp.abs(w)/(c+a) * (right/(r1+c))
        weighted = w*inverse - scalar_t(2)*a*wp.sign(w)*wp.atan2(v1-v0, one+v0*v1)

    powerA = one
    divdiff = zero
    end0 = left
    end1 = right
    result = vec2(zero)
    for k in range(layers.degree+3):
        basis = powerA*outside + divdiff
        # F_U(u)=u^j, F_T(u)=R*u^(j+1)/(j+1)-u^(j+2)/(j+2).
        if k <= layers.degree:
            result[1] += layers.coefficients[layer,k]*basis
        if k > 0:
            coef = zero
            if k-1 <= layers.degree:
                coef = radius*layers.coefficients[layer,k-1]
            if k >= 2:
                coef -= layers.coefficients[layer,k-2]
            result[0] += coef*basis/scalar_t(k)
        order = scalar_t(k+1)
        divdiff = A*divdiff + weighted
        weighted = (radius+a)*weighted - w*trace
        end0 *= u0
        end1 *= u1
        next_trace = ((end1-end0) + order*(radius*trace - c*c*inverse))/(order+one)
        inverse = radius*inverse - trace
        trace = next_trace
        powerA *= A
    return result


@wp.func
def face_traces(p0: vec3, p1: vec3, p2: vec3, q: vec3, kernel: int) -> vec2:
    normal = wp.normalize(wp.cross(p1-p0, p2-p0))
    a = wp.abs(wp.dot(p0-q, normal))
    if a >= scalar_t(1):
        return vec2(scalar_t(0))
    layers = kernel_layers(kernel)
    result = vec2(scalar_t(0))
    exterior = bool(False)
    min_dist2 = scalar_t(1)
    p = p0
    for side in range(3):
        end = p1
        if side == 1:
            end = p2
        elif side == 2:
            end = p0
        tangent = wp.normalize(end-p)
        w = wp.dot(p-q, wp.cross(tangent, normal))
        lo = wp.dot(p-q, tangent)
        hi = wp.dot(end-q, tangent)
        exterior = exterior or w < scalar_t(0)
        t = wp.clamp(scalar_t(0), lo, hi)
        min_dist2 = wp.min(min_dist2, a*a+w*w+t*t)
        for layer in range(layers.count):
            result += edge_layer(a,w,lo,hi,layers,layer)
        p = end
    if exterior and min_dist2 >= scalar_t(1):
        return vec2(scalar_t(0))
    return result * eval_C_d(3,kernel)


@wp.kernel(enable_backward=False)
def face_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
              kernel: int, values: wp.array(dtype=vec2)):
    i = wp.tid()
    values[i] = face_traces(points[0],points[1],points[2],queries[i],kernel)
