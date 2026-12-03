"""Area trace of a 3D radial kernel on an offset circular end cap (unit support)."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.capped_axis import CapTail, _cap_slice, _tail_coefficients
from disc_moments.factored import integrate, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.elliptic import _duplication_shift, _rj_rest, carlson_rc_roots
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


@wp.func
def _cap_pole(near: scalar_t, end: scalar_t, height: scalar_t, scale: scalar_t,
              lower: scalar_t, upper: scalar_t, rf: scalar_t):
    """Integral of r/(r+height) in the normalized Carlson measure."""
    one = scalar_t(1)
    x = scale*lower
    y = scale*upper
    # Integrate a constant plus a simple pole in the transformed coordinate.
    # 1 <= p <= 2. The residue vanishes when the radial interval collapses.
    p = scale*((end+height)/(near+height))
    sx = wp.sqrt(x)
    sy = wp.sqrt(y)
    shift = _duplication_shift(sx, sy, one)
    alpha = p*(sx+sy+one) + sx*sy
    beta = wp.sqrt(p)*(p+shift)
    quarter = scalar_t(0.25)
    first = carlson_rc_roots(alpha, beta)
    rj, unused = _rj_rest((x+shift)*quarter, (y+shift)*quarter, (one+shift)*quarter,
                          (p+shift)*quarter, one, first)
    return (near*rf + scale*(height/(near+height))*(end-near)*rj/scalar_t(3))/(near+height)


@wp.func
def _cap_arc(tail: CapTail, degree: int, knot: scalar_t, height: scalar_t, near: scalar_t,
             end: scalar_t, normal: scalar_t, rf: scalar_t, moments: CapTail, pole: scalar_t):
    # Divide A(r)=T(height)-T(r) first by r-height, then by r+height.
    # Form the polynomial and the regular simple-pole remainder once per layer.
    inner = knot-height
    quotient = CapTail()
    carry = scalar_t(0)
    for j in range(degree, 0, -1):
        carry = inner*carry + tail[j]
        quotient[j-1] = carry
    divided = CapTail()
    carry = scalar_t(0)
    for j in range(degree-1, 0, -1):
        carry = (knot+height)*carry - quotient[j]
        divided[j-1] = carry
    residual = quotient[0] - (knot+height)*carry
    # A + normal*A/(r²-height²), integrated in the rim half-angle.
    half_width = (end-near)*scalar_t(.5)
    middle = (knot-end)+half_width
    coefficients = CapTail()
    endpoint = scalar_t(0)
    at_height = scalar_t(0)
    for j in range(degree, -1, -1):
        if j < degree:
            coefficients = times_linear(coefficients, degree-j-1, middle, -half_width)
        coeff = normal*divided[j] - tail[j]
        coefficients[0] += coeff
        endpoint = (knot-near)*endpoint + coeff
        at_height = inner*at_height + tail[j]
    coefficients[0] += at_height
    return integrate(coefficients, endpoint+at_height, near, end-near, rf, moments, False) + normal*residual*pole


@wp.func
def cap_trace(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int):
    """Return the normalized positive surface trace h times the physical cap integral."""
    zero = scalar_t(0)
    one = scalar_t(1)
    c = wp.abs(height)
    if c >= one or radius <= zero:
        return zero
    layers = kernel_layers(kernel)
    if layers.count < 0:
        return scalar_t(wp.nan)
    delta = radius-distance
    gap = wp.abs(delta)
    far_xy = radius+distance
    normal = delta*far_xy
    near = wp.sqrt(gap*gap+c*c)
    far = wp.sqrt(far_xy*far_xy+c*c)
    total = zero
    moments = CapTail()
    rf = zero
    pole = zero
    whole_arc = bool(False)
    for i in range(layers.count):
        knot = layers.radii[i]
        if c >= knot:
            continue
        footprint = wp.sqrt((knot-c)*(knot+c))
        tail = _tail_coefficients(knot,layers.degree,layers.coefficients[i])
        degree = layers.degree+2
        if distance == zero or delta >= footprint:
            cut_radius = radius
            if distance != zero:
                cut_radius = knot
            total += scalar_t(2)*scalar_t(wp.pi)*_cap_slice(cut_radius,c,knot,degree,tail)
            continue
        if -delta >= footprint:
            continue
        span = scalar_t(4)*radius*distance
        clipped = footprint < far_xy
        end = wp.min(knot,far)
        sine = one
        lower = zero
        if clipped:
            chord2 = (footprint-gap)*(footprint+gap)
            other2 = (far_xy-footprint)*(far_xy+footprint)
            sine = wp.sqrt(chord2/span)
            theta = wp.atan2(wp.sqrt(chord2)*wp.sqrt(other2), footprint*footprint-normal)
            lower = (other2/span)*((far+near)/(far+end))
            total += scalar_t(2)*theta*_cap_slice(knot,c,knot,degree,tail)
        scale = scalar_t(2)*near/(end+near)
        if clipped or not whole_arc:
            upper = one + (end-near)/(far+near)
            rf, moments = radial_measure(scale,lower,upper,CapTail())
            if normal != zero:
                if c == zero:
                    pole = rf
                else:
                    pole = _cap_pole(near,end,c,scale,lower,upper,rf)
            whole_arc = not clipped
        arc = _cap_arc(tail,degree,knot,c,near,end,normal,rf,moments,pole)
        total += scalar_t(4)*sine/(end+near)*arc
    return eval_C_d(3,kernel)*total


@wp.func
def capped_gradient_z(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int):
    """h G_z at any transverse offset, from both oriented cap traces."""
    if upper <= lower or wp.abs(lower) == wp.abs(upper):
        return scalar_t(0)
    return cap_trace(radius,distance,lower,kernel) - cap_trace(radius,distance,upper,kernel)
