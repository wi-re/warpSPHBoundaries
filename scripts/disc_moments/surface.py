"""Surface and cutoff primitives for a unit-support disc centred at (-d, 0)."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.coverage import half_arc, lens_areas
from disc_moments.cutoff import cutoff_trace, store_cutoff
from warpSPHBoundaries.fluxbridge.discs.factored import integrate, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import KernelLayers, kernel_layers
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


# The two factors of r in the axial lever add at most two to degree 11.
surface_polynomial = wp.types.vector(length=14, dtype=scalar_t)
arc_bound_vector = wp.types.vector(length=8, dtype=scalar_t)

SURFACE_COLUMNS = (
    "exposed_angle", "surface_length", "surface_x", "surface_y",
    "surface_W", "surface_xW", "surface_yW", "surface_cone_W",
    "cone_gx", "cone_gy", "lens_area", "half_plane_area",
    "cutoff_length", "cutoff_W", "cutoff_xW", "cutoff_yW",
    "cutoff_K1", "cutoff_xK1", "cutoff_yK1", "cutoff_tK1",
)


@wp.struct
class ArcEndpoint:
    width: scalar_t
    mid: scalar_t
    half_width: scalar_t
    measure: scalar_t
    rf: scalar_t
    moments: surface_polynomial


@wp.struct
class ArcBounds:
    count: int
    widths: arc_bound_vector
    remainders: arc_bound_vector
    even: arc_bound_vector
    odd: arc_bound_vector


@wp.struct
class SurfaceValues:
    angle: scalar_t
    length: scalar_t
    x: scalar_t
    y: scalar_t
    w: scalar_t
    xw: scalar_t
    yw: scalar_t
    cone_w: scalar_t
    cone_gx: scalar_t


@wp.func
def make_endpoint(near: scalar_t, far: scalar_t, diameter: scalar_t,
                  width: scalar_t, remainder: scalar_t) -> ArcEndpoint:
    endpoint = ArcEndpoint()
    total = scalar_t(2)*near+width
    # In the shared centred Carlson chart v=(r-near)/width, with z=2v-1.
    sine = wp.sqrt((width/diameter)*(total/(far+near)))
    rf, moments = radial_measure(scalar_t(2)*near/total,remainder/diameter,
                                 scalar_t(1)+width/(far+near),surface_polynomial())
    endpoint.width = width
    endpoint.half_width = width/scalar_t(2)
    endpoint.mid = near+endpoint.half_width
    endpoint.measure = scalar_t(2)*sine/total
    endpoint.rf = rf
    endpoint.moments = moments
    return endpoint


@wp.func
def cone_gradient(rho: scalar_t, near: scalar_t, far: scalar_t, diameter: scalar_t,
                  endpoint: ArcEndpoint) -> scalar_t:
    # Integrate the compact cone by parts in the physical circle angle.
    # rho*d*sin(phi)^2 = width*v*(r+near)*(1-width*v/diameter)*(1+width*v/(far+near)).
    half = scalar_t(0.5)
    one = scalar_t(1)
    p = surface_polynomial()
    p[0] = half
    p[1] = half
    p = times_linear(p,1,endpoint.mid+near,endpoint.half_width)
    p = times_linear(p,2,one-endpoint.half_width/diameter,-endpoint.half_width/diameter)
    p = times_linear(p,3,one+endpoint.half_width/(far+near),endpoint.half_width/(far+near))
    value = integrate(p,scalar_t(0),near,endpoint.width,endpoint.rf,endpoint.moments,True)
    # The centre is on the negative x axis.
    return -scalar_t(12)/scalar_t(wp.pi)*rho*endpoint.width*endpoint.measure*value


@wp.func
def physical_endpoint(angle: scalar_t, full_angle: scalar_t, near: scalar_t, far: scalar_t,
                      diameter: scalar_t, full_width: scalar_t, full_remainder: scalar_t):
    zero = scalar_t(0)
    two = scalar_t(2)
    if angle >= full_angle:
        return full_width, full_remainder
    if angle <= zero:
        return zero, diameter
    sine = wp.sin(angle/two)
    delta_squared = (diameter*sine)*(far+near)*sine
    q = wp.sqrt(near*near+delta_squared)
    width = wp.min(full_width,delta_squared/(q+near)) if q+near > zero else zero
    cosine = wp.cos(angle/two)
    remainder = (diameter*cosine)*((far+near)/(far+q))*cosine
    return width, remainder


@wp.func
def surface_cone_value(rho: scalar_t, near: scalar_t, margin: scalar_t,
                       endpoint: ArcEndpoint) -> scalar_t:
    cone = surface_polynomial()
    cone[0] = margin-endpoint.half_width
    cone[1] = -endpoint.half_width
    cone_norm = scalar_t(3)/scalar_t(wp.pi)
    return scalar_t(2)*rho*cone_norm*endpoint.measure*integrate(
        cone,margin,near,endpoint.width,endpoint.rf,endpoint.moments,False
    )


@wp.func
def layer_surface(rho: scalar_t, d: scalar_t, near: scalar_t, margin: scalar_t, norm: scalar_t,
                  layers: KernelLayers, layer: int, endpoint: ArcEndpoint):
    zero = scalar_t(0)
    two = scalar_t(2)
    p = surface_polynomial()
    value_at_near = zero
    u_mid = margin-endpoint.half_width
    for k in range(layers.degree+1):
        p = times_linear(p,k-1,u_mid,-endpoint.half_width)
        coefficient = layers.coefficients[layer,layers.degree-k]
        p[0] += coefficient
        value_at_near = value_at_near*margin+coefficient
    measure = two*rho*norm*endpoint.measure
    w = measure*integrate(p,value_at_near,near,endpoint.width,endpoint.rf,endpoint.moments,False)

    # x = rho-d-width*v*(r+near)/(2d).
    axial = times_linear(p,layers.degree,scalar_t(0.5),scalar_t(0.5))
    axial = times_linear(axial,layers.degree+1,endpoint.mid+near,endpoint.half_width)
    axial = (rho-d)*p-(endpoint.width/(two*d))*axial
    xw = measure*integrate(axial,(rho-d)*value_at_near,near,endpoint.width,
                           endpoint.rf,endpoint.moments,False)

    # y du = (2rho/(4rho*d))*r dr. Integrate centred even powers exactly.
    radial = times_linear(p,layers.degree,endpoint.mid,endpoint.half_width)
    transverse = zero
    for j in range((layers.degree+1)//2+1):
        transverse += radial[2*j]/scalar_t(2*j+1)
    return w, xw, rho*norm*(endpoint.width/d)*transverse


@wp.func
def surface_prefix(rho: scalar_t, d: scalar_t, phi_limit: scalar_t, kernel: int,
                   include_cone: bool) -> SurfaceValues:
    """Upper physical arc from the nearest point to min(phi_limit, support angle)."""
    result = SurfaceValues()
    zero = scalar_t(0)
    one = scalar_t(1)
    two = scalar_t(2)
    cone_norm = scalar_t(3)/scalar_t(wp.pi)
    if rho <= zero:
        return result
    full_angle = half_arc(rho,one,d)
    angle = wp.clamp(phi_limit,zero,full_angle)
    result.angle = angle
    result.length = rho*angle
    sine_half = wp.sin(angle/two)
    result.x = rho*(rho*wp.sin(angle)-d*angle)
    result.y = two*rho*rho*sine_half*sine_half
    if d == zero:
        if rho <= one:
            w = eval_C_d(2,kernel)*eval_k(rho,2,kernel)
            result.w = w*result.length
            result.xw = w*result.x
            result.yw = w*result.y
            result.cone_w = cone_norm*(one-rho)*result.length
        return result
    if full_angle <= zero:
        return result

    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = centre-half_span
    far = rho+d
    diameter = two*half_span
    support_margin = (wp.max(one,half_span)-centre)+wp.min(one,half_span)
    full_width = wp.min(diameter,support_margin)
    full_remainder = wp.max(zero,(centre-one)+half_span)
    exposed_width, exposed_remainder = physical_endpoint(
        angle,full_angle,near,far,diameter,full_width,full_remainder
    )
    if exposed_width <= zero:
        if include_cone:
            full = make_endpoint(near,far,diameter,full_width,full_remainder)
            result.cone_gx = cone_gradient(rho,near,far,diameter,full)
        return result
    outer = make_endpoint(near,far,diameter,exposed_width,exposed_remainder)
    if include_cone:
        full = outer
        if exposed_width != full_width:
            full = make_endpoint(near,far,diameter,full_width,full_remainder)
        result.cone_gx = cone_gradient(rho,near,far,diameter,full)
    result.cone_w = surface_cone_value(rho,near,support_margin,outer)

    norm = eval_C_d(2,kernel)
    layers = kernel_layers(kernel)
    endpoint = outer
    last_width = exposed_width
    for layer in range(layers.count):
        radius = layers.radii[layer]
        margin = (wp.max(radius,half_span)-centre)+wp.min(radius,half_span)
        width = wp.min(margin,exposed_width)
        if width > zero:
            if width != last_width:
                remainder = wp.max(zero,(centre-radius)+half_span)
                endpoint = make_endpoint(near,far,diameter,width,remainder)
                last_width = width
            w,xw,yw = layer_surface(rho,d,near,margin,norm,layers,layer,endpoint)
            result.w += w
            result.xw += xw
            result.yw += yw
    return result


@wp.func
def complete_cone(rho: scalar_t, d: scalar_t) -> scalar_t:
    """Axial cone gradient of the full lens, without a surface trace request."""
    zero = scalar_t(0)
    one = scalar_t(1)
    if rho <= zero or d <= zero:
        return zero
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = centre-half_span
    far = rho+d
    diameter = scalar_t(2)*half_span
    width = wp.min(diameter,(wp.max(one,half_span)-centre)+wp.min(one,half_span))
    if width <= zero:
        return zero
    remainder = wp.max(zero,(centre-one)+half_span)
    value = make_endpoint(near,far,diameter,width,remainder)
    return cone_gradient(rho,near,far,diameter,value)


@wp.func
def append_bound(bounds: ArcBounds, width: scalar_t, remainder: scalar_t,
                 even: scalar_t, odd: scalar_t) -> ArcBounds:
    # Two caller endpoints and the common seam endpoint can be nonzero
    # after reflection and clipping. Add up to four knots and a cone endpoint.
    if width <= scalar_t(0):
        return bounds
    for i in range(bounds.count):
        if width == bounds.widths[i]:
            bounds.even[i] += even
            bounds.odd[i] += odd
            return bounds
    i = bounds.count
    bounds.widths[i] = width
    bounds.remainders[i] = remainder
    bounds.even[i] = even
    bounds.odd[i] = odd
    bounds.count += 1
    return bounds


@wp.func
def layer_endpoint_weights(bounds: ArcBounds, i: int, margin: scalar_t):
    # A knot clips every endpoint at or beyond it to the same radial
    # position. Collapse their signed weights before computing moments.
    zero = scalar_t(0)
    width = bounds.widths[i]
    if width < margin:
        return bounds.even[i], bounds.odd[i]
    even = zero
    odd = zero
    if width == margin:
        for j in range(bounds.count):
            if bounds.widths[j] >= width:
                even += bounds.even[j]
                odd += bounds.odd[j]
    return even, odd


@wp.func
def surface_arc(rho: scalar_t, d: scalar_t, phi_lo: scalar_t, phi_hi: scalar_t,
                kernel: int, include_cone: bool = False) -> SurfaceValues:
    """Physical support-clipped arc, in increasing phi with wrap at pi.

    Equal endpoints are empty. An interval of at least one full turn
    takes the physical circle once. The optional cone gradient is
    evaluated on the whole lens, independently of the exposed arc.
    """
    zero = scalar_t(0)
    pi = scalar_t(wp.pi)
    period = scalar_t(2)*pi
    extent = phi_hi-phi_lo
    start = phi_lo-period*wp.floor((phi_lo+pi)/period)
    if wp.abs(extent) >= period:
        start = -pi
        extent = period
    elif extent < zero:
        extent += period
    end = start+extent
    result = SurfaceValues()
    if extent <= zero or rho <= zero:
        if include_cone:
            result.cone_gx = complete_cone(rho,d)
        return result

    # One upper prefix needs a single exposed endpoint and can share it
    # with the cone when both requests have the same radial endpoint.
    if start == zero and end <= pi:
        return surface_prefix(rho,d,end,kernel,include_cone)

    one = scalar_t(1)
    two = scalar_t(2)
    full_angle = half_arc(rho,one,d)
    if full_angle <= zero:
        return result
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    near = centre-half_span
    far = rho+d
    diameter = two*half_span
    support_margin = (wp.max(one,half_span)-centre)+wp.min(one,half_span)
    full_width = wp.min(diameter,support_margin)
    full_remainder = wp.max(zero,(centre-one)+half_span)
    bounds = ArcBounds()
    min_width = full_width
    max_width = zero
    for winding in range(2):
        shift = period*scalar_t(winding)
        lo = wp.max(-pi,start-shift)
        hi = wp.min(pi,end-shift)
        for side in range(2):
            reflection = one
            a = wp.max(lo,zero)
            b = wp.min(hi,full_angle)
            if side == 1:
                reflection = -one
                a = wp.max(-hi,zero)
                b = wp.min(-lo,full_angle)
            if b > a:
                angle = b-a
                mean = (a+b)/two
                swing = two*wp.sin(angle/two)
                result.angle += angle
                result.length += rho*angle
                result.x += rho*(rho*wp.cos(mean)*swing-d*angle)
                result.y += reflection*rho*rho*wp.sin(mean)*swing
                if d > zero:
                    lower, low_remainder = physical_endpoint(a,full_angle,near,far,diameter,
                                                               full_width,full_remainder)
                    upper, high_remainder = physical_endpoint(b,full_angle,near,far,diameter,
                                                               full_width,full_remainder)
                    min_width = wp.min(min_width,lower)
                    max_width = wp.max(max_width,upper)
                    bounds = append_bound(bounds,lower,low_remainder,-one,-reflection)
                    bounds = append_bound(bounds,upper,high_remainder,one,reflection)
    norm = eval_C_d(2,kernel)
    if d == zero:
        w = norm*eval_k(rho,2,kernel)
        result.w = w*result.length
        result.xw = w*result.x
        result.yw = w*result.y
        result.cone_w = scalar_t(3)/pi*(one-rho)*result.length
        return result

    layers = kernel_layers(kernel)
    for layer in range(layers.count):
        radius = layers.radii[layer]
        margin = (wp.max(radius,half_span)-centre)+wp.min(radius,half_span)
        if min_width < margin and margin < max_width:
            remainder = wp.max(zero,(centre-radius)+half_span)
            bounds = append_bound(bounds,margin,remainder,zero,zero)
    if include_cone:
        bounds = append_bound(bounds,full_width,full_remainder,zero,zero)
    for i in range(bounds.count):
        width = bounds.widths[i]
        endpoint = ArcEndpoint()
        have_endpoint = bool(False)
        complete = include_cone and width == full_width
        if bounds.even[i] != zero or complete:
            endpoint = make_endpoint(near,far,diameter,width,bounds.remainders[i])
            have_endpoint = True
            if bounds.even[i] != zero:
                result.cone_w += bounds.even[i]*surface_cone_value(rho,near,support_margin,endpoint)
            if complete:
                result.cone_gx = cone_gradient(rho,near,far,diameter,endpoint)
        for layer in range(layers.count):
            radius = layers.radii[layer]
            margin = (wp.max(radius,half_span)-centre)+wp.min(radius,half_span)
            if margin <= min_width:
                continue
            even,odd = layer_endpoint_weights(bounds,i,margin)
            if even != zero or odd != zero:
                if not have_endpoint:
                    endpoint = make_endpoint(near,far,diameter,width,bounds.remainders[i])
                    have_endpoint = True
                w,xw,yw = layer_surface(rho,d,near,margin,norm,layers,layer,endpoint)
                result.w += even*w
                result.xw += even*xw
                result.yw += odd*yw
    return result


@wp.func
def quarter_arc(rho: scalar_t, d: scalar_t, kernel: int) -> SurfaceValues:
    return surface_arc(rho,d,scalar_t(0),scalar_t(wp.pi)/scalar_t(2),kernel,True)


@wp.func
def probe_normal() -> vec2:
    return vec2(scalar_t(3)/scalar_t(5),scalar_t(4)/scalar_t(5))


@wp.func
def store_arc(out: wp.array2d(dtype=scalar_t), row: int, surface: SurfaceValues):
    out[row,0] = surface.angle
    out[row,1] = surface.length
    out[row,2] = surface.x
    out[row,3] = surface.y
    out[row,4] = surface.w
    out[row,5] = surface.xw
    out[row,6] = surface.yw
    out[row,7] = surface.cone_w
    out[row,8] = surface.cone_gx
    out[row,9] = scalar_t(0)


@wp.kernel(enable_backward=False)
def measure_surface(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    rho = chart[row,0]
    d = chart[row,1]
    kernel = int(chart[row,2])
    normal = probe_normal()
    store_arc(out,row,quarter_arc(rho,d,kernel))
    area, half_area = lens_areas(rho,d,normal)
    out[row,10] = area
    out[row,11] = half_area
    store_cutoff(out,row,12,cutoff_trace(rho,d,normal,scalar_t(1)/scalar_t(8),kernel))


@wp.kernel(enable_backward=False, module="unique")
def measure_exposed_arc(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    store_arc(out,row,quarter_arc(chart[row,0],chart[row,1],int(chart[row,2])))


@wp.kernel(enable_backward=False, module="unique")
def measure_coverage(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    area, half_area = lens_areas(chart[row,0],chart[row,1],probe_normal())
    out[row,0] = area
    out[row,1] = half_area


@wp.kernel(enable_backward=False, module="unique")
def measure_cutoff(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    store_cutoff(out,row,0,cutoff_trace(chart[row,0],chart[row,1],probe_normal(),
                                       scalar_t(1)/scalar_t(8),int(chart[row,2])))
