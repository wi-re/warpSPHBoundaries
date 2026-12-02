"""Surface and cutoff primitives for a unit-support disc centred at (-d, 0)."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from disc_moments.factored import integrate, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.edges.affine_trace import tangent_kernel_trace
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval
from warpSPHBoundaries.fluxbridge.edges.laplacian import laplacian_flux
from warpSPHBoundaries.fluxbridge.edges.spatial_moments import radial_coefficients
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


# The two factors of r in the axial lever add at most two to degree 11.
surface_polynomial = wp.types.vector(length=14, dtype=scalar_t)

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


@wp.struct
class CutoffValues:
    length: scalar_t
    w: scalar_t
    yw: vec2
    k1: scalar_t
    yk1: vec2
    tangent_k1: scalar_t


@wp.func
def half_arc(own: scalar_t, other: scalar_t, d: scalar_t) -> scalar_t:
    """Half-angle extent in the physical circle angle, about its closest point."""
    centre = wp.max(own,d)
    half_span = wp.min(own,d)
    remainder = (centre-other)+half_span
    if remainder <= scalar_t(0):
        return scalar_t(wp.pi)
    margin = (wp.max(other,half_span)-centre)+wp.min(other,half_span)
    if margin <= scalar_t(0):
        return scalar_t(0)
    sine = wp.sqrt(margin*(other+(centre-half_span)))
    cosine = wp.sqrt(remainder*(centre+half_span+other))
    return scalar_t(2)*wp.atan2(sine, cosine)


@wp.func
def gate_arc(extent: scalar_t, cosine_weight: scalar_t, sine_weight: scalar_t,
             threshold: scalar_t):
    """Integrate 1 and cos(phi) on [-extent,extent] in a unit-normal half-plane."""
    one = scalar_t(1)
    zero = scalar_t(0)
    if threshold >= one or extent <= zero:
        return zero, zero
    if threshold <= -one:
        cosine = zero
        if extent < scalar_t(wp.pi):
            cosine = scalar_t(2)*wp.sin(extent)
        return scalar_t(2)*extent, cosine
    phase = wp.atan2(sine_weight, cosine_weight)
    reach = wp.atan2(wp.sqrt((one-threshold)*(one+threshold)), threshold)
    angle = zero
    cosine = zero
    for shift in range(-1,2):
        centre = phase + scalar_t(2)*scalar_t(wp.pi)*scalar_t(shift)
        lo = wp.max(-extent, centre-reach)
        hi = wp.min(extent, centre+reach)
        if hi > lo:
            width = hi-lo
            angle += width
            cosine += scalar_t(2)*wp.sin(width/scalar_t(2))*wp.cos((hi+lo)/scalar_t(2))
    return angle, cosine


@wp.func
def lens_areas(rho: scalar_t, d: scalar_t, normal: vec2):
    """Lens area and the part with normal dot y > 0, for a unit normal."""
    one = scalar_t(1)
    two = scalar_t(2)
    if rho <= scalar_t(0):
        return scalar_t(0), scalar_t(0)
    if d == scalar_t(0):
        radius = wp.min(rho,one)
        area = scalar_t(wp.pi)*radius*radius
        return area, area/two
    solid_angle = half_arc(rho,one,d)
    support_angle = half_arc(one,rho,d)
    sine = scalar_t(0)
    if solid_angle < scalar_t(wp.pi):
        sine = wp.sin(solid_angle)
    area = support_angle+rho*(rho*solid_angle-d*sine)

    # A ray through the query supplies zero Green flux. The support rim
    # has y dot n=1. The physical rim has y dot n=rho-d*cos(phi).
    outer, _ = gate_arc(support_angle,-normal[0],normal[1],scalar_t(0))
    retained, cosine = gate_arc(solid_angle,normal[0],normal[1],d*normal[0]/rho)
    area_half = (outer+rho*(rho*retained-d*cosine))/two
    return area, area_half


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
    exposed_width = full_width
    exposed_remainder = full_remainder
    if angle < full_angle:
        delta_squared = (diameter*sine_half)*(far+near)*sine_half
        q = wp.sqrt(near*near+delta_squared)
        exposed_width = wp.min(full_width,delta_squared/(q+near)) if q+near > zero else zero
        cosine_half = wp.cos(angle/two)
        exposed_remainder = (diameter*cosine_half)*((far+near)/(far+q))*cosine_half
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
    cone = surface_polynomial()
    cone[0] = support_margin-outer.half_width
    cone[1] = -outer.half_width
    result.cone_w = two*rho*cone_norm*outer.measure*integrate(
        cone,support_margin,near,outer.width,outer.rf,outer.moments,False
    )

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
            p = surface_polynomial()
            value_at_near = zero
            u_mid = margin-endpoint.half_width
            for k in range(layers.degree+1):
                p = times_linear(p,k-1,u_mid,-endpoint.half_width)
                coefficient = layers.coefficients[layer,layers.degree-k]
                p[0] += coefficient
                value_at_near = value_at_near*margin+coefficient
            measure = two*rho*norm*endpoint.measure
            result.w += measure*integrate(p,value_at_near,near,endpoint.width,endpoint.rf,endpoint.moments,False)

            # x = rho-d-width*v*(r+near)/(2d).
            axial = times_linear(p,layers.degree,scalar_t(0.5),scalar_t(0.5))
            axial = times_linear(axial,layers.degree+1,endpoint.mid+near,endpoint.half_width)
            axial = (rho-d)*p-(endpoint.width/(two*d))*axial
            result.xw += measure*integrate(axial,(rho-d)*value_at_near,
                                            near,endpoint.width,endpoint.rf,endpoint.moments,False)

            # y du = (2rho/(4rho*d))*r dr. Integrate centred even powers exactly.
            radial = times_linear(p,layers.degree,endpoint.mid,endpoint.half_width)
            transverse = zero
            for j in range((layers.degree+1)//2+1):
                transverse += radial[2*j]/scalar_t(2*j+1)
            result.yw += rho*norm*(endpoint.width/d)*transverse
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
def add_arc_interval(total: SurfaceValues, lower: SurfaceValues, upper: SurfaceValues,
                     reflection: scalar_t) -> SurfaceValues:
    total.angle += upper.angle-lower.angle
    total.length += upper.length-lower.length
    total.x += upper.x-lower.x
    total.y += reflection*(upper.y-lower.y)
    total.w += upper.w-lower.w
    total.xw += upper.xw-lower.xw
    total.yw += reflection*(upper.yw-lower.yw)
    total.cone_w += upper.cone_w-lower.cone_w
    return total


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
    if start >= zero and end <= pi:
        upper = surface_prefix(rho,d,end,kernel,include_cone)
        if start == zero:
            return upper
        lower = surface_prefix(rho,d,start,kernel,False)
        result.cone_gx = upper.cone_gx
        return add_arc_interval(result,lower,upper,scalar_t(1))

    full_angle = half_arc(rho,scalar_t(1),d)
    full = SurfaceValues()
    have_full = bool(False)
    for winding in range(2):
        shift = period*scalar_t(winding)
        lo = wp.max(-pi,start-shift)
        hi = wp.min(pi,end-shift)
        for side in range(2):
            reflection = scalar_t(1)
            lower_angle = wp.max(lo,zero)
            upper_angle = wp.min(hi,full_angle)
            if side == 1:
                reflection = -scalar_t(1)
                lower_angle = wp.max(-hi,zero)
                upper_angle = wp.min(-lo,full_angle)
            if upper_angle > lower_angle:
                lower = SurfaceValues()
                if lower_angle > zero:
                    lower = surface_prefix(rho,d,lower_angle,kernel,False)
                upper = full
                if upper_angle == full_angle:
                    if not have_full:
                        full = surface_prefix(rho,d,full_angle,kernel,include_cone)
                        have_full = True
                    upper = full
                else:
                    upper = surface_prefix(rho,d,upper_angle,kernel,False)
                result = add_arc_interval(result,lower,upper,reflection)
    if include_cone:
        if have_full:
            result.cone_gx = full.cone_gx
        else:
            result.cone_gx = complete_cone(rho,d)
    return result


@wp.func
def radial_line_k1(lower: scalar_t, upper: scalar_t, kernel: int) -> scalar_t:
    """K1 trace on one positive-radius ray, without normalization."""
    layers = kernel_layers(kernel)
    total = scalar_t(0)
    p = moments_t()
    for i in range(layers.count):
        radius = layers.radii[i]
        inner = scalar_t(0)
        if i+1 < layers.count:
            inner = layers.radii[i+1]
        p += radial_coefficients(radius,layers.degree,layers.coefficients[i])
        a = wp.max(lower,inner)
        b = wp.min(upper,radius)
        if b > a:
            # The innermost polynomial has W'(0) = 0 for every supported kernel.
            if inner > scalar_t(0):
                total -= p[1]*wp.log(b/a)
            difference = scalar_t(1)
            power = scalar_t(1)
            for n in range(2,layers.degree+1):
                total -= scalar_t(n)*p[n]*(b-a)*difference/scalar_t(n-1)
                power *= a
                difference = b*difference+power
    return total


@wp.func
def cutoff_endpoint_difference(rho: scalar_t, d: scalar_t, normal: vec2,
                               height: scalar_t, solid_chord: scalar_t,
                               lo: scalar_t, hi: scalar_t, kernel: int) -> scalar_t:
    """W at the two clipped endpoints, differenced before losing a small radius gap."""
    zero = scalar_t(0)
    two = scalar_t(2)
    nx = normal[0]
    ny = normal[1]
    radial_shift = d*(two*height*nx+d*(nx*nx-ny*ny))
    split = two*d*ny*solid_chord
    r0 = wp.sqrt(height*height+lo*lo)
    r1 = wp.sqrt(height*height+hi*hi)
    layers = kernel_layers(kernel)
    total = zero
    for i in range(layers.count):
        radius = layers.radii[i]
        # For either original disc chord endpoint,
        # radius²-r_end²=(radius²-rho²)+radial_shift +/- split.
        # The positive part also performs the kernel-radius clipping.
        gap = (radius-rho)*(radius+rho)+radial_shift
        u0 = wp.max(zero,(gap+split)/(radius+r0))
        u1 = wp.max(zero,(gap-split)/(radius+r1))
        delta = u0-u1
        if u0 > zero and u1 > zero:
            delta = two*split/(r0+r1)
        largest = wp.max(u0,u1)
        smallest = wp.min(u0,u1)
        power = scalar_t(1)
        difference = scalar_t(1)
        weight = zero
        for k in range(1,layers.degree+1):
            weight += layers.coefficients[i,k]*difference
            power *= smallest
            difference = largest*difference+power
        total += delta*weight
    return total


@wp.func
def cutoff_trace(rho: scalar_t, d: scalar_t, normal: vec2, height: scalar_t,
                 kernel: int) -> CutoffValues:
    """Trace on a unit-normal line normal dot y = height, inside disc and support."""
    result = CutoffValues()
    zero = scalar_t(0)
    one = scalar_t(1)
    tangent = vec2(-normal[1],normal[0])
    distance = wp.abs(height)
    solid_distance = wp.abs(height+d*normal[0])
    if distance >= one or solid_distance >= rho:
        return result
    chord = wp.sqrt((one-distance)*(one+distance))
    solid_chord = wp.sqrt((rho-solid_distance)*(rho+solid_distance))
    centre = -d*tangent[0]
    lower = wp.max(-chord,centre-solid_chord)
    upper = wp.min(chord,centre+solid_chord)
    if lower >= upper:
        return result

    norm = eval_C_d(2,kernel)
    result.length = upper-lower
    result.w = norm*kernel_interval(height*height,lower,upper,kernel)
    tangent_w = norm*tangent_kernel_trace(height,lower,upper,kernel)
    result.yw = height*result.w*normal+tangent_w*tangent
    if height != zero:
        result.k1 = -norm*laplacian_flux(height,lower,upper,kernel)/height
    else:
        result.k1 = norm*(radial_line_k1(wp.max(zero,lower),upper,kernel)
                          +radial_line_k1(wp.max(zero,-upper),-lower,kernel))
    result.tangent_k1 = norm*cutoff_endpoint_difference(rho,d,normal,height,solid_chord,lower,upper,kernel)
    result.yk1 = height*result.k1*normal+result.tangent_k1*tangent
    return result


@wp.kernel(enable_backward=False)
def measure_surface(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    rho = chart[i,0]
    d = chart[i,1]
    kernel = int(chart[i,2])
    normal = vec2(scalar_t(3)/scalar_t(5),scalar_t(4)/scalar_t(5))
    surface = surface_arc(rho,d,scalar_t(0),scalar_t(wp.pi)/scalar_t(2),kernel,True)
    area, half_area = lens_areas(rho,d,normal)
    line = cutoff_trace(rho,d,normal,scalar_t(1)/scalar_t(8),kernel)
    out[i,0] = surface.angle
    out[i,1] = surface.length
    out[i,2] = surface.x
    out[i,3] = surface.y
    out[i,4] = surface.w
    out[i,5] = surface.xw
    out[i,6] = surface.yw
    out[i,7] = surface.cone_w
    out[i,8] = surface.cone_gx
    out[i,9] = scalar_t(0)
    out[i,10] = area
    out[i,11] = half_area
    out[i,12] = line.length
    out[i,13] = line.w
    out[i,14] = line.yw[0]
    out[i,15] = line.yw[1]
    out[i,16] = line.k1
    out[i,17] = line.yk1[0]
    out[i,18] = line.yk1[1]
    out[i,19] = line.tangent_k1
