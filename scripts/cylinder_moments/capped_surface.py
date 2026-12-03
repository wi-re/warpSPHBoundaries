"""Support-clipped finite-cylinder surface moments in query coordinates."""

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import cap_trace
from cylinder_moments.capped_bulk import cap_mass_first_transverse
from cylinder_moments.surface import side_area, side_margin, side_normal
from disc_moments.power_coefficients import carlson_coefficients
from warpSPHBoundaries.fluxbridge.math.elliptic import carlson_rf_rd


@wp.func
def _segment(radius: scalar_t, sine: scalar_t, cosine: scalar_t):
    """Circular-segment area with half-angle in [0, π]."""
    unused,rd = carlson_rf_rd(cosine*cosine,scalar_t(1))
    chord = radius*sine
    minor = scalar_t(2)*chord*chord*sine*(rd/scalar_t(3))
    if cosine < scalar_t(0):
        return scalar_t(wp.pi)*radius*radius-minor
    return minor


@wp.func
def cap_geometry(radius: scalar_t, distance: scalar_t, height: scalar_t):
    """Area and first transverse moment along the direction to the axis."""
    zero, one = scalar_t(0), scalar_t(1)
    c = wp.abs(height)
    if c >= one or radius <= zero:
        return zero, zero
    footprint = wp.sqrt((one-c)*(one+c))
    gap = radius-distance
    outer = radius+distance
    if gap >= footprint:
        return scalar_t(wp.pi)*footprint*footprint, zero
    if gap <= -footprint:
        return zero, zero
    if outer <= footprint:
        area = scalar_t(wp.pi)*radius*radius
        return area, distance*area
    chord = wp.sqrt((footprint-wp.abs(gap))*(footprint+wp.abs(gap))) * wp.sqrt(
        (outer-footprint)*(outer+footprint))
    support_projection = footprint*footprint-gap*outer
    body_projection = scalar_t(2)*distance*distance-support_projection
    support_scale = scalar_t(2)*distance*footprint
    body_scale = scalar_t(2)*distance*radius
    support = _segment(footprint,chord/support_scale,support_projection/support_scale)
    body = _segment(radius,chord/body_scale,body_projection/body_scale)
    return support+body, distance*body


@wp.func
def _side_endpoint(height: scalar_t, height2: scalar_t, span: scalar_t,
                   kind: int) -> tuple[scalar_t, scalar_t, scalar_t, scalar_t, scalar_t, scalar_t]:
    """Half-angle, elementary sin²/sin⁴ moments, and three square-root moments."""
    zero, one = scalar_t(0), scalar_t(1)
    available = height2-height*height
    if available <= zero:
        return zero,zero,zero,zero,zero,zero
    chart_span = wp.min(height2,span)
    s2 = wp.min(one,available/chart_span)
    c2 = wp.max(zero,(chart_span-height2+height*height)/chart_span)
    sine = wp.sqrt(s2)
    mapping = wp.sqrt(chart_span/span)
    physical_sine = mapping*sine
    physical_cosine = wp.sqrt(wp.max(zero,(span-height2+height*height)/span))
    angle = wp.atan2(physical_sine,physical_cosine)
    simple = zero
    square = zero
    if kind == 4:
        p2 = physical_sine*physical_sine
        elementary = carlson_coefficients(physical_cosine*physical_cosine,one,one,0,2)
        simple = scalar_t(2)*physical_sine*p2*elementary[1]
        square = (scalar_t(8)/scalar_t(3))*physical_sine*p2*p2*elementary[2]
    elif kind != 0:
        simple = scalar_t(0.5)*_segment(one,physical_sine,physical_cosine)
    if kind == 3:
        return angle,simple,square,zero,zero,zero
    if span == height2:
        return angle,simple,square,sine,sine*s2/scalar_t(3),sine*s2*s2/scalar_t(5)
    parameter = chart_span/wp.max(height2,span)
    complement = (wp.max(height2,span)-chart_span)/wp.max(height2,span)
    radial = complement+parameter*c2
    degree = int(1)
    if kind != 0:
        degree = int(2)
    if kind == 4:
        degree = int(3)
    seeds = carlson_coefficients(c2,radial,one,0,degree)
    j0 = sine*seeds[0]
    j1 = scalar_t(2)*sine*s2*seeds[1]
    j2 = scalar_t(8)*sine*s2*s2*(seeds[2]/scalar_t(3))
    j3 = (scalar_t(16)/scalar_t(5))*sine*s2*s2*s2*seeds[3]
    if span < height2:
        return angle,simple,square,j0-parameter*j1,j1-parameter*j2,j2-parameter*j3
    return angle,simple,square,mapping*(j0-j1),mapping*parameter*(j1-j2),mapping*parameter*parameter*(j2-j3)


@wp.func
def _side_positive(radius: scalar_t, distance: scalar_t, lo: scalar_t, hi: scalar_t,
                   height2: scalar_t, span: scalar_t, kind: int):
    zero, one = scalar_t(0), scalar_t(1)
    height = wp.sqrt(height2)
    if hi <= lo or lo >= height:
        return zero
    if span == zero or hi*hi <= height2-span:
        # Both heights lie in the full-ring band. The angular normal
        # and the transverse first moment about the axis cancel exactly.
        top = wp.min(hi,height)
        area = scalar_t(2)*scalar_t(wp.pi)*radius*(top-lo)
        if kind == 0:
            return area
        if kind == 3:
            return scalar_t(0.5)*(top+lo)*area
        return distance*area if kind == 2 else zero
    start, elementary_start, unused_square_start, root_start, mixed_start, unused_root_start = _side_endpoint(hi,height2,span,kind)
    end, elementary_end, unused_square_end, root_end, mixed_end, unused_root_end = _side_endpoint(lo,height2,span,kind)
    scale = scalar_t(4)*radius
    angular = end-start
    elementary = elementary_end-elementary_start
    capped = hi-lo
    if kind == 3:
        slab = capped*(hi+lo)*start
        curved = (height2-lo*lo)*angular-span*elementary
        return scalar_t(0.5)*scale*(slab+curved)
    a = capped*start+height*(root_end-root_start)-lo*angular
    if kind == 0:
        return scale*a
    sine2 = capped*elementary_start+height*(mixed_end-mixed_start)-lo*elementary
    if kind == 1:
        return scale*(scalar_t(2)*sine2-a)
    return scale*(scalar_t(2)*radius*sine2+(distance-radius)*a)


@wp.func
def capped_side(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t, kind: int):
    """Return area (0), normal x (1), first x (2), or first z (3)."""
    zero, one = scalar_t(0), scalar_t(1)
    margin = side_margin(radius,distance)
    if radius <= zero or margin <= zero or upper <= lower or lower >= one or upper <= -one:
        return zero
    height2 = margin*(one+wp.abs(distance-radius))
    height = wp.sqrt(height2)
    if lower <= -height and upper >= height:
        if kind == 0:
            return side_area(radius,distance)
        if kind == 1:
            return -side_normal(radius,distance)
        if kind == 3:
            return zero
    span = scalar_t(4)*radius*distance
    positive = _side_positive(radius,distance,wp.max(lower,zero),wp.min(upper,one),height2,span,kind)
    negative = _side_positive(radius,distance,wp.max(-upper,zero),wp.min(-lower,one),height2,span,kind)
    return positive-negative if kind == 3 else positive+negative


@wp.func
def capped_cap(radius: scalar_t, distance: scalar_t, height: scalar_t, kernel: int, kind: int):
    """Return area (0), first x (1), first z (2), W (3), x W (4), or z W (5)."""
    if kind < 3:
        area,x = cap_geometry(radius,distance,height)
        if kind == 0:
            return area
        if kind == 1:
            return x
        return height*area
    if kind == 4:
        return cap_mass_first_transverse(radius,distance,height,kernel)
    trace = cap_trace(radius,distance,height,kernel)
    return trace if kind == 3 else height*trace


@wp.func
def cap_normal_z(radius: scalar_t, distance: scalar_t, height: scalar_t, outward: scalar_t):
    """Integral of the axial unit normal, with orientation supplied by the cap."""
    area,x = cap_geometry(radius,distance,height)
    return outward*area


@wp.func
def _side_stress_positive(radius: scalar_t, distance: scalar_t, lo: scalar_t, hi: scalar_t,
                          height2: scalar_t, span: scalar_t):
    zero = scalar_t(0)
    height = wp.sqrt(height2)
    if hi <= lo or lo >= height:
        return zero,zero,zero
    if span == zero or hi*hi <= height2-span:
        diagonal = scalar_t(wp.pi)*radius*radius*(wp.min(hi,height)-lo)
        return diagonal,diagonal,zero
    t_hi,p_hi,q_hi,j_hi,k_hi,m_hi = _side_endpoint(hi,height2,span,4)
    t_lo,p_lo,q_lo,j_lo,k_lo,m_lo = _side_endpoint(lo,height2,span,4)
    dt, dp, dq = t_lo-t_hi, p_lo-p_hi, q_lo-q_hi
    slab = hi-lo
    a = slab*t_hi+height*(j_lo-j_hi)-lo*dt
    p = slab*p_hi+height*(k_lo-k_hi)-lo*dp
    q = slab*q_hi+height*(m_lo-m_hi)-lo*dq
    twice = scalar_t(2)
    scale = scalar_t(4)*radius
    normal = twice*p-a
    xx = scale*((distance-radius)*normal+twice*radius*(twice*q-p))
    yy = scale*(scalar_t(4)*radius*(p-q))
    # The axial first moment uses z²/2 at the slab and sphere endpoints.
    zx = scale*scalar_t(0.5)*(slab*(hi+lo)*(twice*p_hi-t_hi)
                             +(height2-lo*lo)*(twice*dp-dt)-span*(twice*dq-dp))
    return xx,yy,zx


@wp.func
def capped_side_stress(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """Side lever-by-normal entries xx, yy and zx, with x towards the axis."""
    zero, one = scalar_t(0), scalar_t(1)
    margin = side_margin(radius,distance)
    if radius <= zero or margin <= zero or upper <= lower or lower >= one or upper <= -one:
        return zero,zero,zero
    height2 = margin*(one+wp.abs(distance-radius))
    span = scalar_t(4)*radius*distance
    px,py,pz = _side_stress_positive(radius,distance,wp.max(lower,zero),wp.min(upper,one),height2,span)
    nx,ny,nz = _side_stress_positive(radius,distance,wp.max(-upper,zero),wp.min(-lower,one),height2,span)
    return px+nx,py+ny,pz-nz


@wp.func
def capped_cap_stress(radius: scalar_t, distance: scalar_t, height: scalar_t, outward: scalar_t):
    """Cap lever-by-normal entries xz and zz, with orientation supplied by the cap."""
    area,x = cap_geometry(radius,distance,height)
    return outward*x,outward*height*area
