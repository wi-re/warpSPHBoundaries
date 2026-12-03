"""Support-ball volume and axial cone coverage of an offset finite solid cylinder."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from cylinder_moments.cap_trace import _cap_geometry, _cap_layer
from cylinder_moments.capped_surface import cap_geometry
from disc_moments.power_coefficients import carlson_coefficients
from warpSPHBoundaries.fluxbridge.math.elliptic import carlson_rj_cap

_cone_tail = wp.types.vector(length=4, dtype=scalar_t)


@wp.func
def _sphere_slab(lo: scalar_t, hi: scalar_t):
    # Integral of pi*(1-z²); expand about the upper endpoint to preserve a thin polar cap.
    width = hi-lo
    return scalar_t(wp.pi)*width*((scalar_t(1)-hi)*(scalar_t(1)+hi)
                                 + width*(hi-width/scalar_t(3)))


@wp.func
def _lens_primitive(R: scalar_t, d: scalar_t, z: scalar_t, low: scalar_t, high: scalar_t,
                    lower_z: scalar_t, upper_z: scalar_t):
    """Primitive of horizontal lens area restricted to a single partial-overlap band."""
    zero, one = scalar_t(0), scalar_t(1)
    e = wp.max(zero, low)
    f = wp.min(zero, low)
    gap, far = R-d, R+d
    B = gap*far
    width = wp.min(high,scalar_t(4)*R*d)
    # The factors are exact at the geometric endpoints, even when their squares round differently.
    above = wp.max(zero,(z-lower_z)*(z+lower_z))
    below = wp.max(zero,(upper_z-z)*(upper_z+z))
    if z == lower_z:
        below = width
    if z == upper_z:
        above = width
    # dTheta/dz = z*(p+B)/(p*sqrt(D)), p=1-z².
    p = gap*gap+below
    area, unused = cap_geometry(R,d,z)
    chord = wp.sqrt(below)*wp.sqrt(above-f)
    theta = wp.atan2(chord,p-B)
    if z == upper_z:
        theta = zero
        if gap > zero:
            theta = scalar_t(wp.pi)
        elif gap == zero:
            theta = scalar_t(wp.pi)*scalar_t(.5)
    J = zero
    if low == zero:
        t = wp.sqrt(below)
        # Coalescing square-root endpoints. This primitive uses an arbitrary upper constant.
        J = -t*(high-t*t/scalar_t(3))
        if gap != zero:
            J += B*t - wp.sign(gap)*far*wp.atan2(t,wp.abs(gap))
    elif above > zero:
        sine = wp.sqrt(above/width)
        radius = wp.sqrt(e-f+above)
        ratio = (e-f)/(radius*radius)
        x = ratio*(below/width)
        # Coefficients integrate 1,v,v² with v=(z²-e)/(endpoint²-e).
        moments = carlson_coefficients(x,one,ratio,0,2)
        prefactor = sine/radius
        j0 = prefactor*moments[0]
        v1 = prefactor*scalar_t(2)*moments[1]
        v2 = prefactor*(scalar_t(8)/scalar_t(3))*moments[2]
        j1 = e*j0+above*v1
        J = e*e*j0+scalar_t(2)*e*above*v1+above*above*v2
        if B != zero:
            # 1/(1-z²) has normalized Carlson pole x <= pole <= ratio <= 1.
            base = one-e
            if low > zero:
                base = far*far
            pole = ratio*(p/base)
            rj = carlson_rj_cap(x,ratio,pole)
            # z⁴/(1-z²) = 1/(1-z²)-1-z². Combine the RF coefficients before subtraction.
            J += B*((e/base)*j0-j1+prefactor*(ratio*above/base)*(rj/(scalar_t(3)*base)))
    return z*area + (scalar_t(2)/scalar_t(3))*(z*z*z*theta-J)


@wp.func
def _positive_slab(R: scalar_t, d: scalar_t, start: scalar_t, end: scalar_t):
    zero, one = scalar_t(0), scalar_t(1)
    lo, hi = wp.clamp(start,zero,one), wp.clamp(end,zero,one)
    if hi <= lo or R <= zero or d-R >= one:
        return zero
    if R-d >= one:
        return _sphere_slab(lo,hi)
    low = (one-(R+d))*(one+(R+d))
    high = (one-wp.abs(R-d))*(one+wp.abs(R-d))
    lower_z = wp.sqrt(wp.max(zero,low))
    upper_z = wp.sqrt(wp.max(zero,high))
    total = scalar_t(wp.pi)*R*R*wp.max(zero,wp.min(hi,lower_z)-lo)
    if hi > upper_z and R >= d:
        total += _sphere_slab(wp.max(lo,upper_z),hi)
    l, u = wp.max(lo,lower_z), wp.min(hi,upper_z)
    if u > l and d > zero:
        total += (_lens_primitive(R,d,u,low,high,lower_z,upper_z)
                  -_lens_primitive(R,d,l,low,high,lower_z,upper_z))
    return total


@wp.func
def capped_support_volume(radius: scalar_t, distance: scalar_t, lower: scalar_t, upper: scalar_t):
    """Unit-support intersection volume; multiply by h³ for physical volume."""
    return (_positive_slab(radius,distance,lower,upper)
            +_positive_slab(radius,distance,-upper,-lower))


@wp.func
def _cone_prefix(R: scalar_t, d: scalar_t, z: scalar_t, cosine: scalar_t):
    if z <= scalar_t(0) or R <= scalar_t(0):
        return scalar_t(0)
    k = (z/cosine)*wp.sqrt((scalar_t(1)-cosine)*(scalar_t(1)+cosine))
    if k == scalar_t(0):
        return scalar_t(0)
    # Direct radial profile z*(1-s/k)_+. Its compact potential tail has degree three.
    coeff = _cone_tail()
    coeff[2] = scalar_t(.5)*z
    coeff[3] = -(z/k)/scalar_t(3)
    delta,gap,far_xy,near,far = _cap_geometry(R,d,scalar_t(0))
    value, rf, moments, pole, whole = _cap_layer(
        R,d,scalar_t(0),delta,gap,far_xy,near,far,k,3,coeff,
        scalar_t(0),_cone_tail(),scalar_t(0),False)
    return value


@wp.func
def _positive_cone(R: scalar_t, d: scalar_t, lower: scalar_t, upper: scalar_t, mu: scalar_t):
    if mu >= scalar_t(1) or upper <= lower:
        return scalar_t(0)
    if mu == scalar_t(0):
        return _positive_slab(R,d,lower,upper)
    lo = wp.clamp(lower,scalar_t(0),mu)
    hi = wp.clamp(upper,scalar_t(0),mu)
    total = scalar_t(0)
    if hi > lo:
        total = _cone_prefix(R,d,hi,mu)-_cone_prefix(R,d,lo,mu)
    return total+_positive_slab(R,d,wp.max(lower,mu),upper)


@wp.func
def capped_axial_cone_volume(R: scalar_t, d: scalar_t, lower: scalar_t, upper: scalar_t, cosine: scalar_t):
    """Volume satisfying z >= cosine*r for a circular cone about +z, -1 <= cosine <= 1."""
    if cosine < scalar_t(0):
        return capped_support_volume(R,d,lower,upper)-_positive_cone(R,d,-upper,-lower,-cosine)
    return _positive_cone(R,d,lower,upper,cosine)
