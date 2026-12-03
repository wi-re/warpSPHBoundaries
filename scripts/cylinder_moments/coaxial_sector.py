"""Angular sectors and axis-aligned rigid approach gates on a capped cylinder."""
import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.edges.spatial_moments import clipped_line, line_monomial
from warpSPHBoundaries.fluxbridge.math.elementary import log1p
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t

from cylinder_moments.coaxial import (
    CONE, CONE_GRADIENT, K1, LAPLACIAN, VOLUME, WRR, Tail,
    _kernel_polynomial, _power_integral, _shift_radial, _trace,
    coefficients_t, coaxial_moment, coaxial_radial_moment,
)


@wp.func
def _bernstein_factor(poly: coefficients_t, degree: int, lo: scalar_t, hi: scalar_t,
                      constant: scalar_t):
    n = scalar_t(degree+1)
    poly[degree+1] = hi*poly[degree]+constant
    for k in range(degree,0,-1):
        t = scalar_t(k)/n
        poly[k] = (scalar_t(1)-t)*lo*poly[k]+t*hi*poly[k-1]+constant
    poly[0] = lo*poly[0]+constant
    return poly


@wp.func
def _radial_integral(poly: coefficients_t, degree: int, knot: scalar_t,
                     power: int, lo: scalar_t, hi: scalar_t):
    if hi <= lo:
        return scalar_t(0)
    shifted,n,poles = _shift_radial(poly,degree,knot,wp.min(power,0))
    value = scalar_t(0)
    if n >= 0:
        bernstein = coefficients_t()
        bernstein[0] = shifted[n]
        for step in range(n):
            bernstein = _bernstein_factor(bernstein,step,knot-lo,knot-hi,shifted[n-1-step])
        for step in range(power):
            bernstein = _bernstein_factor(bernstein,n,lo,hi,scalar_t(0))
            n += 1
        for j in range(n+1):
            value += bernstein[j]
        value *= (hi-lo)/scalar_t(n+1)
    if poles[1] != scalar_t(0):
        value += poles[1]*log1p((hi-lo)/lo)
    if poles[2] != scalar_t(0) or poles[3] != scalar_t(0):
        inverse = ((hi-lo)/hi)/lo
        value += inverse*(poles[2]+scalar_t(0.5)*(scalar_t(1)/hi+scalar_t(1)/lo)*poles[3])
    return value


@wp.func
def _line_part(poly: coefficients_t, degree: int, knot: scalar_t,
                   power: int, offset: scalar_t, lo: scalar_t, hi: scalar_t, axial: int):
    if hi <= lo:
        return scalar_t(0)
    z_lo = wp.sqrt(wp.max(scalar_t(0),(lo-offset)*(lo+offset)))
    z_hi = wp.sqrt(wp.max(scalar_t(0),(hi-offset)*(hi+offset)))
    shifted,n,poles = _shift_radial(poly,degree,knot,power)
    trace = Tail()
    trace.poly = shifted
    trace.degree = n
    value = scalar_t(0)
    if n >= 0:
        value = _trace(trace,offset,z_lo,z_hi,knot,axial)
    if poles[1] != scalar_t(0) or poles[2] != scalar_t(0) or poles[3] != scalar_t(0):
        if offset == scalar_t(0):
            for order in range(1,4):
                if poles[order] != scalar_t(0):
                    value += poles[order]*_power_integral(z_lo,z_hi,axial-order)
        else:
            line = clipped_line(offset,z_lo,z_hi,knot)
            for order in range(1,4):
                if poles[order] != scalar_t(0):
                    value += poles[order]*line_monomial(line,axial,-order)
    return value


@wp.func
def _line_integral(poly: coefficients_t, degree: int, knot: scalar_t,
                   power: int, offset: scalar_t, lo: scalar_t, hi: scalar_t, axial: int):
    if power <= 1:
        return _line_part(poly,degree,knot,power,offset,lo,hi,axial)
    # Keep even radial factors in the positive basis r²=d²+z².
    pairs = power//2
    remaining = power % 2
    if offset == scalar_t(0):
        return _line_part(poly,degree,knot,remaining,offset,lo,hi,axial+2*pairs)
    value = scalar_t(0)
    factor = scalar_t(1)
    for j in range(pairs+1):
        weight = factor*wp.pow(offset,scalar_t(2*(pairs-j)))
        value += weight*_line_part(poly,degree,knot,remaining,offset,lo,hi,axial+2*j)
        factor *= scalar_t(pairs-j)/scalar_t(j+1)
    return value


@wp.func
def _regular_primitive(poly: coefficients_t, degree: int, knot: scalar_t, power: int):
    # The radial primitive is r^(power+1) times this deficit polynomial.
    # It avoids a translation by high powers of the knot before division.
    result = coefficients_t()
    value = scalar_t(0)
    for i in range(degree,-1,-1):
        value = (poly[i]+knot*scalar_t(i+1)*value)/scalar_t(power+i+1)
        result[i] = value
    return result


@wp.func
def _poly_value(poly: coefficients_t, degree: int, u: scalar_t):
    value = scalar_t(0)
    for i in range(degree,-1,-1):
        value = u*value+poly[i]
    return value


@wp.func
def _angle_term(poly: coefficients_t, degree: int, knot: scalar_t, power: int,
                offset: scalar_t, lo: scalar_t, hi: scalar_t, side: bool):
    primitive = _regular_primitive(poly,degree,knot,power)
    z0 = wp.sqrt(wp.max(scalar_t(0),(lo-offset)*(lo+offset)))
    z1 = wp.sqrt(wp.max(scalar_t(0),(hi-offset)*(hi+offset)))
    left, right = wp.atan2(offset,z0), wp.atan2(offset,z1)
    direction = scalar_t(-1)
    if side:
        left, right = wp.atan2(z0,offset), wp.atan2(z1,offset)
        direction = scalar_t(1)
    boundary = (wp.pow(hi,scalar_t(power+1))*_poly_value(primitive,degree,knot-hi)*right
                -wp.pow(lo,scalar_t(power+1))*_poly_value(primitive,degree,knot-lo)*left)
    return boundary-direction*offset*_line_integral(primitive,degree,knot,power-1,offset,lo,hi,0)


@wp.func
def _angular_end(poly: coefficients_t, degree: int, knot: scalar_t, shift: int,
                 transverse: int, axial: int, offset: scalar_t,
                 lo: scalar_t, hi: scalar_t, side: bool, pole: bool):
    """Radially integrate the angular primitive at a cap, rim or pole."""
    zero = scalar_t(0)
    if hi <= lo:
        return zero
    power = transverse+axial+2+shift
    if pole:
        if axial % 2 == 1:
            return zero
        factor = scalar_t(wp.pi)/scalar_t(4)
        if transverse == 3:
            factor *= scalar_t(0.75)
        elif axial == 2:
            factor *= scalar_t(0.25)
        return factor*_radial_integral(poly,degree,knot,power,lo,hi)

    if axial % 2 == 1:
        # Primitive in mu for k=1 is -(1-mu²)^(D/2+1)/(D+2).
        # For k=3 the second term restores the extra (1-(1-mu²)).
        order = transverse+2
        first = zero
        if side:
            first = wp.pow(offset,scalar_t(order))*_radial_integral(poly,degree,knot,power-order,lo,hi)
        else:
            first = _line_integral(poly,degree,knot,power-order-1,offset,lo,hi,order+1)
        value = -first/scalar_t(order)
        if axial == 3:
            second = zero
            if side:
                second = wp.pow(offset,scalar_t(order+2))*_radial_integral(poly,degree,knot,power-order-2,lo,hi)
            else:
                second = _line_integral(poly,degree,knot,power-order-3,offset,lo,hi,order+3)
            value += second/scalar_t(order+2)
        return value

    if offset == zero:
        return zero  # every even axial primitive is anchored at mu=0
    angle = _angle_term(poly,degree,knot,power,offset,lo,hi,side)
    first = offset*_line_integral(poly,degree,knot,power-3,offset,lo,hi,2)
    if transverse == 1 and axial == 0:
        return (angle+first)/scalar_t(2)
    second = offset*offset*offset*_line_integral(poly,degree,knot,power-5,offset,lo,hi,2)
    if transverse == 3:
        if side:
            return (scalar_t(3)*angle+scalar_t(3)*first+scalar_t(2)*second)/scalar_t(8)
        return (scalar_t(3)*angle+scalar_t(5)*first-scalar_t(2)*second)/scalar_t(8)
    if side:
        return (angle+first-scalar_t(2)*second)/scalar_t(8)
    return (angle-first+scalar_t(2)*second)/scalar_t(8)


@wp.func
def _odd_half(poly: coefficients_t, degree: int, knot: scalar_t, shift: int,
              transverse: int, axial: int, radius: scalar_t, lower: scalar_t, upper: scalar_t):
    zero = scalar_t(0)
    if upper <= lower or lower >= knot:
        return zero
    last = wp.min(knot,wp.sqrt(radius*radius+upper*upper))
    top = wp.min(upper,last)
    bottom = wp.min(last,wp.sqrt(radius*radius+lower*lower))
    total = _angular_end(poly,degree,knot,shift,transverse,axial,zero,lower,top,False,True)
    total += _angular_end(poly,degree,knot,shift,transverse,axial,upper,top,last,False,False)
    total -= _angular_end(poly,degree,knot,shift,transverse,axial,lower,lower,bottom,False,False)
    total -= _angular_end(poly,degree,knot,shift,transverse,axial,radius,bottom,last,True,False)
    return total


@wp.func
def _odd_layer(coeff: moments_t, degree: int, knot: scalar_t, family: int,
               transverse: int, axial: int, radius: scalar_t, lower: scalar_t, upper: scalar_t):
    poly,n,shift = _kernel_polynomial(coeff,degree,family)
    zero = scalar_t(0)
    positive = _odd_half(poly,n,knot,shift,transverse,axial,radius,wp.max(zero,lower),wp.max(zero,upper))
    negative = _odd_half(poly,n,knot,shift,transverse,axial,radius,wp.max(zero,-upper),wp.max(zero,-lower))
    return positive+scalar_t(1-2*(axial % 2))*negative


@wp.func
def odd_coaxial_radial_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                             kernel: int, transverse: int, axial: int, family: int):
    """Odd transverse radial power per unit azimuth, for total degree at most four."""
    zero = scalar_t(0)
    if radius <= zero or upper <= lower:
        return zero
    if family >= VOLUME:
        coeff = moments_t()
        coeff[0] = scalar_t(1)
        degree = int(0)
        if family == CONE:
            coeff[0] = zero
            coeff[1] = scalar_t(1)
            degree = 1
        value = _odd_layer(coeff,degree,scalar_t(1),family,transverse,axial,radius,lower,upper)
        if family != VOLUME:
            value *= scalar_t(3)/scalar_t(wp.pi)
        return value

    layers = kernel_layers(kernel)
    total = zero
    for layer in range(layers.count):
        knot, coeff = layers.radii[layer], layers.coefficients[layer]
        selected = family
        if family == LAPLACIAN:
            selected = WRR
        total += _odd_layer(coeff,layers.degree,knot,selected,transverse,axial,radius,lower,upper)
        if family == LAPLACIAN:
            total -= scalar_t(2)*_odd_layer(coeff,layers.degree,knot,K1,transverse,axial,radius,lower,upper)
    return eval_C_d(3,kernel)*total


@wp.func
def _azimuth(i: int, j: int, sa: scalar_t, ca: scalar_t, sb: scalar_t, cb: scalar_t,
             width: scalar_t):
    """Integral of cos(phi)^i sin(phi)^j, for total degree at most four."""
    zero = scalar_t(0)
    value = zero
    if i % 2 == 1:
        factor = scalar_t(1)
        for n in range(i//2+1):
            power = j+2*n+1
            value += factor*(wp.pow(sb,scalar_t(power))-wp.pow(sa,scalar_t(power)))/scalar_t(power)
            factor *= -scalar_t(i//2-n)/scalar_t(n+1)
        return value
    if j % 2 == 1:
        factor = scalar_t(1)
        for n in range(j//2+1):
            power = i+2*n+1
            value += factor*(wp.pow(ca,scalar_t(power))-wp.pow(cb,scalar_t(power)))/scalar_t(power)
            factor *= -scalar_t(j//2-n)/scalar_t(n+1)
        return value
    if i+j == 0:
        return width
    sine2 = scalar_t(2)*(sb*cb-sa*ca)
    orientation = scalar_t(1-2*int(j > 0))
    if i+j == 2:
        return width/scalar_t(2)+orientation*sine2/scalar_t(4)
    sine4 = scalar_t(4)*(sb*cb*(cb*cb-sb*sb)-sa*ca*(ca*ca-sa*sa))
    if i == 2:
        return width/scalar_t(8)-sine4/scalar_t(32)
    return scalar_t(3)*width/scalar_t(8)+orientation*sine2/scalar_t(4)+sine4/scalar_t(32)


@wp.func
def coaxial_sector_moment(radius: scalar_t, lower: scalar_t, upper: scalar_t, kernel: int,
                          i: int, j: int, k: int, family: int, start: scalar_t, stop: scalar_t):
    """One unit-support moment in the oriented azimuth interval [start, stop]."""
    if stop <= start:
        return scalar_t(0)
    weight = _azimuth(i,j,wp.sin(start),wp.cos(start),wp.sin(stop),wp.cos(stop),stop-start)
    if weight == scalar_t(0):
        return scalar_t(0)
    if (i+j) % 2 == 0:
        return weight*coaxial_radial_moment(radius,lower,upper,kernel,i+j,k,family)
    return weight*odd_coaxial_radial_moment(radius,lower,upper,kernel,i+j,k,family)


@wp.func
def coaxial_transverse_approach(radius: scalar_t, lower: scalar_t, upper: scalar_t,
                                kernel: int, i: int, j: int, k: int, family: int,
                                b_x: scalar_t, b_y: scalar_t):
    """Rigidity gate b_x X+b_y Y>0 on a coaxial cylinder."""
    scale = wp.max(wp.abs(b_x),wp.abs(b_y))
    if scale == scalar_t(0):
        return scalar_t(0)
    if (i+j) % 2 == 0:
        return scalar_t(0.5)*coaxial_moment(radius,lower,upper,kernel,i,j,k,family)
    nx, ny = b_x/scale, b_y/scale
    length = wp.sqrt(nx*nx+ny*ny)
    sine, cosine = nx/length, ny/length
    weight = _azimuth(i,j,-sine,cosine,sine,-cosine,scalar_t(wp.pi))
    if weight == scalar_t(0):
        return scalar_t(0)
    return weight*odd_coaxial_radial_moment(radius,lower,upper,kernel,i+j,k,family)
