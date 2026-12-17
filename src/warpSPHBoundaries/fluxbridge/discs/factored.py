"""Factored disc fluxes at unit support. Centred Carlson moments for Wendland and spline profiles."""
from typing import Any

import warp as wp

from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.kernels.eval_kernel import eval_dkdq
from warpSPHCore.wp_type_config import scalar_t
from ..math.kernel_layers import KernelLayers, kernel_layers
from ..math.elliptic import (_DUPLICATION_LIMIT, _RELATIVE_SPREAD, _duplication_step,
                             carlson_rf_tail)

# The polynomial width follows from the kernel degree and angular weight.
poly = wp.types.vector(length=Any, dtype=scalar_t)
# R_C(1,1+e) keeps e^0..e^_RC_TERMS. The minimum duplication counts bound
# the omitted coefficients through power degree 15 and Chebyshev degree 42
# on the disc chart, together with the scalar spread test for R_F and R_J.
_RC_TERMS = 5
_POWER_STEPS = 6 if scalar_t == wp.float32 else 8
_CHEBYSHEV_STEPS = 11 if scalar_t == wp.float32 else 13
# Carlson's degree-five R_J tail as a polynomial in the series w = u - 1.
_tail_poly = wp.types.vector(length=6, dtype=scalar_t)
WIDTH = {"Wendland2": 8, "Wendland4": 11, "Wendland6": 14,
         "CubicSpline": 7, "QuarticSpline": 8, "QuinticSpline": 9, "B7": 10}


@wp.func
def product(a: poly, b: poly, degree: int):
    """Truncated series product with b at most the given degree."""
    c = type(a)()
    for i in range(wp.static(len(a))):
        for j in range(wp.max(0, i - degree), i + 1):
            c[i] += a[j] * b[i - j]
    return c


@wp.func
def product(a: poly, b: poly):
    return product(a, b, wp.static(len(b)) - 1)


@wp.func
def quotient(a: poly, b: poly):
    c = type(a)()
    inverse = scalar_t(1) / b[0]
    for i in range(wp.static(len(a))):
        value = a[i]
        for j in range(1,i+1):
            value -= b[j]*c[i-j]
        c[i] = value * inverse
    return c


@wp.func
def times_linear(a: poly, n: int, constant: scalar_t, slope: scalar_t):
    b = type(a)()
    b[0] = constant*a[0]
    for i in range(1,n+2):
        b[i] = constant*a[i]+slope*a[i-1]
    return b


@wp.func
def linear_root(slope: scalar_t, a: poly):
    """Coefficients of sqrt(1+slope*t) through the required polynomial degree."""
    value = type(a)()
    value[0] = scalar_t(1)
    for j in range(1,wp.static(len(a))):
        value[j] = value[j-1]*slope*scalar_t(3-2*j)/scalar_t(2*j)
    return value


@wp.func
def quadratic_root(slope: scalar_t, a: poly):
    """Coefficients of sqrt(1+slope*t+t^2), |slope| <= 2, through the required degree."""
    value = type(a)()
    value[0] = scalar_t(1)
    value[1] = scalar_t(.5)*slope
    for n in range(1,wp.static(len(a))-1):
        value[n+1] = (slope*(scalar_t(.5)-scalar_t(n))*value[n]+scalar_t(2-n)*value[n-1])/scalar_t(n+1)
    return value


@wp.func
def carlson_s_reflection(accum: poly, determinant: poly, power: scalar_t):
    # R = 2S + delta with delta (2S + delta) = power * determinant.
    correction = type(accum)()
    s0 = accum[0]
    d0 = power * determinant[0]
    sroot = wp.sqrt(s0 * s0 + d0)
    correction[0] = d0 / (sroot + s0)
    inverse = scalar_t(.5) / sroot
    for i in range(1, wp.static(len(accum))):
        value = power * determinant[i] - scalar_t(2) * accum[i] * correction[0]
        for j in range(1, i):
            value -= correction[j] * (scalar_t(2) * accum[i - j] + correction[i - j])
        correction[i] = value * inverse
    return scalar_t(2) * accum + correction


@wp.func
def carlson_s_update(reflected: poly, determinant: poly, fraction: poly, power: scalar_t,
                     unit: poly, determinant_degree: int):
    return scalar_t(.5) * quotient(reflected - power * product(fraction, determinant, determinant_degree),
                                   unit + product(fraction, reflected))


@wp.func
def carlson_denominator(sp: scalar_t, sx: scalar_t, sy: scalar_t, sz: scalar_t,
                        pole_shift: scalar_t, root_plus: poly, chebyshev: bool):
    # The three root mixtures give V (a V^2 + c U^2) + U (b V^2 + d U^2),
    # with pole root V and plus root U. Both squares have degree at most two.
    px = sp / (sp + sx)
    py = sp / (sp + sy)
    pz = sp / (sp + sz)
    ox = sx / (sp + sx)
    oy = sy / (sp + sy)
    oz = sz / (sp + sz)
    all_pole = px * py * pz
    two_pole = px * py * oz + px * oy * pz + ox * py * pz
    one_pole = px * oy * oz + ox * py * oz + ox * oy * pz
    all_ordinary = ox * oy * oz

    pole_slope = scalar_t(1) - pole_shift
    plus_slope = scalar_t(1)
    quadratic = scalar_t(0)
    pole_root = linear_root(pole_slope, root_plus)
    if chebyshev:
        pole_slope *= scalar_t(2)
        plus_slope = scalar_t(2)
        quadratic = scalar_t(1)
        pole_root = quadratic_root(pole_slope, root_plus)

    constant_pole = all_pole + one_pole
    constant_plus = two_pole + all_ordinary
    linear_pole = all_pole * pole_slope + one_pole * plus_slope
    linear_plus = two_pole * pole_slope + all_ordinary * plus_slope
    quadratic_pole = quadratic * constant_pole
    quadratic_plus = quadratic * constant_plus
    denom = type(root_plus)()
    denom[0] = scalar_t(1)
    denom[1] = (constant_pole * pole_root[1] + constant_plus * root_plus[1]
                + linear_pole + linear_plus)
    for i in range(2, wp.static(len(root_plus))):
        denom[i] = (constant_pole * pole_root[i] + linear_pole * pole_root[i - 1]
                    + quadratic_pole * pole_root[i - 2] + constant_plus * root_plus[i]
                    + linear_plus * root_plus[i - 1] + quadratic_plus * root_plus[i - 2])
    return denom


@wp.func
def radial_measure(scale: scalar_t, lower: scalar_t, upper: scalar_t, a: poly):
    """RF(AY, AZ, 1) and coefficients of A RJ/(3(1+t)); scale=A, lower=Y, upper=Z.

    The pole is A(1-t)/(1+t). Each coefficient integrates v*(2v-1)^j.
    At A=0 only the finite weighted coefficients enter the flux.
    """
    return arc_series(scale,lower,upper,a,False)


@wp.func
def chebyshev_measure(scale: scalar_t, lower: scalar_t, upper: scalar_t, a: poly):
    """RF(AY, AZ, 1) and the Chebyshev moments <v T_k(2v-1)>.

    sum_k T_k(z) t^k = (1-tz)/(1-2tz+t^2) = 1/2 + (1-t^2)/(2(1+t^2))/(1-t'z)
    with t' = 2t/(1+t^2). The third-kind pole A(1-t')/(1+t') becomes
    A((1-t)/(1+t))^2, so arc_series returns W = A RJ/(3(1+t)^2) and
    <v T_k> = (W_k - W_(k-2))/2 for k >= 1.
    """
    rf,w = arc_series(scale,lower,upper,a,True)
    moments = type(a)()
    moments[0] = w[0]
    moments[1] = scalar_t(.5)*w[1]
    for k in range(2,wp.static(len(a))):
        moments[k] = scalar_t(.5)*(w[k]-w[k-2])
    return rf,moments


@wp.func
def arc_series(scale: scalar_t, lower: scalar_t, upper: scalar_t, a: poly, chebyshev: bool):
    """Shared Carlson-FitzSimons series for both pole families.

    The pole is A*minus/plus with root_minus^2 = minus and root_plus^2 = plus:
    sqrt(1-t), sqrt(1+t) for the power moments and 1-t, 1+t for Chebyshev.
    Returns RF and the coefficients of A RJ/(3 plus). The disc truncation
    bounds combine a minimum number of steps for the chosen basis with the
    scalar spread test (docs/derivations/disc-wendland6.md).
    """
    one = scalar_t(1)
    half = scalar_t(.5)
    scale_root = wp.sqrt(scale)
    ry = wp.sqrt(lower)
    rz = wp.sqrt(upper)
    constant = type(a)()
    constant[0] = one
    # Homogenize the moving pole A*(1-t)/(1+t) before duplicating.
    plus = constant
    plus[1] = one
    minus = constant
    minus[1] = -one
    root_plus = linear_root(one,a)
    root_minus = linear_root(-one,a)
    minimum_steps = wp.static(_POWER_STEPS)
    determinant_degree = int(3)
    if chebyshev:
        minimum_steps = wp.static(_CHEBYSHEV_STEPS)
        determinant_degree = 6
        root_plus = plus
        root_minus = minus
        plus = product(root_plus,root_plus)
        minus = product(root_minus,root_minus)
    # accum = (1+t)^(3/2) times the Carlson-FitzSimons S parameter divided by A.
    accum = half*product(product(root_minus+ry*root_plus,root_minus+rz*root_plus),
                         scale_root*root_minus+root_plus)
    determinant = product(product(minus-lower*plus,minus-upper*plus),scale*minus-plus)

    x = scale*lower
    y = scale*upper
    z = one
    p = scale
    quarter_power = one
    # Unrolled with a flag: a dynamic exit keeps the series in local memory.
    active = bool(True)
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        if active:
            sx = wp.sqrt(x)
            sy = wp.sqrt(y)
            sz = wp.sqrt(z)
            if step>0:
                # Carlson-FitzSimons A.3 with S scaled by the original pole.
                reflected = carlson_s_reflection(accum, determinant, quarter_power)
                fraction = type(a)()
                if scale>scalar_t(0):
                    # Form A*4^-m/d_m as three bounded ratios to avoid a tiny product.
                    sp = wp.sqrt(p)
                    pole_shift = scalar_t(2)*quarter_power*scale/p
                    denom = carlson_denominator(sp, sx, sy, sz, pole_shift, root_plus, chebyshev)
                    weight = ((scale/(sp+sx))/(sp+sy))*(quarter_power/(sp+sz))
                    fraction = quotient(weight*constant,denom)
                accum = carlson_s_update(reflected, determinant, fraction, quarter_power,
                                         constant, determinant_degree)
            nx,ny,nz,unused,pivot = _duplication_step(x,y,z)
            p = scalar_t(.25)*(p+sx*(sy+sz)+sy*sz)
            x = nx
            y = ny
            z = nz
            quarter_power *= scalar_t(.25)
            if step+1>=minimum_steps:
                if scale==scalar_t(0):
                    active = False
                largest = wp.max(wp.max(x,y),wp.max(z,p))
                smallest = wp.min(wp.min(x,y),wp.min(z,p))
                if largest-smallest<=scalar_t(wp.static(_RELATIVE_SPREAD))*largest:
                    active = False

    # The update keeps S = sqrt(e) cot(theta) for the accumulated R_C angle theta,
    # so the sum is theta/sqrt(e) = R_C(1,1+e)/S = sum_n (-e)^n/(2n+1)/S.
    inverse = quotient(constant,accum)
    residual = quarter_power*product(determinant,product(inverse,inverse))
    rc = constant/scalar_t(2*_RC_TERMS+1)
    for n in range(wp.static(_RC_TERMS-1),-1,-1):
        rc = constant/scalar_t(2*n+1)-product(residual,rc)
    weighted = product(root_plus,product(inverse,rc))
    rf = scalar_t(0)
    if scale>scalar_t(0):
        rf = carlson_rf_tail(x,y,z)
        weighted += arc_remainder(x,y,z,p,quarter_power*scale,chebyshev,root_plus)
    return rf,weighted


@wp.func
def rj_tail(X: Any, Y: Any, Z: Any, P: Any):
    """Carlson's degree-five R_J tail (DLMF 19.36.2) for deltas affine in one series."""
    xy = product(X,Y)
    pp = product(P,P)
    e2 = xy+product(X,Z)+product(Y,Z)-scalar_t(3)*pp
    xyz = product(xy,Z)
    e2p = product(e2,P)
    ppp = product(pp,P)
    e3 = xyz+scalar_t(2)*e2p+scalar_t(4)*ppp
    e4 = product(scalar_t(2)*xyz+e2p+scalar_t(3)*ppp,P)
    e5 = product(xyz,pp)
    tail = (scalar_t(9)/scalar_t(88))*product(e2,e2)-(scalar_t(9)/scalar_t(52))*product(e2,e3)
    tail += e3/scalar_t(6)-(scalar_t(3)/scalar_t(14))*e2-(scalar_t(3)/scalar_t(22))*e4+(scalar_t(3)/scalar_t(26))*e5
    tail[0] += scalar_t(1)
    return tail


@wp.func
def inverse_power(gamma: scalar_t, alpha: scalar_t, chebyshev: bool, a: poly):
    """Coefficients of q^-alpha, q = 1 + (1-gamma) t or 1 + (2-gamma) t + t^2 (Chebyshev).

    The first is the binomial series. The second is the Gegenbauer generating
    function in x = gamma/2 - 1, which lies in [-1, 0] for 0 <= gamma <= 2.
    """
    value = type(a)()
    value[0] = scalar_t(1)
    if chebyshev:
        x = scalar_t(.5)*gamma-scalar_t(1)
        value[1] = scalar_t(2)*alpha*x
        for k in range(1,wp.static(len(a))-1):
            value[k+1] = (scalar_t(2)*(scalar_t(k)+alpha)*x*value[k]
                          -(scalar_t(k-1)+scalar_t(2)*alpha)*value[k-1])/scalar_t(k+1)
    else:
        slope = gamma-scalar_t(1)
        for k in range(wp.static(len(a))-1):
            value[k+1] = value[k]*slope*(alpha+scalar_t(k))/scalar_t(k+1)
    return value


@wp.func
def arc_remainder(x: scalar_t, y: scalar_t, z: scalar_t, p: scalar_t, weight: scalar_t,
                  chebyshev: bool, root_plus: poly):
    """Coefficients of weight R_J(x, y, z, p - weight kappa(t))/(3 plus) after the duplications.

    The pole moves by kappa = 2t/(1+t), plus = 1+t for power moments and by
    kappa = 4t/(1+t)^2, plus = (1+t)^2 for Chebyshev moments. With
    mean = (x+y+z+2p)/5 the Carlson mean is A(t) = mean (1-eta), eta =
    (2/5)(weight/mean) kappa. For u = 1/(1-eta) and w = u-1 every delta is
    affine in w: X = (mean-x)/mean - (x/mean) w, likewise Y and Z, and
    P = -(X+Y+Z)/2. R_J = mean^(-3/2) u^(3/2) T(w) with T Carlson's
    degree-five tail, a polynomial of degree five in w. In closed form
    u = plus/q and w = gamma t/q with gamma = 2c or 4c, c = (2/5) weight/mean,
    so R_J/plus = mean^(-3/2) root_plus sum_j T_j gamma^j t^j q^-(j+3/2).
    """
    mean = (x+y+z+scalar_t(2)*p)/scalar_t(5)
    X = _tail_poly()
    Y = _tail_poly()
    Z = _tail_poly()
    P = _tail_poly()
    X[0] = (mean-x)/mean
    X[1] = -x/mean
    Y[0] = (mean-y)/mean
    Y[1] = -y/mean
    Z[0] = (mean-z)/mean
    Z[1] = -z/mean
    P[0] = (mean-p)/mean
    P[1] = (x+y+z)/(scalar_t(2)*mean)
    tail = rj_tail(X,Y,Z,P)

    gamma = scalar_t(.8)*weight/mean
    if chebyshev:
        gamma = scalar_t(2)*gamma
    value = type(root_plus)()
    scale = weight/(scalar_t(3)*mean*wp.sqrt(mean))
    shift = int(0)
    for j in range(6):
        series = inverse_power(gamma,scalar_t(shift)+scalar_t(1.5),chebyshev,root_plus)
        for k in range(shift,wp.static(len(root_plus))):
            value[k] += scale*tail[shift]*series[k-shift]
        scale *= gamma
        shift += 1
    if chebyshev:
        # root_plus = 1 + t.
        for k in range(wp.static(len(root_plus))-1,0,-1):
            value[k] += value[k-1]
    else:
        value = product(value,root_plus)
    return value


@wp.func
def integrate(profile: poly, endpoint: scalar_t, near: scalar_t, width: scalar_t,
              rf: scalar_t, moments: poly, divided_by_radius: bool):
    # For du/r integrate P(-1) + 2v(P-P(-1))/(1+z) under the Carlson measure.
    # For du apply that identity to rP, using r=a+Hv.
    constant = near
    linear = width
    if divided_by_radius:
        constant = scalar_t(1)
        linear = scalar_t(0)
    total = constant*endpoint*rf
    divided = scalar_t(0)
    for i in range(wp.static(len(profile))-1,-1,-1):
        total += (linear*profile[i]+scalar_t(2)*constant*divided)*moments[i]
        divided = profile[i]-divided
    return total


@wp.func
def arc_layer(knot: scalar_t, a: scalar_t, b: scalar_t, centre: scalar_t, half_span: scalar_t):
    """Radial interval of one kernel layer on the disc arc, from r=a to r=a+width.

    Returns its margin (empty unless positive), the excess of the far arc
    point beyond the knot, the clipped far radius q, the width, the Carlson
    sine of the clipped half-angle and the lower Carlson argument.
    """
    diameter = scalar_t(2)*half_span
    margin = (wp.max(knot,half_span)-centre)+wp.min(knot,half_span)
    excess = (centre-knot)+half_span
    q = wp.min(b,knot)
    width = wp.min(diameter,margin)
    sine = scalar_t(1)
    lower = scalar_t(0)
    # An empty inner spline layer has negative width and no arc angle.
    if margin>scalar_t(0) and excess>scalar_t(0):
        sine = wp.sqrt((width/diameter)*((q+a)/(b+a)))
        lower = excess/diameter
    return margin,excess,q,width,sine,lower


@wp.func
def disc_flux(rho: scalar_t, d: scalar_t, kernel: int, coefficients: poly,
              evaluate_gradient: bool):
    zero = scalar_t(0)
    one = scalar_t(1)
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    a = centre-half_span
    if rho == zero or (wp.max(one,half_span)-centre)+wp.min(one,half_span)<=zero:
        return zero, zero
    norm = eval_C_d(2,kernel)
    if d==zero:
        return zero, scalar_t(2)*scalar_t(wp.pi)*rho*norm*eval_dkdq(rho,2,kernel)

    b = rho+d
    diameter = scalar_t(2)*half_span
    normal = scalar_t(2)*rho*(rho-d)
    w2 = kernel==wp.static(KernelFunctions.Wendland2.value)
    w4 = kernel==wp.static(KernelFunctions.Wendland4.value)
    w6 = kernel==wp.static(KernelFunctions.Wendland6.value)
    spline = not (w2 or w4 or w6)
    layers = kernel_layers(kernel)
    gradient = zero
    laplacian = zero
    moments = type(coefficients)()
    rf = zero
    have_whole_arc = bool(False)
    for i in range(layers.count):
        margin,excess,q,width,sine,lower = arc_layer(layers.radii[i],a,b,centre,half_span)
        if margin<=zero:
            continue
        h = scalar_t(.5)*width
        mid = a+h
        # Distinct truncated powers can end at the same farthest point.
        if excess>zero or not have_whole_arc:
            rf,moments = radial_measure(scalar_t(2)*a/(a+q),lower,one+width/(b+a),coefficients)
            have_whole_arc = excess<=zero

        profile = type(coefficients)()
        profile[0] = one
        endpoint = one
        degree = int(0)
        power = layers.degree-1
        weight = zero
        if w2:
            power = 3
            weight = -scalar_t(20)
        elif w4:
            degree = 1
            power = 5
            weight = -scalar_t(56)/scalar_t(3)
            profile[0] = one+scalar_t(5)*mid
            profile[1] = scalar_t(5)*h
            endpoint = one+scalar_t(5)*a
        elif w6:
            degree = 2
            power = 7
            weight = -scalar_t(22)
            profile[0] = one+mid*(scalar_t(7)+scalar_t(16)*mid)
            profile[1] = h*(scalar_t(7)+scalar_t(32)*mid)
            profile[2] = scalar_t(16)*h*h
            endpoint = one+a*(scalar_t(7)+scalar_t(16)*a)
        else:
            weight = -scalar_t(layers.degree)*layers.coefficients[i,layers.degree]
        remainder = wp.max(zero,-excess)+h
        for j in range(power):
            profile = times_linear(profile,degree+j,remainder,-h)
            endpoint *= margin
        degree += power

        measure = scalar_t(2)*sine/(q+a)
        if evaluate_gradient:
            angular = times_linear(profile,degree,scalar_t(.5),scalar_t(.5))
            angular = times_linear(angular,degree+1,mid+a,h)
            angular = times_linear(angular,degree+2,scalar_t(.5)*(one+lower),-h/diameter)
            angular = times_linear(angular,degree+3,one+h/(b+a),h/(b+a))
            g = integrate(angular,zero,a,width,rf,moments,spline)
            gradient += weight*width*measure*g
        radial = times_linear(times_linear(profile,degree,h,h),degree+1,mid+a,h)
        l = integrate(normal*profile+radial,normal*endpoint,a,width,rf,moments,spline)
        laplacian += weight*measure*l
    return scalar_t(4)*norm*rho*gradient, scalar_t(2)*norm*laplacian


@wp.func
def trace_layer(layers: KernelLayers, i: int, rho: scalar_t, d: scalar_t,
                a: scalar_t, b: scalar_t, margin: scalar_t, excess: scalar_t,
                width: scalar_t, measure: scalar_t, rf: scalar_t, moments: poly):
    """Contract both trace components with the current layer's Carlson moments."""
    zero = scalar_t(0)
    two_d = scalar_t(2)*d
    h = scalar_t(.5)*width
    mid = a+h
    # Horner in knot - r = remainder - h t; endpoint is w at r = a.
    remainder = wp.max(zero,-excess)+h
    profile = type(moments)()
    endpoint = zero
    for k in range(layers.degree+1):
        n = layers.degree-k
        profile = times_linear(profile,k-1,remainder,-h)
        profile[0] += layers.coefficients[i,n]
        endpoint = endpoint*margin+layers.coefficients[i,n]
    degree = layers.degree

    # L = (h + h t)((mid + a) + h t).
    square = type(moments)()
    square[0] = h*(mid+a)
    square[1] = h*(mid+a)+h*h
    square[2] = h*h
    first = -square
    first[0] += two_d*(rho-d)
    second = -square
    second[0] += two_d*rho
    axial_profile = product(product(profile,first),second)
    sides = times_linear(times_linear(profile,degree,h,h),degree+1,mid+a,h)
    # b - mid = (b - q) + h. On a whole arc the first term is
    # exactly zero, even when b and mid round to the same radius.
    sides = times_linear(times_linear(sides,degree+2,wp.max(zero,excess)+h,-h),degree+3,b+mid,h)

    axial = measure*integrate(axial_profile,endpoint*(two_d*(rho-d))*(two_d*rho),
                               a,width,rf,moments,False)
    transverse = measure*integrate(sides,zero,a,width,rf,moments,False)
    return axial, transverse


@wp.func
def disc_trace_moments(rho: scalar_t, d: scalar_t, kernel: int, coefficients: poly):
    """Arc integrals over du of w (2d(rho-d) - L)(2d rho - L) and w (r-a)(r+a)(b-r)(b+r).

    Unit support, d > 0, L = r^2 - a^2 = (r-a)(r+a), a = |d - rho|,
    b = d + rho and u the half-angle at the disc centre. Each kernel layer
    w = sum_n c_n (knot - r)^n is contracted in the local variable t with
    r = a + h(1 + t); the factors (r-a), (r+a), (b-r), (b+r) keep the
    near-centre and large-radius limits free of cancellation.
    """
    zero = scalar_t(0)
    one = scalar_t(1)
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    a = centre-half_span
    if rho == zero or (wp.max(one,half_span)-centre)+wp.min(one,half_span)<=zero:
        return zero, zero
    b = rho+d
    layers = kernel_layers(kernel)
    moments = type(coefficients)()
    rf = zero
    have_whole_arc = bool(False)
    axial = zero
    transverse = zero
    for i in range(layers.count):
        margin,excess,q,width,sine,lower = arc_layer(layers.radii[i],a,b,centre,half_span)
        if margin<=zero:
            continue
        if excess>zero or not have_whole_arc:
            rf,moments = radial_measure(scalar_t(2)*a/(a+q),lower,one+width/(b+a),coefficients)
            have_whole_arc = excess<=zero

        measure = scalar_t(2)*sine/(q+a)
        along, across = trace_layer(layers,i,rho,d,a,b,margin,excess,width,measure,rf,moments)
        axial += along
        transverse += across
    return axial, transverse


@wp.func
def bernstein_times_linear(a: poly, n: int, near: scalar_t, far: scalar_t):
    """Product of sum_i a_i v^i (1-v)^(n-i) with near (1-v) + far v.

    Positive factors give positive coefficients, so the product cannot cancel.
    """
    b = type(a)()
    b[0] = near*a[0]
    for i in range(1,n+1):
        b[i] = near*a[i]+far*a[i-1]
    b[n+1] = far*a[n]
    return b


@wp.func
def bernstein_times_quadratic(a: poly, n: int, near: scalar_t, middle: scalar_t, far: scalar_t):
    """Product with near (1-v)^2 + middle v(1-v) + far v^2 in the scaled Bernstein basis."""
    b = type(a)()
    for i in range(n+3):
        value = scalar_t(0)
        if i <= n:
            value += near*a[i]
        if i >= 1 and i-1 <= n:
            value += middle*a[i-1]
        if i >= 2:
            value += far*a[i-2]
        b[i] = value
    return b


@wp.func
def bernstein_contraction(p: poly, n: int, moments: poly):
    """sum_i p_i <v v^i (1-v)^(n-i)> from Chebyshev moments <v T_k(2v-1)>.

    With z = cos(theta) and x = exp(i theta), v^i (1-v)^(n-i) equals
    (-1)^(n-i) 4^-n x^-n (1+x)^(2i) (1-x)^(2(n-i)). The coefficients e_l of
    that palindromic product follow (l+1) e_(l+1) = 2(2i-n) e_l + (l-1-2n) e_(l-1),
    and T_k takes 2 e_(n-k) (e_n for k = 0).
    """
    scale = scalar_t(1)
    for l in range(n):
        scale *= scalar_t(.25)
    total = scalar_t(0)
    sign = scalar_t(1)
    if n % 2 == 1:
        sign = -scalar_t(1)
    for i in range(n+1):
        slope = scalar_t(2*(2*i-n))
        previous = scalar_t(0)
        current = sign*scale
        moment = scalar_t(2)*current*moments[n]
        for l in range(n):
            following = (slope*current+scalar_t(l-1-2*n)*previous)/scalar_t(l+1)
            previous = current
            current = following
            if l+1 < n:
                moment += scalar_t(2)*current*moments[n-l-1]
            else:
                moment += current*moments[0]
        total += p[i]*moment
        sign = -sign
    return total


@wp.func
def disc_tensile_flux(rho: scalar_t, d: scalar_t, kernel: int, coefficients: poly):
    """Radial tensile flux at unit support for Wendland C2 and C4.

    The gradient flux of `disc_flux` with w'(r)/r replaced by w^4 w'(r)/r:
    -(56/3)(1-r)^29 (1+5r) P(r)^4 with P = 1 + 6r + 35r^2/3 for C4 and
    -20 (1-r)^19 (1+4r)^4 for C2. The arc integral is <v r Q(z)>, with Q
    the angular polynomial without its factor v (`integrate` with P = vQ).
    Q is a product of factors that are positive on the arc, formed in the
    scaled Bernstein basis v^i (1-v)^(n-i) without cancellation. Its moments
    come from the Chebyshev moments <v T_k(2v-1)> of the same Carlson
    series. The tail factor (1-r)^29 concentrates the integrand at the near
    end of the arc, where power moments of z cancel by up to 2e3 near
    contact. The C4 polynomial reaches degree 42, the C2 polynomial 27.
    """
    zero = scalar_t(0)
    one = scalar_t(1)
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    a = centre-half_span
    if rho == zero or d == zero or (wp.max(one,half_span)-centre)+wp.min(one,half_span)<=zero:
        return zero
    b = rho+d
    diameter = scalar_t(2)*half_span
    margin,excess,q,width,sine,lower = arc_layer(one,a,b,centre,half_span)
    h = scalar_t(.5)*width
    mid = a+h
    rf,moments = chebyshev_measure(scalar_t(2)*a/(a+q),lower,one+width/(b+a),coefficients)

    # Scaled Bernstein coefficients in v with r = a + width v; every factor is positive.
    far = a+width
    profile = type(coefficients)()
    profile[0] = one
    degree = int(0)
    power = 19
    weight = -scalar_t(20)
    if kernel == wp.static(KernelFunctions.Wendland4.value):
        power = 29
        weight = -scalar_t(56)/scalar_t(3)
        profile = bernstein_times_linear(profile,degree,one+scalar_t(5)*a,one+scalar_t(5)*far)
        degree = 1
        # P = P(a) (1-v)^2 + (2P(a) + width P'(a)) v(1-v) + P(far) v^2.
        near_value = one+a*(scalar_t(6)+scalar_t(35)/scalar_t(3)*a)
        far_value = one+far*(scalar_t(6)+scalar_t(35)/scalar_t(3)*far)
        middle = scalar_t(2)*near_value+width*(scalar_t(6)+scalar_t(70)/scalar_t(3)*a)
        for j in range(4):
            profile = bernstein_times_quadratic(profile,degree,near_value,middle,far_value)
            degree += 2
    else:
        for j in range(4):
            profile = bernstein_times_linear(profile,degree,one+scalar_t(4)*a,one+scalar_t(4)*far)
            degree += 1
    # 1 - r runs from 1 - a down to the uncovered part of the far arc point.
    gap = wp.max(zero,-excess)
    for j in range(power):
        profile = bernstein_times_linear(profile,degree+j,gap+width,gap)
    degree += power

    half_lower = scalar_t(.5)*(one+lower)
    profile = bernstein_times_linear(profile,degree,scalar_t(2)*a,a+far)
    profile = bernstein_times_linear(profile,degree+1,half_lower+h/diameter,half_lower-h/diameter)
    profile = bernstein_times_linear(profile,degree+2,one,one+width/(b+a))
    profile = bernstein_times_linear(profile,degree+3,a,far)
    g = bernstein_contraction(profile,degree+4,moments)
    measure = scalar_t(2)*sine/(q+a)
    return scalar_t(4)*eval_C_d(2,kernel)*rho*weight*width*measure*g
