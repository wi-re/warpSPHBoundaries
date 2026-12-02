"""Factored disc fluxes at unit support. See docs/derivations/disc-wendland6.md."""
import warp as wp

from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.kernels.eval_kernel import eval_dkdq
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.elliptic import _DUPLICATION_LIMIT, _duplication_step

# Coefficients through degree thirteen in the centred radial coordinate.
poly = wp.types.vector(length=14, dtype=scalar_t)


@wp.func
def product(a: poly, b: poly):
    c = poly()
    for i in range(14):
        for j in range(i+1):
            c[i] += a[j]*b[i-j]
    return c


@wp.func
def quotient(a: poly, b: poly):
    c = poly()
    for i in range(14):
        value = a[i]
        for j in range(1,i+1):
            value -= b[j]*c[i-j]
        c[i] = value/b[0]
    return c


@wp.func
def root(a: poly):
    c = poly()
    c[0] = wp.sqrt(a[0])
    for i in range(1,14):
        value = a[i]
        for j in range(1,i):
            value -= c[j]*c[i-j]
        c[i] = value/(scalar_t(2)*c[0])
    return c


@wp.func
def times_linear(a: poly, n: int, constant: scalar_t, slope: scalar_t):
    b = poly()
    b[0] = constant*a[0]
    for i in range(1,n+2):
        b[i] = constant*a[i]+slope*a[i-1]
    return b


@wp.func
def linear_root(slope: scalar_t):
    """Coefficients of sqrt(1+slope*t) through the required polynomial degree."""
    value = poly()
    value[0] = scalar_t(1)
    for j in range(1,14):
        value[j] = value[j-1]*slope*scalar_t(3-2*j)/scalar_t(2*j)
    return value


@wp.func
def radial_measure(scale: scalar_t, lower: scalar_t, upper: scalar_t):
    """RF(AY, AZ, 1) and coefficients of A RJ/(3(1+t)); scale=A, lower=Y, upper=Z.

    The pole is A(1-t)/(1+t). Each coefficient integrates v*(2v-1)^j.
    At A=0 only the finite weighted coefficients enter the flux.
    """
    one = scalar_t(1)
    half = scalar_t(.5)
    scale_root = wp.sqrt(scale)
    ry = wp.sqrt(lower)
    rz = wp.sqrt(upper)
    constant = poly()
    constant[0] = one
    # Homogenize the moving pole A*(1-t)/(1+t) before duplicating.
    plus = constant
    plus[1] = one
    minus = constant
    minus[1] = -one
    root_plus = linear_root(one)
    root_minus = linear_root(-one)
    # accum = (1+t)^(3/2) times the Carlson-FitzSimons S parameter divided by A.
    accum = half*product(product(root_minus+ry*root_plus,root_minus+rz*root_plus),
                         scale_root*root_minus+root_plus)
    determinant = product(product(minus-lower*plus,minus-upper*plus),scale*minus-plus)

    x = scale*lower
    y = scale*upper
    z = one
    p = scale
    quarter_power = one
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        sx = wp.sqrt(x)
        sy = wp.sqrt(y)
        sz = wp.sqrt(z)
        if step>0:
            # Carlson-FitzSimons A.3 with S scaled by the original pole.
            reflected = accum + root(product(accum,accum) + quarter_power*determinant)
            fraction = poly()
            if scale>scalar_t(0):
                # Form A*4^-m/d_m as three bounded ratios to avoid a tiny product.
                sp = wp.sqrt(p)
                rp_m = sp*linear_root(one-scalar_t(2)*quarter_power*scale/p)
                f = (rp_m+sx*root_plus)/(sp+sx)
                g = (rp_m+sy*root_plus)/(sp+sy)
                h = (rp_m+sz*root_plus)/(sp+sz)
                denom = product(product(f,g),h)
                weight = ((scale/(sp+sx))/(sp+sy))*(quarter_power/(sp+sz))
                fraction = quotient(weight*constant,denom)
            accum = half*quotient(reflected-quarter_power*product(fraction,determinant),
                                   constant+product(fraction,reflected))
        nx,ny,nz,unused,pivot = _duplication_step(x,y,z)
        p = scalar_t(.25)*(p+sx*(sy+sz)+sy*sz)
        x = nx
        y = ny
        z = nz
        quarter_power *= scalar_t(.25)

    # RC(1,1+e) = 1-e/3+O(e²) at the terminal Carlson mean.
    inverse = quotient(constant,accum)
    residual = quarter_power*product(determinant,product(inverse,inverse))
    weighted = product(root_plus,product(inverse,constant-residual/scalar_t(3)))
    rf = scalar_t(0)
    if scale>scalar_t(0):
        mean = (x+y+z)/scalar_t(3)
        rf = one/wp.sqrt(mean)
        terminal = ((quarter_power*scale)/mean)*rf/scalar_t(3)
        for j in range(14):
            weighted[j] += terminal
            terminal = -terminal
    return rf,weighted


@wp.func
def integrate(profile: poly, degree: int, endpoint: scalar_t, near: scalar_t,
              width: scalar_t, rf: scalar_t, moments: poly):
    # r P = a P(-1) + v [H P + 2a(P-P(-1))/(1+Z)].
    total = near*endpoint*rf
    divided = scalar_t(0)
    for i in range(degree,-1,-1):
        total += (width*profile[i]+scalar_t(2)*near*divided)*moments[i]
        divided = profile[i]-divided
    return total


@wp.func
def disc_wendland6(rho: scalar_t, d: scalar_t):
    zero = scalar_t(0)
    one = scalar_t(1)
    centre = wp.max(rho,d)
    half_span = wp.min(rho,d)
    a = centre-half_span
    # Signed distances from unit support to the ends of [centre-half_span,
    # centre+half_span]. Subtract the larger positive side first.
    margin = (wp.max(one,half_span)-centre)+wp.min(one,half_span)
    excess = (centre-one)+half_span
    if margin<=zero:
        return zero, zero
    kernel = wp.static(KernelFunctions.Wendland6.value)
    norm = eval_C_d(2,kernel)
    if d==zero:
        return zero, scalar_t(2)*scalar_t(wp.pi)*rho*norm*eval_dkdq(rho,2,kernel)
    b = rho+d
    q = wp.min(b,one)
    # b-a = 2 min(rho,d), including near-concentric circles.
    diameter = scalar_t(2)*half_span
    width = wp.min(diameter,margin)
    h = scalar_t(.5)*width
    mid = a+h
    sine = one
    lower = zero
    if excess>zero:
        sine = wp.sqrt((width/diameter)*((q+a)/(b+a)))
        lower = excess/diameter
    scale = scalar_t(2)*a/(a+q)
    upper = one+width/(b+a)
    rf,moments = radial_measure(scale,lower,upper)
    profile = poly()
    profile[0] = one+mid*(scalar_t(7)+scalar_t(16)*mid)
    profile[1] = h*(scalar_t(7)+scalar_t(32)*mid)
    profile[2] = scalar_t(16)*h*h
    remainder = wp.max(zero,-excess)+h
    for j in range(7):
        profile = times_linear(profile,2+j,remainder,-h)

    gradient = times_linear(profile,9,scalar_t(.5),scalar_t(.5))
    gradient = times_linear(gradient,10,mid+a,h)
    gradient = times_linear(gradient,11,scalar_t(.5)*(one+lower),-h/diameter)
    gradient = times_linear(gradient,12,one+h/(b+a),h/(b+a))
    radial = times_linear(times_linear(profile,9,h,h),10,mid+a,h)
    normal = scalar_t(2)*rho*(rho-d)
    laplacian = normal*profile+radial
    edge = margin
    edge2 = edge*edge
    endpoint = normal*(edge2*edge2)*(edge2*edge)*(one+a*(scalar_t(7)+scalar_t(16)*a))
    measure = scalar_t(2)*sine/(q+a)
    g = integrate(gradient,13,zero,a,width,rf,moments)
    l = integrate(laplacian,11,endpoint,a,width,rf,moments)
    return -scalar_t(88)*norm*rho*width*measure*g, -scalar_t(44)*norm*measure*l


@wp.kernel(enable_backward=False)
def measure_wendland6(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    g,l = disc_wendland6(chart[i,0],chart[i,1])
    out[i,0] = g
    out[i,1] = l
