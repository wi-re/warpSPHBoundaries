"""Exact circle-boundary reductions of unit-support radial tensors."""

import warp as wp

from disc_moments.arc import moments_at_endpoint, radial_coefficients
from disc_moments.factored import integrate, radial_measure, times_linear
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers, moments_t
from warpSPHBoundaries.fluxbridge.math.elliptic import _DUPLICATION_LIMIT, _rf_weighted_rd, carlson_rf_rd
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.eval_kernel import eval_dkdq, eval_k
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

tensor3 = wp.types.vector(length=3, dtype=scalar_t)


# The three nonconstant components are the two first parameter
# derivatives of RF and their mixed derivative, not a precision expansion.
carlson_jet = wp.types.vector(length=4,dtype=scalar_t)
radial_increment_powers = wp.types.vector(length=15,dtype=scalar_t)


@wp.func
def jet_times(x: carlson_jet, y: carlson_jet):
    return carlson_jet(x[0]*y[0],x[0]*y[1]+x[1]*y[0],x[0]*y[2]+x[2]*y[0],
                       x[0]*y[3]+x[1]*y[2]+x[2]*y[1]+x[3]*y[0])


@wp.func
def jet_root(x: carlson_jet):
    if x[0] == scalar_t(0):
        return carlson_jet()
    root = wp.sqrt(x[0])
    twice = scalar_t(2)*root
    y = x[1]/twice
    z = x[2]/twice
    return carlson_jet(root,y,z,(x[3]-scalar_t(2)*y*z)/twice)


@wp.func
def inverse_cube_angular(a: scalar_t, q: scalar_t, s: scalar_t, c: scalar_t):
    # After t=(a/q)^2*(1/v^2-1), the integrand of sin^2(u)cos^2(u)/r^3
    # is (t+x)/((t+y)(t+z)) times the RF measure.
    ratio = a/q
    z0 = ratio*ratio
    x = carlson_jet(z0*c*c,scalar_t(0),scalar_t(0),scalar_t(0))
    y = carlson_jet(scalar_t(1),scalar_t(1),scalar_t(0),scalar_t(0))
    z = carlson_jet(z0,scalar_t(0),z0*s*s,scalar_t(0))
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        rx = jet_root(x)
        ry = jet_root(y)
        rz = jet_root(z)
        shift = jet_times(rx,ry+rz)+jet_times(ry,rz)
        x = scalar_t(0.25)*(x+shift)
        y = scalar_t(0.25)*(y+shift)
        z = scalar_t(0.25)*(z+shift)
    mean = (x+y+z)/scalar_t(3)
    rf = scalar_t(1)/wp.sqrt(mean[0])
    first = -scalar_t(0.5)*rf/mean[0]
    mixed = first*(mean[3]-scalar_t(1.5)*mean[1]*mean[2]/mean[0])
    normalized = -scalar_t(2)*first*mean[1]-scalar_t(4)*mixed
    r = s/q
    return (r*r*r)*normalized


@wp.func
def inverse_square_angular(a: scalar_t, b: scalar_t, diameter: scalar_t,
                           s: scalar_t, c: scalar_t, angle: scalar_t):
    # Factor both powers of b-a out of the exact atan difference.
    summed = a+b
    if a == scalar_t(0):
        return scalar_t(0.5)*(angle+s*c)/(b*b)
    direction = a*c*c+b*s*s
    product = s*c
    cycle = diameter*product
    # Halve atan(cycle/direction) to keep the remainder's Carlson
    # parameter in [1,2] without a numerical branch.
    hyp = wp.sqrt(direction*direction+cycle*cycle)
    scaled = direction+hyp
    reduced = cycle/scaled
    complement = scalar_t(2)*direction/scaled
    pole = scalar_t(1)+reduced*reduced
    inverse_pole = scalar_t(1)/pole
    _,weighted = _rf_weighted_rd(scalar_t(1),scalar_t(1),inverse_pole,inverse_pole)
    rd = wp.sqrt(inverse_pole)*weighted
    ratio = scalar_t(2)*product/scaled
    remainder = (a/direction)*b*cycle*ratio*ratio*scalar_t(0.25)
    remainder *= scalar_t(1)+complement*rd/scalar_t(3)
    constant = scalar_t(0.5)*(angle-product+
                           (product/direction)*(scalar_t(2)*b*s*s))
    return (constant+remainder)/(summed*summed)


@wp.func
def mixed_from_near(rho: scalar_t, a: scalar_t, b: scalar_t, q: scalar_t, s: scalar_t,
                    diameter: scalar_t, degree: int):
    result = moments_t()
    if s == scalar_t(0):
        return result
    # The two powers of d in the primitive cancel against the factored
    # radial increment and b^2-a^2. Evaluate the divided differences
    # without first subtracting two absolute endpoints.
    direct = scalar_t(4)*rho
    width_over_d = direct*s*s/(q+a)
    # r-a=(b-a)(b+a)*sin²(u)/(r+a).
    width = diameter*(b+a)*s*s/(q+a)
    scale = scalar_t(0.25)*width_over_d
    result[1] = scale*(direct-width_over_d*(b*b/q+a+width/scalar_t(3)))
    if a == scalar_t(0):
        result[2] = -scale*width_over_d*q*q/scalar_t(4)
    else:
        # (x-log(1+x))/x², with x=width/a. The bounded chart
        # k=x/(2+x) turns the atanh remainder into RD(p,p,1)/3.
        basis = scalar_t(2)*a+width
        k = width/basis
        half_width = a/basis
        pole = scalar_t(2)*half_width*(scalar_t(1)+k)
        _,rd = carlson_rf_rd(pole,pole)
        h = half_width*(scalar_t(1)-scalar_t(2)*k*half_width*rd/scalar_t(3))
        result[2] = scale*(a*direct-width_over_d*(b*b*h+
                     scalar_t(1.5)*a*a+a*width+scalar_t(0.25)*width*width))

    an = radial_increment_powers()
    hn = radial_increment_powers()
    an[0] = scalar_t(1)
    hn[0] = scalar_t(1)
    for k in range(1,degree+1):
        an[k] = a*an[k-1]
        hn[k] = width*hn[k-1]
    for n in range(3,degree+1):
        bin_small = scalar_t(1)
        bin_large = scalar_t(1)
        value = direct*an[n-1]
        for j in range(1,n+2):
            bin_large *= scalar_t(n+2-j)/scalar_t(j)
            if j <= n-3:
                bin_small *= scalar_t(n-2-j)/scalar_t(j)
            else:
                bin_small = scalar_t(0)
            change = -bin_large*an[n+1-j]
            if j <= n-3:
                change += b*b*bin_small*an[n-1-j]
            value += width_over_d*hn[j-1]*change/scalar_t(j+1)
        result[n] = scale*value
    return result


@wp.func
def endpoint(rho: scalar_t, d: scalar_t, a: scalar_t, b: scalar_t, span: scalar_t,
             q: scalar_t, s: scalar_t, c: scalar_t, diameter: scalar_t, degree: int, active: bool, linear_profile: bool):
    """Upper-half endpoint primitives for each nonconstant radial monomial."""
    zero = scalar_t(0)
    half = scalar_t(0.5)
    x = (rho-d)-scalar_t(2)*rho*s*s
    y = scalar_t(2)*rho*s*c
    theta = wp.atan2(y,x)
    direction_x = zero
    direction_y = scalar_t(1)
    if q > zero:
        direction_x = x/q
        direction_y = y/q
    else:
        theta = half*scalar_t(wp.pi)
    angular_primitive = half*tensor3(theta+direction_x*direction_y,
                                     theta-direction_x*direction_y,
                                     direction_y*direction_y)
    axial = moments_t()
    transverse = moments_t()
    mixed = moments_t()
    if not active or s == zero:
        return angular_primitive,axial,transverse,mixed
    ratio = s/q
    powers,angular = moments_at_endpoint(a,q,s,c,span*ratio*ratio,degree)
    angular *= s*s
    if a == zero:
        angular[0] = s*s*s*(scalar_t(1)+c+c*c)/(scalar_t(3)*q*(scalar_t(1)+c))
    delta = (rho-d)*b
    a3 = zero
    if a != zero and linear_profile:
        a3 = inverse_cube_angular(a,q,s,c)
    a2 = inverse_square_angular(a,b,diameter,s,c,wp.atan2(s,c))
    four_rho2 = scalar_t(4)*rho*rho
    for n in range(1,degree+1):
        trace = powers[n+1]+delta*powers[n-1]
        yy = zero
        if n == 1:
            yy = four_rho2*(angular[0]+delta*a3)
        elif n == 2:
            yy = four_rho2*(angular[1]+delta*a2)
        else:
            yy = four_rho2*(angular[n-1]+delta*angular[n-3])
        axial[n] = trace-yy
        transverse[n] = yy
    mixed = mixed_from_near(rho,a,b,q,s,diameter,degree)
    return angular_primitive,axial,transverse,mixed


wendland_polynomial = wp.types.vector(length=14, dtype=scalar_t)


@wp.func
def wendland6_prefix(rho: scalar_t, d: scalar_t, a: scalar_t, b: scalar_t, q: scalar_t,
                     width: scalar_t, tail: scalar_t, sine: scalar_t, cosine: scalar_t,
                     cartesian: bool):
    """Projected prefix and optional Cartesian Hessian at one physical endpoint."""
    one = scalar_t(1)
    zero = scalar_t(0)
    if sine == zero:
        return tensor3(),tensor3()
    half = scalar_t(0.5)
    diameter = scalar_t(2)*wp.min(rho,d)
    half_width = half*width
    mid = a+half_width
    lower = cosine*cosine*(b+a)/(b+q)
    remainder = tail+half_width
    near_deficit = tail+width

    profile = wendland_polynomial()
    profile[0] = one+mid*(scalar_t(7)+scalar_t(16)*mid)
    profile[1] = half_width*(scalar_t(7)+scalar_t(32)*mid)
    profile[2] = scalar_t(16)*half_width*half_width
    at_near = one+a*(scalar_t(7)+scalar_t(16)*a)
    for j in range(7):
        profile = times_linear(profile,2+j,remainder,-half_width)
        at_near *= near_deficit

    # F/r^2 = 1/r^2 + q2, F/r = 1/r + q1, (k-1)/r^2 = qk.
    q2 = wendland_polynomial()
    q2[0] = scalar_t(16)
    q1 = wendland_polynomial()
    q1[0] = scalar_t(7)+scalar_t(16)*mid
    q1[1] = scalar_t(16)*half_width
    qk = wendland_polynomial()
    qk[0] = scalar_t(25)+scalar_t(32)*mid
    qk[1] = scalar_t(32)*half_width
    gauge_q = scalar_t(25)+scalar_t(32)*q
    gauge_a = scalar_t(25)+scalar_t(32)*a
    for j in range(8):
        k = scalar_t(8-j)
        qk = times_linear(qk,1+j,remainder,-half_width)
        qk[0] -= k
        gauge_q = gauge_q*tail-k
        gauge_a = gauge_a*near_deficit-k
        if j < 7:
            q2 = times_linear(q2,j,remainder,-half_width)
            q2[0] -= scalar_t(7-j)
            q1 = times_linear(q1,1+j,remainder,-half_width)
            q1[0] -= one

    # s²(u) = ((r-a)/(q-a)) * (q-a)/(b-a) * (r+a)/(b+a).
    t = wendland_polynomial()
    ratio = half*(width/diameter)/(b+a)
    t[0] = ratio*(mid+a)
    t[1] = ratio*(mid+a+half_width)
    t[2] = ratio*half_width
    angle_weight = wendland_polynomial()
    for j in range(5):
        if j < 3:
            angle_weight[j] = t[j]
        for k in range(3):
            if j >= k and j-k < 3:
                angle_weight[j] -= t[k]*t[j-k]

    delta = (rho-d)*b
    regular = profile-delta*q2
    axial = wendland_polynomial()
    transverse = wendland_polynomial()
    anisotropy = wendland_polynomial()
    mixed_polynomial = zero
    for j in range(14):
        for k in range(5):
            if k > j:
                break
            yy = angle_weight[k]
            anisotropy[j] += regular[j-k]*yy
            if j % 2 == 0:
                mixed_polynomial += q1[j-k]*yy/scalar_t(j+1)
            if cartesian:
                axial_factor = -scalar_t(4)*rho*yy
                if k < 3:
                    axial_factor += scalar_t(2)*d*t[k]
                if k == 0:
                    axial_factor += rho-d
                axial[j] += profile[j-k]*axial_factor
                transverse[j] += profile[j-k]*yy
    rf,moments = radial_measure(scalar_t(2)*a/(a+q),lower,one+width/(b+a),profile)
    measure = scalar_t(2)*sine/(q+a)
    normal = scalar_t(2)*rho*(rho-d)
    trace_poly = normal*qk+times_linear(times_linear(qk,9,half_width,half_width),10,mid+a,half_width)
    trace = measure*integrate(trace_poly,normal*gauge_a,a,width,rf,moments,False)
    inverse_square = inverse_square_angular(a,b,diameter,sine,cosine,wp.atan2(sine,cosine))
    x = (rho-d)-scalar_t(2)*rho*sine*sine
    y = scalar_t(2)*rho*sine*cosine
    difference = gauge_q*x*y-scalar_t(88)*rho*rho*(measure*integrate(
        anisotropy,zero,a,width,rf,moments,False)-delta*inverse_square)

    # Integral of t(1-t)/r has a single log remainder. Here U=q²-a²
    # stays factored even when q and a round to the same radial value.
    U = width*(q+a)
    denom = scalar_t(2)*a*a+U
    ratio_log = b*b/denom
    if a > zero:
        complement = a*a/denom
        v = U/denom
        pole = scalar_t(2)*complement*(one+v)
        unused,rd = carlson_rf_rd(pole,pole)
        ratio_log *= one-scalar_t(2)*v*complement*rd/scalar_t(3)
    sine2 = sine*sine
    mixed_rational = half*sine2*sine2*(ratio_log-half)
    mixed = half*gauge_q*y*y+scalar_t(44)*rho*rho*(width*mixed_polynomial+mixed_rational)
    h = tensor3()
    if cartesian:
        scale = -scalar_t(88)*rho*measure
        h[0] = scale*integrate(axial,(rho-d)*at_near,a,width,rf,moments,False)
        h[1] = scale*scalar_t(4)*rho*integrate(transverse,zero,a,width,rf,moments,False)
    return tensor3(half*(trace+difference),half*(trace-difference),mixed),h


@wp.func
def disc_tensor(rho: scalar_t, d: scalar_t, kernel: int, nx: scalar_t, ny: scalar_t):
    """Return projected, radial Hessian and gated projected in (xx,yy,xy) order.

    The centre is (-d,0), and the gate is nx*y_x + ny*y_y > 0.
    Homogeneous angular weights e_i e_j turn the volume integrals into
    radial divergence fluxes with primitives k-k(0) and r*k' - k + k(0).
    A cut through the query has zero radial flux through its straight face.
    """
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    pi = scalar_t(wp.pi)
    norm = eval_C_d(2,kernel)
    k0 = eval_k(zero,2,kernel)
    a = wp.abs(rho-d)
    normal_scale = wp.max(wp.abs(nx),wp.abs(ny))
    has_gate = normal_scale > zero
    if has_gate:
        nx = nx/normal_scale
        ny = ny/normal_scale
    if rho == zero:
        return tensor3(),tensor3(),tensor3()
    if d == zero or a >= one:
        upper = eval_k(rho,2,kernel)
        p = pi*norm*(upper-k0)
        radial_limit = pi*norm*(rho*eval_dkdq(rho,2,kernel)-upper+k0)
        if d != zero:
            p = zero
            radial_limit = zero
            if rho > d:
                p = -pi*norm*k0
                radial_limit = -p
        projected = tensor3(p,p,zero)
        restricted = tensor3()
        if has_gate:
            restricted = half*projected
        return projected,tensor3(radial_limit,radial_limit,zero),restricted

    b = rho+d
    span = scalar_t(4)*rho*d
    diameter = scalar_t(2)*wp.min(rho,d)
    centre = wp.max(rho,d)
    nlength = wp.sqrt(nx*nx+ny*ny)
    cut0 = pi
    cut1 = pi
    if has_gate and wp.abs(d*nx) < rho*nlength:
        gx = nx/nlength
        gy = ny/nlength
        level = d*gx/rho
        side = wp.sqrt((one-level)*(one+level))
        e0 = wp.abs(wp.atan2(level*gy+side*gx,level*gx-side*gy))
        e1 = wp.abs(wp.atan2(level*gy-side*gx,level*gx+side*gy))
        cut0 = wp.min(e0,e1)
        cut1 = wp.max(e0,e1)

    layers = kernel_layers(kernel)
    factored = kernel == wp.static(KernelFunctions.Wendland6.value)
    cpoly = moments_t()
    if not factored:
        for i in range(layers.count):
            cpoly += radial_coefficients(layers,i)
        # The combined Core profile is flat at the query.
        cpoly[0] = k0
        cpoly[1] = zero
    layer = layers.count-1

    last_phi = zero
    p_ang, p_xx, p_yy, unused = endpoint(rho,d,a,b,span,a,zero,one,diameter,layers.degree,False,False)
    p_xy = moments_t()
    shell_ang = p_ang
    shell_xx = p_xx
    shell_yy = p_yy
    prefix = tensor3()
    cap_prefix = tensor3()
    cap_angle = p_ang
    cart_hessian = tensor3()
    projected = tensor3()
    radial = tensor3()
    restricted = tensor3()
    # All integration endpoints are the union of the knot and gate cuts.
    for step in range(layers.count+3):
        if last_phi >= pi:
            break
        knot_phi = pi
        rcap = b
        knot_s = one
        knot_c = zero
        if layer >= 0:
            knot = layers.radii[layer]
            if knot <= a:
                if not factored:
                    cpoly -= radial_coefficients(layers,layer)
                layer -= 1
                continue
            if knot < b:
                rcap = knot
                width = (wp.max(knot,wp.min(rho,d))-centre)+wp.min(knot,wp.min(rho,d))
                excess = (centre-knot)+wp.min(rho,d)
                knot_s = wp.sqrt(wp.max(zero,(width/diameter)*((knot+a)/(b+a))))
                knot_c = wp.sqrt(wp.max(zero,(excess/diameter)*((b+knot)/(b+a))))
                knot_phi = scalar_t(2)*wp.atan2(knot_s,knot_c)
        phi = wp.min(knot_phi,wp.min(cut0,cut1))
        s = knot_s
        c = knot_c
        q = rcap
        if phi < knot_phi:
            s = wp.sin(half*phi)
            c = wp.cos(half*phi)
            q = wp.sqrt(a*a+span*s*s)

        e_ang,e_xx,e_yy,e_xy = endpoint(rho,d,a,b,span,q,s,c,diameter,layers.degree,
                                         layer>=0 and not factored,layers.count>1)
        gate_flux = tensor3()
        if factored:
            next_prefix = prefix
            if layer >= 0:
                # q-a stays in product form near the concentric limit.
                width = span*s*s/(q+a)
                margin = (wp.max(one,wp.min(rho,d))-centre)+wp.min(one,wp.min(rho,d))
                tail = wp.max(zero,margin-width)
                next_prefix,cart = wendland6_prefix(rho,d,a,b,q,width,tail,s,c,phi==knot_phi)
                if phi == knot_phi:
                    cap_prefix = next_prefix
                    cap_angle = e_ang
                    cart_hessian = cart
            else:
                next_prefix = cap_prefix-(e_ang-cap_angle)
            gate_flux = next_prefix-prefix
            prefix = next_prefix
        if phi == knot_phi and not factored:
            # The unrestricted tensor closes each radial shell once, so
            # gate cuts cannot change its floating-point contraction order.
            constant = (cpoly[0]-k0)*(e_ang-shell_ang)
            flux = tensor3(constant[0],constant[1],zero)
            rr = -flux
            if layer >= 0:
                for n in range(1,layers.degree+1):
                    v = cpoly[n]*tensor3(e_xx[n]-shell_xx[n],e_yy[n]-shell_yy[n],zero)
                    flux += v
                    rr += scalar_t(n-1)*v
            projected += scalar_t(2)*flux
            radial += scalar_t(2)*rr
            shell_ang = e_ang
            shell_xx = e_xx
            shell_yy = e_yy

        if has_gate and phi > last_phi:
            if not factored:
                gate_flux = (cpoly[0]-k0)*(e_ang-p_ang)
                if layer >= 0:
                    for n in range(1,layers.degree+1):
                        gate_flux += cpoly[n]*tensor3(e_xx[n]-p_xx[n],e_yy[n]-p_yy[n],e_xy[n]-p_xy[n])
            mid = half*(phi+last_phi)
            xx = (rho-d)-scalar_t(2)*rho*wp.sin(half*mid)*wp.sin(half*mid)
            yy = rho*wp.sin(mid)
            if nx*xx+ny*yy > zero:
                restricted += gate_flux
            if nx*xx-ny*yy > zero:
                restricted += tensor3(gate_flux[0],gate_flux[1],-gate_flux[2])

        last_phi = phi
        p_ang = e_ang
        p_xx = e_xx
        p_yy = e_yy
        p_xy = e_xy
        if phi == cut0:
            cut0 = pi
        if phi == cut1:
            cut1 = pi
        if phi == knot_phi and layer >= 0:
            if not factored:
                cpoly -= radial_coefficients(layers,layer)
            layer -= 1
            if layer < 0:
                cpoly = moments_t()
    if factored:
        projected = scalar_t(2)*tensor3(prefix[0],prefix[1],zero)
        radial = tensor3(cart_hessian[0]-projected[1],cart_hessian[1]-projected[0],zero)
    return norm*projected,norm*radial,norm*restricted


@wp.func
def write_tensor(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t),
                 i: int, kernel: int):
    nx = scalar_t(3)/scalar_t(5)
    ny = scalar_t(4)/scalar_t(5)
    if chart.shape[1] >= 5:
        nx = chart[i,3]
        ny = chart[i,4]
    p,h,g = disc_tensor(chart[i,0],chart[i,1],kernel,nx,ny)
    for j in range(3):
        out[i,j] = p[j]
        out[i,3+j] = h[j]
        out[i,6+j] = g[j]


@wp.kernel(enable_backward=False)
def measure_tensor(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    write_tensor(chart,out,i,int(chart[i,2]))


def measurement_kernel(name):
    """Compile one profile entry so benchmark resources reflect that profile."""
    kernel = KernelFunctions[name].value

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        write_tensor(chart,out,wp.tid(),wp.static(kernel))

    return measure
