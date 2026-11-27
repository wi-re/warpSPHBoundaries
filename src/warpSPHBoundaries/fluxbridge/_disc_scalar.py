"""Unit-support circular mass flux and its selected-precision arc seeds."""
from functools import lru_cache
from math import pi

import warp as wp

from ._disc_tail import tail_function
from .wp_func import functions


@lru_cache(None)
def elliptic_seeds(precision, *, separate=False):
    """The coupled Carlson seeds shared across circular fluxes."""
    real = functions(precision).real
    tolerance = .001 if precision == 'float32' else .00001
    pair = wp.vec2 if precision == 'float32' else wp.vec2d

    @wp.func
    def odd_seeds(sine: real, cosine: real, gap2: real, scale: real):
        # Carlson RF and RD share the same three square roots at each duplication.
        x = gap2*cosine*cosine
        y = gap2+scale*sine*sine
        z = gap2
        factor = real(1)
        accumulated = real(0)
        result = pair(real(wp.nan))
        for step in range(24):
            f = (x+y+z)/real(3)
            d = (x+y+real(3)*z)/real(5)
            fx = real(1)-x/f
            fy = real(1)-y/f
            fz = real(1)-z/f
            dx = real(1)-x/d
            dy = real(1)-y/d
            dz = real(1)-z/d
            ef = wp.max(wp.abs(fx),wp.max(wp.abs(fy),wp.abs(fz)))
            ed = wp.max(wp.abs(dx),wp.max(wp.abs(dy),wp.abs(dz)))
            if wp.max(ef,ed)<real(tolerance):
                rf = (real(1)+(fx*fx+fy*fy+fz*fz)/real(20))/wp.sqrt(f)
                rd = real(3)*accumulated+factor*(real(1)+real(wp.static(3.0/28.0))*(dx*dx+dy*dy+real(3)*dz*dz))/(d*wp.sqrt(d))
                if wp.static(separate):
                    result = pair(rf,gap2*rd)
                else:
                    result = pair(real(2)*sine*rf, real(2)*sine*(gap2*rf+scale*sine*sine*(gap2*rd)/real(3)))
                break
            sx = wp.sqrt(x)
            sy = wp.sqrt(y)
            sz = wp.sqrt(z)
            lam = sx*sy+sz*(sx+sy)
            accumulated += factor/(sz*(z+lam))
            factor *= real(.25)
            x = (x+lam)*real(.25)
            y = (y+lam)*real(.25)
            z = (z+lam)*real(.25)
        return result

    return odd_seeds


@lru_cache(None)
def short_arc_function(precision, length, endpoint=1.):
    api = functions(precision)
    real = api.real
    powers_t = wp.types.vector(length=length, dtype=real)
    limit = 96 if precision == 'float32' else 46
    cutoff = 1e-9 if precision == 'float32' else 1e-18

    @wp.func
    def short_arc(z:real, gap:real, scale:real):
        eta = z*z/scale
        gap2 = gap*gap
        coefficient = real(1)
        eta_power = real(1)
        lower = real(0)
        if gap>real(0):
            lower = api.asinh(z/gap)
        total = powers_t(real(0))
        j = int(0)
        while j<wp.static(limit):
            if j>0:
                lower = (z/scale*eta_power*real(endpoint)-real(2*j-1)*(gap2/scale)*lower)/real(2*j)
                eta_power *= eta
            numerator = z*eta_power
            even = numerator/real(2*j+1)
            odd = lower
            total[0] += coefficient*even
            for k in range(1,wp.static(length)):
                boundary = numerator*real(wp.static(endpoint**k))
                if wp.static(k%2==1):
                    odd = (boundary+real(wp.static(k))*gap2*odd)/(real(2*j)+real(wp.static(k+1)))
                    total[k] += coefficient*odd
                else:
                    even = (boundary+real(wp.static(k))*gap2*even)/(real(2*j)+real(wp.static(k+1)))
                    total[k] += coefficient*even
            if eta_power<real(cutoff):
                break
            coefficient *= real(2*j+1)/real(2*j+2)
            j += 1
        return total*(real(2)/wp.sqrt(scale))

    return short_arc


@lru_cache(None)
def mass_function(precision, *, cubic_basis=False):
    api = functions(precision)
    real = api.real
    tail = (tail_function(precision,cubic_basis=True,exterior_degree=96 if precision=='float32' else None)
            if cubic_basis else tail_function(precision))
    if precision == 'float32' and not cubic_basis:
        # The regular flux subtracts large circle terms for this exterior
        # band. Continue the support expansion using its exact pole.
        from ._disc_deep_tail import pole_function
        moderate_tail = tail_function(precision, exterior_degree=88)
        extended_tail = tail_function(precision, exterior_degree=160)
        deep_tail = pole_function()
    tail_depth = (.625 if cubic_basis else .5) if precision == 'float32' else .25
    pair = wp.vec2 if precision == 'float32' else wp.vec2d
    fma_source = 'return ::fmaf(a,b,c);' if precision == 'float32' else 'return ::fma(a,b,c);'

    @wp.func_native(fma_source)
    def fma(a:real,b:real,c:real)->real: ...

    odd_seeds = elliptic_seeds(precision)

    coefficients = (1,-3,3,-1) if cubic_basis else (1,0,-10,20,-15,4)
    length, normalization = len(coefficients), 10. if cubic_basis else 7.
    # The local arc powers are shared across the polynomial flux terms.
    powers_t = wp.types.vector(length=length+2, dtype=real)

    short_arc = short_arc_function(precision,length+2)

    @wp.func
    def mass(radius:real, distance:real):
        if not wp.isfinite(radius) or not wp.isfinite(distance) or radius<=real(0) or distance<real(0):
            return real(wp.nan)
        gap = wp.abs(distance-radius)
        depth = real(1)-gap
        if wp.min(distance,radius) < real(.5)*wp.max(distance,radius):
            # Preserve the smaller input in a near-tangent difference.
            depth = (real(1)-wp.max(distance,radius))+wp.min(distance,radius)
        if depth <= real(0):
            if radius > distance:
                return real(1)
            return real(0)
        if distance==real(0):
            if depth <= real(.5):
                depth2 = depth*depth
                if wp.static(cubic_basis):
                    return real(1)-depth2*depth2*fma(real(-4),depth,real(5))
                return real(1)-real(14)*depth2*depth2*depth*(
                    real(1)-real(1.5)*depth+real(wp.static(4.0/7.0))*depth2)
            total = real(0)
            for k in range(wp.static(length)):
                total += real(wp.static(2*normalization*coefficients[k]))*wp.pow(radius,real(wp.static(k+2)))/real(wp.static(k+2))
            return total
        if depth <= real(tail_depth):
            return tail(radius,distance,gap,depth)
        if wp.static(precision == 'float32' and not cubic_basis):
            if distance >= radius:
                if gap >= real(.37):
                    return moderate_tail(radius,distance,gap,depth)
                if gap >= real(.31):
                    return extended_tail(radius,distance,gap,depth)
                extent = depth*(real(1)+gap)
                scale = real(4)*radius*distance
                if scale*real(.4) < extent and (gap >= real(.11) or distance+radius >= real(.9)):
                    return deep_tail(radius,distance,gap,depth)
        kappa = (radius-distance)*(radius+distance)
        scale = real(4)*distance*radius
        mean2 = gap*gap+scale*real(.5)
        phi = real(pi)
        theta = real(0)
        eta = real(1)
        half_sine = real(1)
        half_cosine = real(0)
        sine_flux = real(0)
        endpoint = distance+radius
        z = real(0)
        far_gap = (wp.max(distance,radius)-real(1))+wp.min(distance,radius)
        if far_gap>real(0):
            z = wp.sqrt((real(1)-gap)*(real(1)+gap))
            far = wp.sqrt(far_gap*(endpoint+real(1)))
            phi = real(2)*wp.atan2(z,far)
            theta = wp.atan2(z*far,real(1)-kappa)
            eta = z*z/scale
            inv_span = real(1)/wp.sqrt(scale)
            half_sine = z*inv_span
            half_cosine = far*inv_span
            sine_flux = real(2)*z*far
            endpoint = real(1)
        powers = powers_t(real(0))
        short_arc_limit = real(.375)
        if wp.static(precision == 'float32'):
            if distance >= radius:
                short_arc_limit = real(.82)
        if eta<=short_arc_limit and gap*gap<=scale:
            powers = short_arc(z,gap,scale)
        else:
            powers[0] = phi
            jm1 = real(0)
            if gap>real(0):
                seeds = odd_seeds(half_sine,half_cosine,gap*gap,scale)
                jm1 = seeds[0]
                powers[1] = seeds[1]
            else:
                powers[1] = real(4)*radius*half_sine*half_sine/(real(1)+half_cosine)
            endpoint_power = real(1)
            for k in range(wp.static(length)):
                lower = real(0)
                if wp.static(k==1):
                    lower = -kappa*kappa*jm1
                elif wp.static(k>=2):
                    lower = -real(wp.static(float(k)))*kappa*kappa*powers[wp.static(k-2)]
                flux = fma(-sine_flux,endpoint_power,lower)
                powers[wp.static(k+2)] = fma(real(wp.static(2*(k+1)))*mean2,powers[k],flux)/real(wp.static(k+2))
                endpoint_power *= endpoint
        solid = real(0)
        for k in range(wp.static(length)):
            weight = real(wp.static(coefficients[k]/(k+2)))
            solid = fma(weight,fma(kappa,powers[k],powers[wp.static(k+2)]),solid)
        return fma(real(wp.static(normalization)),solid,theta)/real(pi)
    return mass


@lru_cache(None)
def cubic_mass_functions(precision):
    real = functions(precision).real
    from ._disc_circle import circle_functions
    fma = circle_functions(precision).fma
    basis = mass_function(precision,cubic_basis=True)
    tail = tail_function(precision,cubic_basis=True,exterior_degree=96 if precision=='float32' else None)

    @wp.func
    def mass(radius:real,distance:real):
        full = basis(radius,distance)
        inner = basis(real(2)*radius,real(2)*distance)
        return fma(real(8),full,-inner)/real(7)

    @wp.func
    def exterior(radius:real,distance:real,gap:real,depth:real):
        # The physical exterior depth is supplied by the Cartesian chart.
        full = tail(radius,distance,gap,depth)
        inner = real(0.)
        inner_depth = real(2.)*depth-real(1.)
        if inner_depth>real(0.):
            inner = tail(real(2.)*radius,real(2.)*distance,real(2.)*gap,inner_depth)
        return fma(real(8),full,-inner)/real(7)

    return mass,exterior


def exterior_depth_function(precision):
    """Unit-support exterior depth from the physical circle equation."""
    return _cartesian_depth_function(precision, True)


def surface_gap_function(precision):
    """FP32 signed distance to the physical disc surface in support units."""
    return _cartesian_depth_function(precision, False)


@lru_cache(None)
def _cartesian_depth_function(precision, exterior):
    api = functions(precision)
    real, vec = api.real, api.vec
    minimum_cell = 1.401298464324817e-45 if precision=='float32' else 5e-324
    fma_source = 'return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);'

    @wp.func_native(fma_source)
    def fma(a: real, b: real, c: real) -> real: ...

    @wp.func
    def offset(p: real, c: real, vertex: real):
        # Coordinate relative to a cell vertex on the circle stencil. First
        # subtract nearby world points, or the vertex from the larger endpoint.
        if (p >= real(0)) == (c >= real(0)) and wp.min(wp.abs(p),wp.abs(c)) >= real(.5)*wp.max(wp.abs(p),wp.abs(c)):
            return (p-c)-vertex
        if wp.abs(p) >= wp.abs(c):
            return (p-vertex)-c
        return (-c-vertex)+p

    @wp.func
    def depth(q: vec, center: vec, r: real, h: real, d: real):
        # Evaluate the circle equation about a nearby Cartesian cell vertex.
        # In units of the binary cell width the vertex indices and their
        # squares are small exact integers. Only the local linear/quadratic
        # terms round. No division by a nearly zero lens depth is required.
        large = r
        small = real(0)
        if wp.static(exterior):
            large = wp.max(r,h)
            small = wp.min(r,h)
        cell = wp.max(real(wp.static(minimum_cell)),
                      wp.pow(real(2),wp.floor(wp.log2(large))-real(8)))
        reach = wp.round(large/cell+small/cell)
        x = wp.round((q[0]-center[0])/cell)
        y = wp.round((q[1]-center[1])/cell)
        dr = (large/cell-reach)+small/cell
        dx = offset(q[0],center[0],x*cell)/cell
        dy = offset(q[1],center[1],y*cell)/cell
        power = reach*reach-x*x-y*y
        power = fma(dr,real(2)*reach,power)
        power = fma(dx,-real(2)*x,power)
        power = fma(dy,-real(2)*y,power)
        power = fma(dr,dr,power)
        power = fma(dx,-dx,power)
        power = fma(dy,-dy,power)
        if wp.static(exterior):
            if power <= real(0):
                return real(0)
            # ((r+h)^2-d^2)/(h*(r+h+d)) is the unit-support overlap depth.
            return power/((h/cell)*(r/cell+h/cell+d/cell))
        # (d^2-r^2)/(h*(r+d)) retains the signed wall gap near the surface.
        return -power/((h/cell)*(r/cell+d/cell))

    return depth


@lru_cache(None)
def elliptic_arc_powers(precision,count):
    """Integrate powers of radius on a circular arc from its nearest point."""
    from ._disc_circle import circle_functions
    real=functions(precision).real
    fma=circle_functions(precision).fma
    power_vector=wp.types.vector(length=count,dtype=real)
    elliptic=elliptic_seeds(precision)
    @wp.func
    def powers(gap:real,scale:real,endpoint:real,sine:real,cosine:real):
        result=power_vector(real(0.))
        g2=gap*gap
        sine2=sine*sine
        result[0]=real(2.)*wp.atan2(sine,cosine)
        inverse=real(0.)
        if gap>real(0.):
            initial=elliptic(sine,cosine,g2,scale)
            inverse=initial[0]
            result[1]=initial[1]
        else:
            result[1]=real(2.)*wp.sqrt(scale)*sine2/(real(1.)+cosine)
        mean=fma(real(.5),scale,g2)
        kappa2=g2*(g2+scale)
        boundary=real(2.)*scale*sine*cosine
        for j in range(wp.static(count-2)):
            earlier=real(0.)
            if wp.static(j==1):
                earlier=inverse
            elif wp.static(j>=2):
                earlier=result[wp.static(j-2)]
            term=fma(-real(wp.static(j))*kappa2,earlier,-boundary)
            result[wp.static(j+2)]=fma(real(wp.static(2*j+2))*mean,result[j],term)/real(wp.static(j+2))
            boundary*=endpoint
        return result,inverse
    return powers
