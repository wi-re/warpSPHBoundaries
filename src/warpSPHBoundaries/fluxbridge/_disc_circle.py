"""Shared selected-type circle distance and containment."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .wp_func import functions


@lru_cache(None)
def circle_functions(precision):
    api = functions(precision)
    real, vec = api.real, api.vec
    exponent = 62 if precision=='float32' else 510
    square_min, square_max = 2.0**-exponent, 2.0**exponent
    fma_source = 'return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);'

    @wp.func_native(fma_source)
    def fma(a: real, b: real, c: real) -> real: ...

    @wp.func
    def contains_support(q: vec, center: vec, r: real, h: real):
        dx = wp.abs(q[0]-center[0])
        dy = wp.abs(q[1]-center[1])
        major, minor = wp.max(dx,dy), wp.min(dx,dy)
        gap = (r-major)-h
        if gap < real(0):
            return False
        if minor == real(0):
            return True
        if gap == real(0):
            return False

        # Factor (r-h)^2 - major^2 before comparing against minor^2.
        span = (r-h)+major
        if r < real(square_min) or r > real(square_max):
            gap = gap/r
            span = real(1)-h/r+major/r
            minor = minor/r
        left, right = gap*span, minor*minor
        if left == right:
            # Resolve a rounded tie while including exact internal tangency.
            return fma(gap,span,-left) >= fma(minor,minor,-left)
        return left > right

    @wp.func
    def distance(a: vec, b: vec):
        dx = wp.abs(a[0]-b[0])
        dy = wp.abs(a[1]-b[1])
        major = wp.max(dx,dy)
        minor = wp.min(dx,dy)
        if minor == real(0) or not wp.isfinite(major):
            return major
        # Scale before squaring, including for geometry outside the ratio gate.
        ratio = minor/major
        return major*wp.sqrt(real(1)+ratio*ratio)

    @wp.func
    def signed_distance(q:vec,c:vec,r:real,d:real):
        gap = d-r
        if wp.abs(gap) < real(.25)*r:
            x,y = wp.abs(q[0]-c[0]),wp.abs(q[1]-c[1])
            major,minor = wp.max(x,y),wp.min(x,y)
            if minor == real(0.):
                return major-r
            # The factored physical form preserves exact oblique circles.
            # Normalize only when squared physical lengths may overflow or underflow.
            if r >= real(square_min) and r <= real(square_max):
                return fma(major-r,major+r,minor*minor)/(d+r)
            side = (major-r)/r
            normal = minor/r
            residual = fma(side,real(1.)+major/r,normal*normal)
            gap = (residual/(real(1.)+d/r))*r
        return gap

    @wp.func
    def positive_disc_product(a:real,b:real,c:real):
        left=a*b;right=c*c
        if left==right:
            # Translate both products by their common rounded value.
            # Strict comparison still excludes an exact tangent.
            return fma(a,b,-left)>fma(c,c,-left)
        return left>right

    @wp.func
    def disc_overlap(p: vec,center: vec,h: real,radius: real):
        large=wp.max(h,radius);small=wp.min(h,radius)
        x=wp.abs(p[0]-center[0]);y=wp.abs(p[1]-center[1])
        if not wp.isfinite(x) or not wp.isfinite(y):
            # Scale first if a world-space difference overflows.
            x=wp.abs(p[0]/large-center[0]/large)
            y=wp.abs(p[1]/large-center[1]/large)
            small=small/large;large=real(1)
        major=wp.max(x,y);minor=wp.min(x,y)
        gap=(large-major)+small
        if gap<=real(0):return False
        # Factor (h+R)^2-major^2 before comparing to minor^2.
        # This preserves the small radius near axial tangency.
        if minor==real(0):return True
        if large>=real(square_min) and large<=real(square_max):
            # Avoid introducing rounding from divisions for ordinary scales.
            return positive_disc_product(gap,(large+major)+small,minor)
        # Normalize the nonnegative products when their scale is extreme.
        scaled_gap=gap/large
        if not wp.isfinite(gap):scaled_gap=(large-major)/large+small/large
        scaled_minor=minor/large
        return positive_disc_product(scaled_gap,real(1)+small/large+major/large,scaled_minor)

    @wp.func
    def directional_speed(q: vec, center: vec, radius: real, h: real, velocity: vec):
        """Supremum of |v.e| over directions to the occupied disc within h."""
        d = distance(q, center)
        gap = signed_distance(q, center, radius, d)
        if gap >= h:
            return real(0)
        speed = wp.length(velocity)
        if gap <= real(0):
            return speed
        axis = (center-q)/d
        parallel = wp.abs(wp.dot(velocity, axis))
        tangent = wp.abs(fma(velocity[0], axis[1], -velocity[1]*axis[0]))
        # The cone ends at the tangent to the disc, or at the intersection
        # of its rim with the support circle when the tangent is out of reach.
        a, b = gap/h, (d+radius)/h
        sine, cosine = real(0), real(0)
        if a*b <= real(1):
            sine = radius/d
            cosine = wp.sqrt(a*b)*(h/d)
        else:
            scale = real(.5)*(h/d)
            cosine = scale*fma(a, b, real(1))
            sine = scale*wp.sqrt((real(1)-a)*(real(1)+a)*(b-real(1))*(b+real(1)))
        if parallel*sine >= tangent*cosine:
            return speed
        return wp.min(speed, fma(parallel, cosine, tangent*sine))

    @wp.func
    def exterior_directional_speed(q: vec, center: vec, radius: real, h: real, velocity: vec):
        if contains_support(q,center,radius,h):
            return real(0.)
        speed = distance(velocity,vec(real(0.)))
        d = distance(q,center)
        if radius <= h or d == real(0.) or d >= radius:
            return speed
        # Within a convex cavity a ray reaches solid by h exactly when its
        # endpoint lies on or beyond the circle. The cone is about q-centre.
        cosine = real(0.)
        if h > real(.5)*radius:
            cosine = real(.5)*fma((radius-h)/d,radius/h+real(1.),-d/h)
        else:
            gap = signed_distance(q,center,radius,d)
            cosine = real(.5)*fma(-gap/h,radius/d+real(1.),-h/d)
        if cosine <= real(0.):
            return speed
        cosine = wp.min(real(1.),cosine)
        sine = wp.sqrt((real(1.)-cosine)*(real(1.)+cosine))
        axis = (q-center)/d
        parallel = wp.abs(wp.dot(velocity,axis))
        tangent = wp.abs(fma(velocity[0],axis[1],-velocity[1]*axis[0]))
        if parallel*sine >= tangent*cosine:
            return speed
        return wp.min(speed,fma(parallel,cosine,tangent*sine))

    return SimpleNamespace(fma=fma, contains_support=contains_support, distance=distance,
                           signed_distance=signed_distance,overlap=disc_overlap,
                           directional_speed=directional_speed,exterior_directional_speed=exterior_directional_speed)
