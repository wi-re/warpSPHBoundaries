"""Nearest wall contact on a body set's world geometry.

Queries are wrapped into the domain. A compact geometry is tested at its
neighbouring whole-period images; the support-to-period rule makes the nearest
image unique. Each world geometry writes or improves the caller's results:
smallest absolute distance wins, then the lower body id. Distance is positive
in fluid and the normal points into fluid. The wall velocity is the body's
rigid velocity at the contact point, v + omega x (p - c).
"""
from functools import lru_cache

import warp as wp

from .wp_func import functions


@lru_cache(None)
def kernels(precision, kind, indexed, outside):
    api = functions(precision)
    real, vec = api.real, api.vec
    if kind == 'discs':
        from ._disc_circle import circle_functions
        circle = circle_functions(precision)
        hypot, signed_distance, overlap, contains = (circle.distance, circle.signed_distance,
                                                     circle.overlap, circle.contains_support)
    else:
        from ._device_polygon import closest_contact_function
        closest = closest_contact_function(precision, indexed, True)

    from ._device_periodic_contact import kernels as periodic_contact
    from ._periodic_images import image_iterator
    closest_tile = periodic_contact(precision, indexed).closest
    next_image = image_iterator(precision)

    @wp.func
    def nearest(x: vec, facets: wp.array2d(dtype=vec), sides: wp.array(dtype=int), pivots: wp.array(dtype=int),
                centers: wp.array(dtype=vec), radii: wp.array(dtype=real)):
        # Signed distance (positive in fluid), fluid normal, feature row, contact point.
        if wp.static(kind == 'discs'):
            best = real(wp.inf)
            radial = real(0)
            row = int(-1)
            for e in range(radii.shape[0]):
                d = hypot(x, centers[e])
                candidate = signed_distance(x, centers[e], radii[e], d)
                if wp.abs(candidate) < wp.abs(best):
                    best = candidate
                    row = e
                    radial = d
            n = vec(real(1), real(0), real(0))
            point = x
            if row >= 0:
                c = centers[row]
                if radial > real(0):
                    n = vec((x[0]-c[0])/radial, (x[1]-c[1])/radial, real(0))
                point = c + radii[row]*n
                if wp.static(outside):
                    best = -best
                    n = -n
            return best, n, row, point
        else:
            best, n, row, point = closest(x, facets, sides, pivots, wp.static(outside), True, 0, 0)
            return best, n, row, point

    @wp.kernel(module='unique', enable_backward=False)
    def contact(q: wp.array(dtype=vec), h: wp.array(dtype=real), facets: wp.array2d(dtype=vec),
                sides: wp.array(dtype=int), pivots: wp.array(dtype=int), centers: wp.array(dtype=vec),
                radii: wp.array(dtype=real), periods: wp.array(dtype=vec), owner: wp.array(dtype=int),
                body_first: wp.array(dtype=int), centres: wp.array2d(dtype=real), linear: wp.array2d(dtype=real),
                angular: wp.array(dtype=real), source_status: wp.array(dtype=int), first: bool,
                status: wp.array(dtype=int), distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
                feature: wp.array(dtype=int), body: wp.array(dtype=int), velocity: wp.array(dtype=vec),
                image: wp.array(dtype=vec), solid_support: wp.array(dtype=bool)):
        i = wp.tid()
        if source_status[0] != 0:
            if i == 0:
                wp.atomic_max(status, 0, source_status[0])
            return
        if status[0] != 0:
            return
        best = real(wp.inf)
        n = vec(real(0))
        row = int(-1)
        b = int(-1)
        point = vec(real(0))
        shift = vec(real(0))
        valid, index, s = next_image(q[i], periods, wp.vec2i(0), True)
        while valid:
            d, m, r, p = nearest(q[i]-s, facets, sides, pivots, centers, radii)
            if r >= 0:
                element = r
                if wp.static(indexed):
                    element = sides[r]//3
                candidate = owner[element]
                if wp.abs(d) < wp.abs(best) or (wp.abs(d) == wp.abs(best) and candidate < b):
                    best, n, row, point, shift, b = d, m, r, p, s, candidate
            valid, index, s = next_image(q[i], periods, index, False)
        if row < 0 or not wp.isfinite(best):
            wp.atomic_max(status, 0, 4)
            return
        if not first:
            if wp.abs(best) > wp.abs(distance[i]) or (wp.abs(best) == wp.abs(distance[i]) and b >= body[i]):
                return
        distance[i] = best
        normal[i] = n
        feature[i] = row - body_first[b]
        body[i] = b
        image[i] = shift
        lever = vec(point[0]-centres[b, 0], point[1]-centres[b, 1], real(0))
        velocity[i] = vec(linear[b, 0]-angular[b]*lever[1], linear[b, 1]+angular[b]*lever[0], real(0))
        if not wp.isfinite(velocity[i]) or not wp.isfinite(n):
            wp.atomic_max(status, 0, 6)
        if solid_support.shape[0] > 0:
            if wp.static(kind == 'discs'):
                if wp.static(outside):
                    solid_support[i] = not contains(q[i]-shift, centers[row], radii[row], h[i])
                else:
                    solid_support[i] = overlap(q[i]-shift, centers[row], h[i], radii[row])
            else:
                solid_support[i] = best < h[i]

    @wp.kernel(module='unique', enable_backward=False)
    def gate(status: wp.array(dtype=int), distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
             feature: wp.array(dtype=int), body: wp.array(dtype=int), velocity: wp.array(dtype=vec),
             image: wp.array(dtype=vec), solid_support: wp.array(dtype=bool)):
        i = wp.tid()
        if status[0] != 0:
            distance[i] = real(wp.nan)
            normal[i] = vec(real(wp.nan))
            feature[i] = -1
            body[i] = -1
            velocity[i] = vec(real(wp.nan))
            image[i] = vec(real(wp.nan))
            solid_support[i] = False

    @wp.kernel(module='unique', enable_backward=False)
    def tile(q: wp.array(dtype=vec), h: wp.array(dtype=real), facets: wp.array2d(dtype=vec),
             sides: wp.array(dtype=int), pivots: wp.array(dtype=int), cut: wp.array(dtype=vec),
             marks: wp.array(dtype=int), label: int, first: bool,
             source_status: wp.array(dtype=int), status: wp.array(dtype=int), distance: wp.array(dtype=real),
             normal: wp.array(dtype=vec), feature: wp.array(dtype=int), body: wp.array(dtype=int),
             velocity: wp.array(dtype=vec), image: wp.array(dtype=vec), solid_support: wp.array(dtype=bool)):
        i = wp.tid()
        if source_status[0] != 0:
            if i == 0:
                wp.atomic_max(status, 0, source_status[0])
            return
        if status[0] != 0:
            return
        d, n, edge, folded, relative = closest_tile(q[i], facets, sides, pivots, cut, marks, wp.static(outside))
        if edge < 0 or not wp.isfinite(d):
            wp.atomic_max(status, 0, 4)
            return
        if not first:
            if wp.abs(d) > wp.abs(distance[i]) or (wp.abs(d) == wp.abs(distance[i]) and label >= body[i]):
                return
        distance[i] = d
        normal[i] = n
        feature[i] = edge
        body[i] = label
        velocity[i] = vec(real(0))
        image[i] = vec(real(0))
        solid_support[i] = d < h[i]

    return contact, gate, tile
