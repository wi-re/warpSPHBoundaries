"""Closest authored-circle contact for canonical batches."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._disc_circle import circle_functions
from .wp_func import functions


@lru_cache(None)
def kernels(precision, check_world=False, periodic_images=False, outside=False):
    from warpSPHCore.math.wp_distance import _modulo_distance_value,project_mod

    api = functions(precision)
    real, vec = api.real,api.vec
    circle = circle_functions(precision)
    hypot,signed_distance,overlap = circle.distance,circle.signed_distance,circle.overlap
    contains = circle.contains_support

    @wp.func
    def closest(q:vec, centers:wp.array(dtype=vec), radii:wp.array(dtype=real)):
        distance = real(wp.inf)
        radial_distance = real(0.)
        feature = int(-1)
        for row in range(radii.shape[0]):
            center,radius = centers[row],radii[row]
            d = hypot(q,center)
            candidate = signed_distance(q,center,radius,d)
            if wp.abs(candidate)<wp.abs(distance):
                distance = candidate
                feature = row
                radial_distance = d
        normal = vec(real(1.),real(0.),real(0.))
        if feature >= 0 and radial_distance > real(0.):
            c = centers[feature]
            normal = vec((q[0]-c[0])/radial_distance,(q[1]-c[1])/radial_distance,real(0.))
        return distance,normal,feature

    @wp.kernel(module='unique',enable_backward=False)
    def local(q:wp.array(dtype=vec), h:wp.array(dtype=real), centers:wp.array(dtype=vec),
              radii:wp.array(dtype=real), status:wp.array(dtype=int), distance:wp.array(dtype=real),
              normal:wp.array(dtype=vec), feature:wp.array(dtype=int), solid:wp.array(dtype=bool)):
        i = wp.tid()
        if status[0] != 0:
            return
        d,n,owner = closest(q[i],centers,radii)
        if owner < 0 or not wp.isfinite(d):
            wp.atomic_max(status,0,4)
            return
        distance[i] = -d if wp.static(outside) else d
        normal[i] = -n if wp.static(outside) else n
        feature[i] = owner
        if solid.shape[0]:
            if wp.static(outside):
                solid[i] = not contains(q[i],centers[owner],radii[owner],h[i])
            else:
                solid[i] = overlap(q[i],centers[owner],h[i],radii[owner])

    @wp.kernel(module='unique',enable_backward=False)
    def gate_local(status:wp.array(dtype=int),distance:wp.array(dtype=real),normal:wp.array(dtype=vec),
                   feature:wp.array(dtype=int),solid:wp.array(dtype=bool)):
        i = wp.tid()
        if status[0] != 0:
            distance[i] = real(wp.nan)
            normal[i] = vec(real(wp.nan))
            feature[i] = -1
            if solid.shape[0]:
                solid[i] = False

    return SimpleNamespace(local=local,gate_local=gate_local)
