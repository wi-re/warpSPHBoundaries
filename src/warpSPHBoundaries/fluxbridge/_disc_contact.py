"""Closest authored-circle contact for canonical batches."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._disc_circle import circle_functions
from ._resident_search import frame_kernels
from .wp_func import functions


@lru_cache(None)
def kernels(precision, check_world=False, periodic_images=False, outside=False):
    from warpSPHCore.math.wp_distance import _modulo_distance_value,project_mod

    api = functions(precision)
    real, vec = api.real,api.vec
    circle = circle_functions(precision)
    hypot,signed_distance,overlap = circle.distance,circle.signed_distance,circle.overlap
    contains = circle.contains_support
    frame = frame_kernels(precision,2,periodic_images)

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

    @wp.kernel(module='unique',enable_backward=False)
    def rigid(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
              frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),world:wp.array2d(dtype=real),
              low:wp.array(dtype=real),high:wp.array(dtype=real),periodic:wp.array(dtype=bool),
              domain_low:wp.array(dtype=real),domain_high:wp.array(dtype=real),domain_periodic:wp.array(dtype=bool),
              common_h:wp.array(dtype=real),linear:wp.array(dtype=real),angular:wp.array(dtype=real),label:int,
              first:bool,source_status:wp.array(dtype=int),status:wp.array(dtype=int),distance:wp.array(dtype=real),
              normal:wp.array(dtype=vec),feature:wp.array(dtype=int),point:wp.array(dtype=vec),
              velocity:wp.array(dtype=vec),ids:wp.array(dtype=int),solid:wp.array(dtype=bool),translation:wp.array(dtype=vec)):
        i = wp.tid()
        valid = wp.isfinite(linear[0]) and wp.isfinite(linear[1]) and wp.isfinite(angular[0])
        if not valid or source_status[0] != 0:
            if i == 0:
                if not valid:
                    wp.atomic_max(status,0,4)
                wp.atomic_max(status,0,source_status[0])
            if first and i < h.shape[0]:
                distance[i] = real(wp.inf)
            return
        if wp.static(periodic_images):
            if i==0:
                for axis in range(2):
                    if periodic[axis]!=domain_periodic[axis] or (periodic[axis] and (
                            low[axis]!=domain_low[axis] or high[axis]!=domain_high[axis])):
                        wp.atomic_max(status,0,5)
        if i >= h.shape[0]:
            return
        query=vec(real(0.))
        if q.shape[0]:
            query=q[i]
        if wp.static(check_world):
            x = vec(world[i,0],world[i,1],real(0.))
            expected = frame.local(x,frame_center,rotation,low,high,periodic)
            if not wp.isfinite(expected) or h[i] != common_h[i] or (q.shape[0] and (
                    query[0] != expected[0] or query[1] != expected[1])):
                wp.atomic_max(status,0,5)
                if first:
                    distance[i] = real(wp.inf)
                return
            query=expected
        d,n,owner = closest(query,centers,radii)
        base=query
        image,delta=vec(real(0.)),vec(real(0.))
        if wp.static(periodic_images):
            offset=vec(real(0.))
            bound=vec(real(wp.inf))
            for axis in range(2):
                if periodic[axis]:
                    period=high[axis]-low[axis]
                    wrapped=project_mod(world[i,axis],low[axis],high[axis])
                    delta[axis]=_modulo_distance_value(wrapped,frame_center[axis],True,low[axis],high[axis])
                    offset[axis]=wp.where(delta[axis]<real(0.),-period,period)
                    bound[axis]=period*real(.5)-wp.abs(delta[axis])
            # Compactness is enforced by search. Along either axis, only the
            # neighbouring image on the query side can improve the distance.
            for mask in range(1,4):
                shift=vec(real(0.))
                possible=bool(True)
                for axis in range(2):
                    if mask&(1<<axis):
                        possible=possible and periodic[axis] and bound[axis]<wp.abs(d)
                        shift[axis]=offset[axis]
                if possible:
                    shifted=base
                    for axis in range(2):
                        shifted[axis]-=rotation[0,axis]*shift[0]+rotation[1,axis]*shift[1]
                    nd,nn,nowner=closest(shifted,centers,radii)
                    if wp.abs(nd)<wp.abs(d):
                        d,n,owner=nd,nn,nowner
                        query,image=shifted,shift
        if owner < 0 or not wp.isfinite(d):
            wp.atomic_max(status,0,4)
            if first:
                distance[i] = real(wp.inf)
            return
        hit = centers[owner]+radii[owner]*n
        ray = vec(rotation[0,0]*n[0]+rotation[0,1]*n[1],rotation[1,0]*n[0]+rotation[1,1]*n[1],real(0.))
        lever = vec(rotation[0,0]*hit[0]+rotation[0,1]*hit[1],
                    rotation[1,0]*hit[0]+rotation[1,1]*hit[1],real(0.))
        at = vec(frame_center[0]+lever[0],frame_center[1]+lever[1],real(0.))
        if wp.static(periodic_images):
            for axis in range(2):
                if periodic[axis]:
                    at[axis]=world[i,axis]+(lever[axis]+image[axis]-delta[axis])
        speed = vec(linear[0]-angular[0]*lever[1],linear[1]+angular[0]*lever[0],real(0.))
        if not wp.isfinite(at) or not wp.isfinite(ray) or not wp.isfinite(speed):
            wp.atomic_max(status,0,4)
        if not first and wp.abs(d) >= wp.abs(distance[i]):
            return
        distance[i] = -d if wp.static(outside) else d
        normal[i] = -ray if wp.static(outside) else ray
        feature[i] = owner
        if point.shape[0]:
            point[i] = at
        if velocity.shape[0]:
            velocity[i] = speed
        if ids.shape[0]:
            ids[i] = label
        if solid.shape[0]:
            if wp.static(outside):
                solid[i] = not contains(query,centers[owner],radii[owner],h[i])
            else:
                solid[i] = overlap(query,centers[owner],h[i],radii[owner])
        if translation.shape[0]:
            source_image=vec(real(0.))
            if wp.static(periodic_images):
                source_image=frame.source_translation(vec(world[i,0],world[i,1],real(0.)),delta,image,
                                                      frame_center,low,high,periodic)
            translation[i]=source_image

    wp.set_module_options({'fuse_fp':False},module=local.module)
    return SimpleNamespace(local=local,gate_local=gate_local,rigid=rigid)
