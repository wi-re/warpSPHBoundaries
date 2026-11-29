"""Query whole-period images of world geometry without scanning empty periods."""
from functools import lru_cache

import warp as wp


@lru_cache(None)
def image_iterator(precision):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.func
    def next_image(q: vec, descriptor: wp.array(dtype=vec), after: wp.vec2i, initial: bool):
        # Each body contributes a rectangle of integer image indices. Rounding
        # (q - world bounds) outwards includes the nearest image of each feature
        # and all images within the half-period support limit. Merge the ranges
        # in lexicographic order: distant authored bodies create no empty sweep.
        best = wp.vec2i(0)
        found = bool(False)
        period = vec(real(0))
        if descriptor.shape[0]:
            period = descriptor[0]
        for box in range(wp.max(1, descriptor.shape[0]//2)):
            lo, hi = wp.vec2i(0), wp.vec2i(0)
            if descriptor.shape[0]:
                low, high = descriptor[1+2*box], descriptor[2+2*box]
                if low[0] > high[0]:
                    continue
                for j in range(2):
                    if period[j] > real(0):
                        lo[j] = int(wp.floor((q[j]-high[j])/period[j]))
                        hi[j] = int(wp.ceil((q[j]-low[j])/period[j]))
            u, v = lo[0], lo[1]
            if not initial and after[0] >= u:
                u = after[0]
                v = wp.max(v, after[1]+1)
                if v > hi[1]:
                    u += 1
                    v = lo[1]
            if u <= hi[0] and (not found or u < best[0] or (u == best[0] and v < best[1])):
                best = wp.vec2i(u, v)
                found = True
        return found, best, vec(real(best[0])*period[0], real(best[1])*period[1], real(0))

    return next_image
