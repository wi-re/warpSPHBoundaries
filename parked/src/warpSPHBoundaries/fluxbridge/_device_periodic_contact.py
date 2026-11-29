"""Physical sides and nearest images of a spanning planar tile."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._device_polygon import authored_facet
from .device_buffers import require_array
from .wp_func import functions


@lru_cache(None)
def kernels(precision, indexed=True):
    from warpSPHCore.math.wp_distance import project_mod

    api = functions(precision)
    real, vec = api.real, api.vec

    @wp.func
    def side_row(row: int, sides: wp.array(dtype=int), pivots: wp.array(dtype=int)):
        if wp.static(indexed):
            return authored_facet(sides[row], pivots)
        return row

    @wp.func
    def aligned_chart(cut: wp.array(dtype=vec), rotation: wp.array2d(dtype=real),
                      periodic: wp.array(dtype=bool), low: wp.array(dtype=real), high: wp.array(dtype=real)):
        axis = int(cut[0][2])
        j = wp.where(periodic[0], 0, 1)
        return (periodic[0] != periodic[1] and wp.abs(rotation[j, axis]) == real(1)
                and rotation[1-j, axis] == real(0) and high[j]-low[j] == cut[0][1]-cut[0][0])

    @wp.kernel(module='unique', enable_backward=False)
    def guard_chart(cut: wp.array(dtype=vec), rotation: wp.array2d(dtype=real),
                    periodic: wp.array(dtype=bool), low: wp.array(dtype=real),
                    high: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] == 0 and not aligned_chart(cut, rotation, periodic, low, high):
            status[0] = 4

    @wp.kernel(module='unique', enable_backward=False)
    def guard_compact(vertices: wp.array3d(dtype=real), rotation: wp.array2d(dtype=real),
                      periodic: wp.array(dtype=bool), low: wp.array(dtype=real),
                      high: wp.array(dtype=real), status: wp.array(dtype=int)):
        e = wp.tid()
        if status[0] == 0:
            for j in range(2):
                if periodic[j]:
                    half = (high[j]-low[j])*real(.5)
                    for k in range(vertices.shape[1]):
                        u = rotation[j,0]*vertices[e,k,0]+rotation[j,1]*vertices[e,k,1]
                        if not wp.isfinite(u) or wp.abs(u) >= half:
                            wp.atomic_max(status, 0, 4)

    @wp.kernel(module='unique', enable_backward=False)
    def chart(facets: wp.array2d(dtype=vec), sides: wp.array(dtype=int), pivots: wp.array(dtype=int),
              seams: wp.array2d(dtype=int), cut: wp.array(dtype=vec), status: wp.array(dtype=int)):
        cut[0] = vec(real(0))
        if status[0] != 0:
            return
        left, right = seams[0, 0], seams[0, 1]
        count = facets.shape[0]
        if wp.static(indexed):
            count = sides.shape[0]
        if left < 0 or right < 0 or left >= count or right >= count or left == right:
            status[0] = 4
            return
        a = side_row(left, sides, pivots)
        b = side_row(right, sides, pivots)
        axis = int(0)
        if facets[a, 0][1] == facets[a, 1][1]:
            axis = 1
        u, v = facets[a, 0][axis], facets[b, 0][axis]
        lo, hi = wp.min(u, v), wp.max(u, v)
        if not wp.isfinite(hi-lo) or lo == hi:
            status[0] = 4
            return
        cut[0] = vec(lo, hi, real(axis))

    @wp.kernel(module='unique', enable_backward=False)
    def mark(facets: wp.array2d(dtype=vec), sides: wp.array(dtype=int), pivots: wp.array(dtype=int),
             seams: wp.array2d(dtype=int), cut: wp.array(dtype=vec), marks: wp.array(dtype=int),
             status: wp.array(dtype=int)):
        i = wp.tid()
        if status[0] != 0:
            return
        left, right = seams[i, 0], seams[i, 1]
        if left < 0 or right < 0 or left >= marks.shape[0] or right >= marks.shape[0] or left == right:
            wp.atomic_max(status, 0, 4)
            return
        a = side_row(left, sides, pivots)
        b = side_row(right, sides, pivots)
        axis = int(cut[0][2])
        lo, hi = cut[0][0], cut[0][1]
        other = 1-axis
        a0, a1 = facets[a, 0], facets[a, 1]
        b0, b1 = facets[b, 0], facets[b, 1]
        low_high = a0[axis] == lo and b0[axis] == hi
        high_low = a0[axis] == hi and b0[axis] == lo
        valid = (low_high or high_low) and a0[axis] == a1[axis] and b0[axis] == b1[axis]
        valid = valid and a0[other] == b1[other] and a1[other] == b0[other]
        direction = a1[other] > a0[other]
        # The solid lies on the left of each oriented seam edge.
        valid = valid and (direction == (high_low == (axis == 0)))
        if not valid:
            wp.atomic_max(status, 0, 4)
        if wp.atomic_add(marks, left, 1) != 0:
            wp.atomic_max(status, 0, 4)
        if wp.atomic_add(marks, right, 1) != 0:
            wp.atomic_max(status, 0, 4)

    @wp.kernel(module='unique', enable_backward=False)
    def verify(vertices: wp.array3d(dtype=real), facets: wp.array2d(dtype=vec), sides: wp.array(dtype=int),
               pivots: wp.array(dtype=int), cut: wp.array(dtype=vec), marks: wp.array(dtype=int),
               status: wp.array(dtype=int)):
        i = wp.tid()
        if status[0] != 0:
            return
        lo, hi = cut[0][0], cut[0][1]
        axis = int(cut[0][2])
        if i < vertices.shape[0]:
            for j in range(vertices.shape[1]):
                u = vertices[i, j, axis]
                if u < lo or u > hi:
                    wp.atomic_max(status, 0, 4)
        if i < marks.shape[0] and marks[i] == 0:
            row = side_row(i, sides, pivots)
            a, b = facets[row, 0][axis], facets[row, 1][axis]
            if a == b and (a == lo or a == hi):
                wp.atomic_max(status, 0, 4)

    @wp.func
    def to_chart(p: vec, transverse_chart: bool):
        if transverse_chart:
            return vec(p[1], -p[0], real(0))
        return p

    @wp.func
    def from_chart(p: vec, transverse_chart: bool):
        if transverse_chart:
            return vec(-p[1], p[0], real(0))
        return p

    @wp.func
    def closest(query: vec, facets: wp.array2d(dtype=vec), sides: wp.array(dtype=int),
                pivots: wp.array(dtype=int), cut: wp.array(dtype=vec), marks: wp.array(dtype=int),
                outside: bool):
        lo, hi, transverse_chart = cut[0][0], cut[0][1], cut[0][2] != real(0)
        period = hi-lo
        x = to_chart(query, transverse_chart)
        x[0] = project_mod(x[0], lo, hi)
        best = real(wp.inf)
        point = vec(real(0))
        n = vec(real(0))
        feature = int(-1)
        winding = int(0)
        for row in range(marks.shape[0]):
            if marks[row] != 0:
                continue
            side = side_row(row, sides, pivots)
            a = to_chart(facets[side, 0], transverse_chart)-x
            b = to_chart(facets[side, 1], transverse_chart)-x
            edge = to_chart(facets[side, 1]-facets[side, 0], transverse_chart)
            # Ray toward negative transverse infinity. The half-open test
            # counts the low cut and skips the high cut at exact seam queries.
            if (a[0] <= real(0) and b[0] > real(0)) or (b[0] <= real(0) and a[0] > real(0)):
                cross = edge[0]*a[1]-edge[1]*a[0]
                if (cross < real(0) and edge[0] > real(0)) or (cross > real(0) and edge[0] < real(0)):
                    winding += wp.where(edge[0] > real(0), 1, -1)
            scale = wp.max(wp.abs(edge[0]), wp.abs(edge[1]))
            tangent = edge/scale
            inv = real(1)/wp.dot(tangent, tangent)
            low_axis, high_axis = wp.min(a[0], b[0]), wp.max(a[0], b[0])
            for image in range(3):
                shift = real(0)
                if image == 1:
                    shift = -period
                if image == 2:
                    shift = period
                if low_axis+shift > best or high_axis+shift < -best:
                    continue
                from_start, from_end = a, b
                from_start[0] += shift
                from_end[0] += shift
                first = wp.dot(from_start, tangent)
                last = wp.dot(from_end, tangent)
                hit = from_start
                if last <= real(0):
                    hit = from_end
                if first < real(0) and last > real(0):
                    hit -= tangent*wp.dot(hit, tangent)*inv
                radius = wp.length(hit)
                if radius < best:
                    best = radius
                    point = hit
                    feature = row
                    n = wp.normalize(vec(tangent[1], -tangent[0], real(0)))
        if best > real(0):
            n = -point / best
            if winding != 0:
                n = -n
                best = -best
        if winding < 0 or winding > 1:
            best = real(wp.nan)
        if outside:
            best = -best
            n = -n
        return best, from_chart(n, transverse_chart), feature, from_chart(x, transverse_chart), from_chart(point, transverse_chart)

    return SimpleNamespace(chart=chart, mark=mark, verify=verify, closest=closest, aligned_chart=aligned_chart,
                           guard_chart=guard_chart, guard_compact=guard_compact)


@lru_cache(None)
def local_contact_kernel(precision):
    api = functions(precision)
    real, vec = api.real, api.vec
    closest = kernels(precision, False).closest

    @wp.kernel(module='unique', enable_backward=False)
    def contact(q: wp.array(dtype=vec), h: wp.array(dtype=real), facets: wp.array2d(dtype=vec),
                cut: wp.array(dtype=vec), marks: wp.array(dtype=int), outside: bool,
                status: wp.array(dtype=int), distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
                feature: wp.array(dtype=int), solid_support: wp.array(dtype=bool)):
        i = wp.tid()
        d = real(wp.nan)
        n = vec(real(wp.nan))
        edge = int(-1)
        if status[0] == 0:
            d, n, edge, folded, relative = closest(q[i], facets, marks, marks, cut, marks, outside)
        distance[i] = d
        normal[i] = n
        feature[i] = edge
        if solid_support.shape[0]:
            solid_support[i] = edge >= 0 and wp.isfinite(d) and d < h[i]

    return contact


def prepare_seams(geometry):
    sides = getattr(geometry, 'boundary_sides', None)
    api = kernels(geometry.precision, sides is not None)
    kw = dict(device=geometry.device)
    geometry.seam_marks.zero_()
    common = [geometry.facets, sides, geometry.guard_pivots]
    chart_inputs = common + [geometry.periodic_seams, geometry.cut_chart]
    wp.launch(api.chart, 1, inputs=chart_inputs+[geometry.status], **kw)
    wp.launch(api.mark, geometry.periodic_seams.shape[0], inputs=chart_inputs+[geometry.seam_marks, geometry.status], **kw)
    wp.launch(api.verify, max(geometry.element_count, geometry.seam_marks.size),
              inputs=[geometry.elements, *common, geometry.cut_chart, geometry.seam_marks, geometry.status], **kw)


def own_seams(geometry, seams, side_count):
    geometry.periodic_seams = None
    if seams is None:
        return 0
    if (not isinstance(seams, wp.array) or seams.ndim != 2 or seams.shape[1] != 2
            or not 1 <= seams.shape[0] <= (side_count-1)//2):
        raise ValueError('periodic_seams must contain pairs of side rows and leave a physical side')
    require_array(seams, seams.shape, wp.int32, geometry.device, 'periodic_seams')
    geometry.periodic_seams = wp.clone(seams, requires_grad=False)
    geometry.seam_marks = wp.empty(side_count, dtype=int, device=geometry.device)
    geometry.cut_chart = wp.empty(1, dtype=functions(geometry.precision).vec, device=geometry.device)
    return sum(a.capacity for a in (geometry.periodic_seams, geometry.seam_marks, geometry.cut_chart))
