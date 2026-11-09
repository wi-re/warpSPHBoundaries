"""Fixed-capacity, sync-free wall adjacency (docs/plan-wall-evaluation.md step 5): the pair topology of every query against every surface representation in one Warp launch per (body, rep), no
`torch.nonzero`, no host read, shapes that depend on nothing but N and the static geometry (so the whole thing can be captured in a CUDA graph).

    adj = fixed_adjacency(scene, queryParticles, operationProperties, supportMax)       # SceneAdjacency whose bodies carry every query as a row (`valid` marks the candidates)

Rows = queries (cand = arange(N)); `valid[r]` is the broadphase test of `Scene.candidates` (support sphere against the body OBB, and the query kind is served).  A surface representation gets
`FixedTopology`: K slots per row, `e[r * K + s]` = edge of slot s (-1: empty), filled in the order of the static edge cell list (the order of the sorted pair list of `SurfaceRep.topology`, so the per-row
sums of the fused contraction are the same sums), and the indicator of the rows (winding number + background, 0 for invalid rows; the `indicatorFast` logic: cell cache, outside the grid, y-bin ray casting).
K = the largest number of edges stored in one cell of the static cell list: the slots of a row cannot overflow.  Everything is evaluated in float64.
"""
from dataclasses import dataclass

import torch
import warp as wp

from .boundaryOps import queryAllowed
from .scene import BodyAdjacency, BoxRep, DiskArrayRep, SceneAdjacency, SurfaceRep
from ..edge.predicates import cross2_f64

F64 = torch.float64
wf = wp.float64


@wp.kernel
def _fixed_topology_kernel(lpos: wp.array(dtype=wf), lsup: wp.array(dtype=wf), valid: wp.array(dtype=int), verts: wp.array(dtype=wf), edges: wp.array(dtype=int),
                           clo0: wf, clo1: wf, cell: wf, nx: int, ny: int, cstart: wp.array(dtype=int), citems: wp.array(dtype=int), K: int,
                           cind: wp.array(dtype=wf), cempty: wp.array(dtype=int), bg: wf, y0: wf, dy: wf, nb: int, bstart: wp.array(dtype=int), bitems: wp.array(dtype=int),
                           e_out: wp.array(dtype=int), ind_out: wp.array(dtype=wf)):
    r = wp.tid()
    if valid[r] == 0:
        return
    px = lpos[2 * r]
    py = lpos[2 * r + 1]
    h = lsup[r]
    cx = int(wp.floor((px - clo0) / cell))
    cy = int(wp.floor((py - clo1) / cell))
    inside = cx >= 0 and cx < nx and cy >= 0 and cy < ny
    if inside:
        cid = cx * ny + cy
        n = int(0)
        for i in range(cstart[cid], cstart[cid + 1]):
            e = citems[i]
            v0 = edges[2 * e]
            v1 = edges[2 * e + 1]
            ax = verts[2 * v0]
            ay = verts[2 * v0 + 1]
            dx = verts[2 * v1] - ax
            dyy = verts[2 * v1 + 1] - ay
            t = wp.clamp(((px - ax) * dx + (py - ay) * dyy) / wp.max(dx * dx + dyy * dyy, wf(1.0e-300)), wf(0.0), wf(1.0))
            ex = px - (ax + t * dx)
            ey = py - (ay + t * dyy)
            if wp.sqrt(ex * ex + ey * ey) < h:
                e_out[r * K + n] = e
                n += 1
    ind = bg
    fast = int(0)
    if inside:
        if cempty[cx * ny + cy] != 0:
            ind = cind[cx * ny + cy]
            fast = 1
    if inside and fast == 0:                                                       # not in an edge-free cell: ray casting along the y bin (the outside of the grid is the background)
        iy = int(wp.floor((py - y0) / dy))
        if iy >= 0 and iy <= nb:
            iy = wp.min(iy, nb - 1)
            w = wf(0.0)
            boundary = int(0)
            for i in range(bstart[iy], bstart[iy + 1]):
                e = bitems[i]
                v0 = edges[2 * e]
                v1 = edges[2 * e + 1]
                ax = verts[2 * v0]
                ay = verts[2 * v0 + 1]
                cxx = verts[2 * v1]
                cyy = verts[2 * v1 + 1]
                # Same relative, support-normalized coordinates and separately
                # rounded cross product as the edge kernels.
                arx = (ax - px) / h
                ary = (ay - py) / h
                crx = (cxx - px) / h
                cry = (cyy - py) / h
                cross = cross2_f64(arx, ary, crx, cry)
                if ay <= py and py < cyy and cross > wf(0.0):
                    w += wf(1.0)
                if cyy <= py and py < ay and cross < wf(0.0):
                    w -= wf(1.0)
                if cross == wf(0.0) and arx * crx + ary * cry <= wf(0.0):
                    boundary = 1
            if boundary != 0:
                # Boundary-angle convention shared with SurfaceRep.indicator:
                # skip collinear / incident edges in the principal-value sum.
                angle = wf(0.0)
                for e in range(edges.shape[0] // 2):
                    v0 = edges[2 * e]
                    v1 = edges[2 * e + 1]
                    arx = (verts[2 * v0] - px) / h
                    ary = (verts[2 * v0 + 1] - py) / h
                    crx = (verts[2 * v1] - px) / h
                    cry = (verts[2 * v1 + 1] - py) / h
                    cross = cross2_f64(arx, ary, crx, cry)
                    if cross != wf(0.0):
                        angle += wp.atan2(cross, arx * crx + ary * cry)
                w = angle / wf(6.283185307179586)
            ind = w + bg
    ind_out[r] = ind


@wp.kernel
def _disk_slots_kernel(lpos: wp.array(dtype=wf), lsup: wp.array(dtype=wf), valid: wp.array(dtype=int), centres: wp.array(dtype=wf), radii: wp.array(dtype=wf),
                       clo0: wf, clo1: wf, cell: wf, nx: int, ny: int, cstart: wp.array(dtype=int), citems: wp.array(dtype=int), K: int, e_out: wp.array(dtype=int)):
    r = wp.tid()
    if valid[r] == 0:
        return
    px = lpos[2 * r]
    py = lpos[2 * r + 1]
    h = lsup[r]
    cx = int(wp.floor((px - clo0) / cell))
    cy = int(wp.floor((py - clo1) / cell))
    n = int(0)
    for ddx in range(-1, 2):
        for ddy in range(-1, 2):
            ix = cx + ddx
            iy = cy + ddy
            if ix >= 0 and ix < nx and iy >= 0 and iy < ny:
                cid = ix * ny + iy
                for i in range(cstart[cid], cstart[cid + 1]):
                    m = citems[i]
                    ex = px - centres[2 * m]
                    ey = py - centres[2 * m + 1]
                    if wp.sqrt(ex * ex + ey * ey) < h + radii[m]:
                        if n < K:
                            e_out[r * K + n] = m
                            n += 1

