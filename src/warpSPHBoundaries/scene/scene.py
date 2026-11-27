"""Reusable body geometry, poses and kinematics.

This module has no boundary-integral engine, numerical model selector or
fallback evaluator. Use fluxbridge.Geometry and its typed device preparation
for simulation integration. Host geometry/reference helpers here are explicit.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
import torch
from .implicitBodies import DiskBody, HalfPlaneBody, TierPolicy
from .periodic import Periodic, min_image
F64 = torch.float64
_KIN_SCALARS = {}
_R_CACHE = {}



@dataclass
class BoundaryMesh:
    vertices: torch.Tensor                  # [V, 2]
    elements: torch.Tensor                  # [E, 3] int
    bodyIds: Optional[torch.Tensor] = None  # [E] int (rigid body / object id), default all 0

    def __post_init__(self):
        self.elements = self.elements.to(torch.int32)
        if self.bodyIds is None:
            self.bodyIds = torch.zeros(self.elements.shape[0], dtype=torch.int32, device=self.elements.device)

    @property
    def device(self):
        return self.vertices.device


@dataclass
class Pose:
    center: torch.Tensor            # [2] world position of the body origin (centre of mass)
    angle: float = 0.0
    cs: Optional[tuple] = None      # (cos, sin) as 0-d device tensors: set while a CUDA graph is captured / replayed (the pose is then a device input, not a baked host float)

    def copy_frame_device(self,center,rotation,status):
        """Copy this pose to caller-owned selected-type frame arrays on device.

        Prepared cs tensors/arrays are required; no host angle/trigonometry,
        dtype conversion or numerical Torch operation enters this path.
        """
        from ._device_pose import copy_frame
        return copy_frame(self,center,rotation,status)

    def _cs(self):
        if self.cs is not None:
            return self.cs
        if isinstance(self.angle, torch.Tensor):
            angle = self.angle.to(device=self.center.device, dtype=torch.promote_types(self.center.dtype, self.angle.dtype))
            return torch.cos(angle), torch.sin(angle)
        a = float(self.angle)
        return float(np.cos(a)), float(np.sin(a))

    @property
    def R(self):
        if self.cs is not None or isinstance(self.angle, torch.Tensor):
            c, s = self._cs()
            return torch.stack((c, -s, s, c)).reshape(2, 2)
        key = (float(self.angle), str(self.center.device), self.center.dtype)
        R = _R_CACHE.get(key)
        if R is None:                                              # a static body builds its rotation once (a host-to-device copy synchronises and cannot be graph-captured)
            if len(_R_CACHE) > 4096:                               # a rotating body makes a new angle every step
                _R_CACHE.clear()
            c, s = float(np.cos(key[0])), float(np.sin(key[0]))
            R = _R_CACHE[key] = torch.tensor([[c, -s], [s, c]], dtype=self.center.dtype, device=self.center.device)
        return R

    def Rflat(self):
        """(c, -s, s, c) as a device tensor [4] (the kernels read the rotation from memory so that a graph replay sees the pose of its stage)."""
        if self.cs is not None:
            return torch.stack([self.cs[0], -self.cs[1], self.cs[1], self.cs[0]])
        return self.R.reshape(-1)

    def toLocal(self, p):
        """(p - center) R with the 2 x 2 rotation written out: a [N,2] x [2,2] float64 GEMM is a 0.27 ms cutlass launch on this class of GPU, the elementwise form is four tiny kernels."""
        c, s = self._cs()
        d = p - self.center
        return torch.stack([d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s], 1)

    def toWorld(self, p):
        c, s = self._cs()
        return torch.stack([p[:, 0] * c - p[:, 1] * s + self.center[0], p[:, 0] * s + p[:, 1] * c + self.center[1]], 1)

    def vecToWorld(self, v):
        c, s = self._cs()
        return torch.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c], 1)


@dataclass
class CellList:
    lo: torch.Tensor
    cell: float
    dims: tuple
    start: torch.Tensor
    items: torch.Tensor


def buildCellList(boxLo, boxHi, cell):
    """uniform 2D cell list: every item is inserted into all cells overlapped by its box (so a point only looks at its own cell)."""
    dev = boxLo.device
    gmin, gmax = boxLo.amin(0), boxHi.amax(0)
    dims = torch.clamp(torch.ceil((gmax - gmin) / cell).long(), min=1)
    nx, ny = int(dims[0]), int(dims[1])
    i0 = torch.floor((boxLo - gmin) / cell).long().clamp(min=0)
    i1 = torch.minimum(torch.floor((boxHi - gmin) / cell).long(), dims - 1)
    cnt = (i1 - i0 + 1).clamp(min=0)
    per = cnt[:, 0] * cnt[:, 1]
    item = torch.repeat_interleave(torch.arange(len(boxLo), device=dev), per)
    start = torch.cumsum(per, 0) - per
    local = torch.arange(int(per.sum()), device=dev) - torch.repeat_interleave(start, per)
    cx = i0[item, 0] + local % cnt[item, 0]
    cy = i0[item, 1] + local // cnt[item, 0]
    cellId = cx * ny + cy
    order = torch.argsort(cellId, stable=True)
    counts = torch.bincount(cellId[order], minlength=nx * ny)
    st = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(counts, 0)])
    return CellList(gmin, float(cell), (nx, ny), st, item[order])


def queryCellList(cl: CellList, pos):
    """(query index, item) candidate pairs: the items stored in the cell of each query point."""
    nx, ny = cl.dims
    cx = torch.floor((pos[:, 0] - cl.lo[0]) / cl.cell).long()
    cy = torch.floor((pos[:, 1] - cl.lo[1]) / cl.cell).long()
    ok = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
    cell = torch.where(ok, cx * ny + cy, torch.zeros_like(cx))
    cnt = torch.where(ok, cl.start[cell + 1] - cl.start[cell], torch.zeros_like(cell))
    q = torch.repeat_interleave(torch.arange(len(pos), device=pos.device), cnt)
    off = torch.arange(int(cnt.sum()), device=pos.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    return q, cl.items[cl.start[cell[q]] + off]


def _segment_distance(p, a, b):
    d = b - a
    t = (((p - a) * d).sum(1) / (d * d).sum(1).clamp(min=1e-300)).clamp(0, 1)
    return (p - (a + t[:, None] * d)).norm(dim=1)


@dataclass
class SurfaceTopology:
    """the topology of one SurfaceRep against a set of queries: the (query row, edge) pairs inside one support (rows index the body's candidate list) and, on
    demand, the winding-number indicator of the rows.  Integers and the kernel-independent indicator only: the per-pair integrals are `SurfaceRep.moments`."""
    qi: torch.Tensor                 # [P] int32 row into the body's candidate list
    e: torch.Tensor                  # [P] int32 edge
    supMax: float                    # largest support of the rows when the pairs were found (sizes the cell list of the indicator)
    _ind: Optional[torch.Tensor] = None        # [rows] winding number + background, computed on first use
    _csr: Optional[tuple] = None               # (pair order sorted by row, row offsets [rows + 1]): the fused contraction sums the pairs of a row in a fixed order
    _supports: Optional[torch.Tensor] = None   # preserve the edge normalization even for a lazy indicator call

    def indicator(self, rep, lpos, lsup=None):
        if self._ind is None:
            self._ind = rep.indicatorFast(lpos, self.supMax, self._supports if lsup is None else lsup)
        return self._ind

    def csr(self, rows):
        """(perm [P] int32, start [rows + 1] int32): the pair ids sorted by row (stable) and the first sorted position of every row; computed once per topology."""
        if self._csr is None:
            q = self.qi.long()
            order = torch.sort(q, stable=True).indices
            start = torch.zeros(rows + 1, dtype=torch.long, device=q.device)
            start[1:] = torch.cumsum(torch.bincount(q, minlength=rows), 0)
            self._csr = (order.to(torch.int32), start.to(torch.int32))
        return self._csr

    def restrict(self, rowmap, rows):
        """the topology of the rows `rows` (sorted, into the candidate list) with new row numbers `rowmap` (-1 for dropped rows)."""
        new = rowmap[self.qi.long()]
        sel = new >= 0
        out = SurfaceTopology(new[sel].to(torch.int32), self.e[sel], self.supMax)
        if self._supports is not None:
            out._supports = self._supports[rows]
        if self._ind is not None:
            out._ind = self._ind[rows]
        return out


class SurfaceRep:
    """closed polylines in the body frame, counter-clockwise around the SOLID (solid on the left of every edge); `background = 1` when the solid is the
    unbounded outside (a tank wall / cavity: clockwise loop around the fluid).  lambda(x) = indicator(x) + sum_edges (edge-local terms): exact, local, and
    needs no triangulation.  The indicator is the winding number (+ background), computed with the same orientation predicate as the edge terms."""
    kind = "surface"

    def __init__(self, vertices, edges, background: int = 0, conditioned: bool = False, *, dtype=F64):
        if conditioned:
            raise ValueError('Legacy conditioned surface preparation is removed; use typed FluxBridge geometry')
        if dtype not in (torch.float32, F64):
            raise ValueError('Surface geometry requires ordinary FP32/FP64')
        self.vertices = torch.as_tensor(vertices, dtype=dtype)
        self.edges = torch.as_tensor(edges, dtype=torch.int32)
        self.background = int(background)
        self._cl = None
        self._clSupport = -1.0
        self._cellInd = None
        self._bins = None

    @staticmethod
    def polygon(points, solid: str = "inside", conditioned: bool = False):
        """one closed loop through `points` ([n,2]); `solid='inside'`: the polygon is the body (reordered counter-clockwise), 'outside': the polygon is a hole
        in an infinite solid (clockwise orientation, background 1)."""
        P = np.asarray(points, dtype=float)
        # Anchor before forming the area: absolute-coordinate shoelaces can
        # reverse tiny/translated triangles by cancellation.
        local = P.astype(np.longdouble)-P[0].astype(np.longdouble)
        terms = local[:,0]*np.roll(local[:,1],-1)-np.roll(local[:,0],-1)*local[:,1]
        a = np.sum(terms)
        if len(P) == 3 or abs(a) <= 64*np.finfo(np.longdouble).eps*np.sum(abs(terms)):
            # Static construction only: exact signs for almost-collinear float
            # inputs whose determinant is smaller than longdouble resolution.
            from fractions import Fraction
            v = [[Fraction(float(co)) for co in point] for point in P]
            a = sum((v[i][0]-v[0][0])*(v[(i+1)%len(v)][1]-v[0][1])
                    -(v[(i+1)%len(v)][0]-v[0][0])*(v[i][1]-v[0][1]) for i in range(len(v)))
        if (a > 0) != (solid == "inside"):
            P = P[::-1].copy()
        n = len(P)
        E = np.stack([np.arange(n), (np.arange(n) + 1) % n], 1)
        return SurfaceRep(np.ascontiguousarray(P), E, background=0 if solid == "inside" else 1, conditioned=conditioned)

    @staticmethod
    def box(lo, hi, solid: str = "inside"):
        (x0, y0), (x1, y1) = lo, hi
        return SurfaceRep.polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], solid)

    @staticmethod
    def regularPolygon(center, radius, n, solid="inside", areaPreserving=True):
        r = radius * np.sqrt(2 * np.pi / (n * np.sin(2 * np.pi / n))) if areaPreserving else radius
        t = 2 * np.pi * np.arange(n) / n
        return SurfaceRep.polygon(np.stack([center[0] + r * np.cos(t), center[1] + r * np.sin(t)], 1), solid)

    def to(self, device):
        self.vertices = self.vertices.to(device)
        self.edges = self.edges.to(device)
        return self

    def bounds(self):
        return self.vertices.amin(0), self.vertices.amax(0)

    # ---- static acceleration structures
    def _geometry_key(self):
        return (id(self.vertices), self.vertices._version, id(self.edges), self.edges._version, self.background)

    def _refresh_geometry(self):
        """Rebuild discrete acceleration data after eager geometry changes.

        Vertex/topology changes require warm-up and graph recapture. Rigid pose
        and query/support changes still use the existing device index in replay.
        """
        key = self._geometry_key()
        old = self.__dict__.get('_accelGeometry', key)
        if old != key:
            if self.vertices.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Warm changed surface geometry before graph capture')
            self._cl, self._cellInd, self._bins = None, None, None
            self._clSupport = -1.0
            self.__dict__.pop('_fixedStatic', None)
        self._accelGeometry = key

    def _celllist(self, supportMax):
        self._refresh_geometry()
        if self._cl is None or supportMax > self._clSupport:
            a, b = self.vertices[self.edges[:, 0].long()], self.vertices[self.edges[:, 1].long()]
            lo, hi = torch.minimum(a, b) - supportMax, torch.maximum(a, b) + supportMax
            self._cl, self._clSupport = buildCellList(lo, hi, supportMax), supportMax
            self._cellInd = None
        return self._cl

    def _cell_indicator(self):
        """static per-cell indicator for the cells that hold NO edge within one support radius (the indicator is constant on them): computed once per
        grid build by ray casting the cell centres -- the per-step cost for the bulk of the particles is then a lookup."""
        if self._cellInd is None:
            cl = self._cl
            nx, ny = cl.dims
            empty = torch.nonzero((cl.start[1:] - cl.start[:-1]) == 0).flatten()
            ind = torch.zeros(nx * ny, dtype=self.vertices.dtype, device=cl.lo.device)
            if len(empty):
                cx, cy = empty // ny, empty % ny
                centres = cl.lo + (torch.stack([cx, cy], 1).to(self.vertices.dtype) + 0.5) * cl.cell
                ind[empty] = self.indicator(centres)
            self._cellInd = (ind, (cl.start[1:] - cl.start[:-1]) == 0)
        return self._cellInd

    def indicatorFast(self, p, supportMax, supports=None):
        """`indicator`, with the cell cache for points in edge-free cells (exact: no edge within one support of such a point, so nothing can cross)."""
        cl = self._celllist(supportMax)
        ind, empty = self._cell_indicator()
        nx, ny = cl.dims
        cx = torch.floor((p[:, 0] - cl.lo[0]) / cl.cell).long()
        cy = torch.floor((p[:, 1] - cl.lo[1]) / cl.cell).long()
        inside = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
        cell = torch.where(inside, cx * ny + cy, torch.zeros_like(cx))
        fast = inside & empty[cell]
        out = torch.where(fast, ind[cell], torch.zeros_like(p[:, 0]))
        outside = ~inside                                           # beyond the grid: more than a support from every edge and outside their bounding box
        out = torch.where(outside, torch.full_like(out, float(self.background)), out)
        slow = torch.nonzero(~(fast | outside)).flatten()
        if len(slow):
            out[slow] = self.indicator(p[slow], None if supports is None else supports[slow])
        return out

    def _ybins(self, nbins=None):
        self._refresh_geometry()
        if self._bins is None:
            a, b = self.vertices[self.edges[:, 0].long()], self.vertices[self.edges[:, 1].long()]
            ylo, yhi = torch.minimum(a[:, 1], b[:, 1]), torch.maximum(a[:, 1], b[:, 1])
            nb = nbins or max(1, int(np.sqrt(len(self.edges))) * 2)
            y0 = float(ylo.min())
            dy = max(float(yhi.max()) - y0, 1e-300) / nb
            i0 = torch.floor((ylo - y0) / dy).long().clamp(0, nb - 1)
            i1 = torch.floor((yhi - y0) / dy).long().clamp(0, nb - 1)
            cnt = i1 - i0 + 1
            item = torch.repeat_interleave(torch.arange(len(a), device=a.device), cnt)
            st = torch.cumsum(cnt, 0) - cnt
            b_ = i0[item] + torch.arange(int(cnt.sum()), device=a.device) - torch.repeat_interleave(st, cnt)
            order = torch.argsort(b_, stable=True)
            counts = torch.bincount(b_[order], minlength=nb)
            start = torch.cat([torch.zeros(1, dtype=torch.long, device=a.device), torch.cumsum(counts, 0)])
            self._bins = (y0, dy, nb, start, item[order])
        return self._bins

    def indicator(self, p, supports=None):
        """winding number of the closed loops around each point (+ background): 1 inside the solid, 0 outside (loops must be simple and consistently oriented).
        On an edge / vertex use the solid angle fraction, as required by the
        edge integrals (1/2 on edge interiors). Half-open crossings elsewhere.
        Use the same per-query support normalization as the edge terms."""
        y0, dy, nb, start, items = self._ybins()
        iy = torch.floor((p[:, 1] - y0) / dy).long()
        # Include the topmost horizontal edges, whose bin index can equal nb.
        ok = (iy >= 0) & (iy <= nb)
        b = torch.where(ok, iy.clamp(max=nb - 1), torch.zeros_like(iy))
        cnt = torch.where(ok, start[b + 1] - start[b], torch.zeros_like(b))
        q = torch.repeat_interleave(torch.arange(len(p), device=p.device), cnt)
        off = torch.arange(int(cnt.sum()), device=p.device) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
        e = items[start[b[q]] + off]
        a, c = self.vertices[self.edges[e, 0].long()], self.vertices[self.edges[e, 1].long()]
        x = p[q]
        ar, cr = a - x, c - x
        if supports is not None:
            ar, cr = ar / supports[q, None], cr / supports[q, None]
        cross = ar[:, 0] * cr[:, 1] - ar[:, 1] * cr[:, 0]
        up = (a[:, 1] <= x[:, 1]) & (x[:, 1] < c[:, 1]) & (cross > 0)
        down = (c[:, 1] <= x[:, 1]) & (x[:, 1] < a[:, 1]) & (cross < 0)
        dtype = torch.promote_types(p.dtype, self.vertices.dtype)
        w = up.to(dtype) - down.to(dtype)
        wn = torch.zeros(len(p), dtype=dtype, device=p.device).index_add_(0, q, w)
        on = (cross == 0) & ((ar * cr).sum(1) <= 0)
        boundary = torch.zeros(len(p), dtype=torch.int32, device=p.device).index_add_(0, q, on.to(torch.int32)) > 0
        rows = torch.nonzero(boundary).flatten()
        # The principal-value angle sum omits collinear / incident edges. It
        # gives the correct fraction at convex and reflex vertices, holes and
        # disconnected loops without needing an ordered vertex neighbourhood.
        for batch in rows.split(128):
            ar = self.vertices[self.edges[:, 0].long()][None] - p[batch, None]
            cr = self.vertices[self.edges[:, 1].long()][None] - p[batch, None]
            if supports is not None:
                ar, cr = ar / supports[batch, None, None], cr / supports[batch, None, None]
            cross = ar[..., 0] * cr[..., 1] - ar[..., 1] * cr[..., 0]
            angle = torch.where(cross == 0, torch.zeros_like(cross), torch.atan2(cross, (ar * cr).sum(-1)))
            wn[batch] = angle.sum(1) / (2 * np.pi)
        return wn + self.background

    # ---- adjacency (topology) and precompute (moments), local frame
    def topology(self, lpos, lsup):
        """`SurfaceTopology` of the queries `lpos` (supports `lsup`) against this surface: the (query, edge) pairs with the segment closer than the support."""
        if len(lpos) == 0:
            return None
        cl = self._celllist(float(lsup.max()))
        qi, e = queryCellList(cl, lpos)
        a, b = self.vertices[self.edges[e, 0].long()], self.vertices[self.edges[e, 1].long()]
        keep = _segment_distance(lpos[qi], a, b) < lsup[qi]
        return SurfaceTopology(qi[keep].to(torch.int32), e[keep].to(torch.int32), float(lsup.max()), _supports=lsup)




class BoxRep:
    'Axis-aligned rectangle geometry in the body frame; no table evaluation.'
    kind = "box"

    def __init__(self, lo, hi, solid: str = "inside", *, dtype=F64):
        self.lo = torch.as_tensor(lo, dtype=dtype)
        self.hi = torch.as_tensor(hi, dtype=dtype)
        self.lo_h = tuple(float(v) for v in self.lo)                          # host copies: reading a device tensor is a synchronisation, and a graph capture forbids it
        self.hi_h = tuple(float(v) for v in self.hi)
        if solid not in ("inside", "outside"):
            raise ValueError("solid must be 'inside' or 'outside'")
        self.solid = solid
        self._surface = None

    def to(self, device):
        self.lo, self.hi = self.lo.to(device), self.hi.to(device)
        self._surface = None
        return self

    def bounds(self):
        return self.lo, self.hi

    def surface(self):
        live = any(v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None
                   for v in (self.lo, self.hi))
        capturing = self.lo.is_cuda and torch.cuda.is_current_stream_capturing()
        if live:
            # Fixed topology, live bounds: never materialize coordinates as
            # Python scalars or reuse an autograd tape/captured constant shape.
            if self._surface is None and capturing:
                raise RuntimeError('Warm box surface topology before CUDA capture')
            edges = (self._surface.edges if self._surface is not None else
                     torch.tensor([[0,1],[1,2],[2,3],[3,0]], dtype=torch.int32, device=self.lo.device))
            vertices = torch.stack((torch.stack((self.lo[0], self.lo[1])),
                                    torch.stack((self.hi[0], self.lo[1])),
                                    torch.stack((self.hi[0], self.hi[1])),
                                    torch.stack((self.lo[0], self.hi[1]))))
            if self.solid == 'outside':
                vertices = vertices.flip(0)
            return SurfaceRep(vertices, edges, background=int(self.solid == 'outside'), conditioned=False, dtype=vertices.dtype)
        key = (id(self.lo), self.lo._version, id(self.hi), self.hi._version, self.solid)
        if capturing:
            if self._surface is None or getattr(self, '_surface_key', None) != key:
                raise RuntimeError('Warm box surface geometry before CUDA capture')
            return self._surface
        if self._surface is None or getattr(self, '_surface_key', None) != key:
            if self.lo.dtype == torch.float32 and self.hi.dtype == torch.float32:
                vertices = torch.stack((torch.stack((self.lo[0], self.lo[1])),
                                        torch.stack((self.hi[0], self.lo[1])),
                                        torch.stack((self.hi[0], self.hi[1])),
                                        torch.stack((self.lo[0], self.hi[1]))))
                if self.solid == 'outside':
                    vertices = vertices.flip(0)
                edges = torch.tensor([[0,1],[1,2],[2,3],[3,0]], dtype=torch.int32, device=self.lo.device)
                self._surface = SurfaceRep(vertices, edges, background=int(self.solid == 'outside'), conditioned=False, dtype=torch.float32)
            else:
                self._surface = SurfaceRep.box(tuple(float(v) for v in self.lo), tuple(float(v) for v in self.hi), self.solid).to(self.lo.device)
            self._surface_key = key
        return self._surface

    def signed(self, lpos):
        """(d, n): signed distance (positive in the fluid) and the unit normal from the wall into the fluid at the closest wall point, body frame."""
        c, hw = 0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo)
        r = lpos - c
        q = r.abs() - hw                                                          # > 0: outside the box along that axis
        out = q.clamp(min=0).norm(dim=1)
        sd = out + q.max(dim=1).values.clamp(max=0)                               # signed distance to the box, positive outside it
        ax = (q[:, 1] > q[:, 0]).long()                                           # axis of the nearest face plane (the largest q)
        sgn = torch.where(r.gather(1, ax[:, None])[:, 0] >= 0, 1.0, -1.0).to(F64)
        face = torch.zeros_like(lpos).scatter_(1, ax[:, None], sgn[:, None])      # outward normal of the nearest face
        closest = torch.minimum(torch.maximum(lpos, self.lo), self.hi)
        dirv = lpos - closest
        dn = dirv.norm(dim=1, keepdim=True)
        outward = torch.where(dn > 1e-12, dirv / dn.clamp(min=1e-300), face)      # outside the box: from the closest point; inside: the nearest face
        if self.solid == "inside":
            return sd, outward
        return -sd, -face                                                          # fluid inside the box: the wall normal into the fluid is the inward normal of the nearest face



class VolumeRep:
    'Triangle-mesh geometry and topology; no boundary-operation engine.'
    kind = "volume"

    def __init__(self, vertices, elements):
        self.mesh = BoundaryMesh(torch.as_tensor(vertices, dtype=F64), torch.as_tensor(elements, dtype=torch.int32))
        self._grid = None
        self._gridSupport = -1.0

    def to(self, device):
        self.mesh = BoundaryMesh(self.mesh.vertices.to(device), self.mesh.elements.to(device))
        return self

    def bounds(self):
        return self.mesh.vertices.amin(0), self.mesh.vertices.amax(0)



class ImplicitRep:
    """analytic primitive in the body frame; per particle hard switch: tier 3 (curvature expansion) / tier 4 (small obstacle series) / tier 2 (a polygon
    SurfaceRep of the shape, area preserving, edges <= h/16).  Constant boundary fields only."""
    kind = "implicit"

    def __init__(self, shape, policy: Optional[TierPolicy] = None):
        self.shape = shape
        self.policy = policy or TierPolicy()
        self._fallback = {}

    def bounds(self):
        s = self.shape
        if isinstance(s, DiskBody):
            c = torch.as_tensor(s.center, dtype=F64)
            return c - s.radius, c + s.radius
        big = 1e8
        return torch.full((2,), -big, dtype=F64), torch.full((2,), big, dtype=F64)

    def disks(self):
        """a solid disk as a one-disk `DiskArrayRep` (cached)."""
        if getattr(self, "_disks", None) is None:
            self._disks = DiskArrayRep([self.shape.center], [self.shape.radius])
        return self._disks




class SdfRep:
    'Explicit sampled signed-distance geometry and conditioning diagnostics. No integration fallback.'
    kind = "sdf"

    def __init__(self, values, origin, spacing, fallback: Optional[SurfaceRep] = None, maxKappaH: float = 0.5, gradTol: float = 0.1,
                 minCurvatureDenominator: float = 0.25, maxCurvatureVariationH2: float = 0.5):
        self.d = torch.as_tensor(values, dtype=F64)
        self.origin = torch.as_tensor(origin, dtype=F64)
        self.spacing = float(spacing)
        self.fallback = fallback
        self.maxKappaH = maxKappaH
        self.gradTol = gradTol
        if not 0 < minCurvatureDenominator <= 1:
            raise ValueError('minCurvatureDenominator must be in (0, 1]')
        self.minCurvatureDenominator = float(minCurvatureDenominator)
        if not np.isfinite(maxCurvatureVariationH2) or maxCurvatureVariationH2 <= 0:
            raise ValueError('maxCurvatureVariationH2 must be finite and positive')
        self.maxCurvatureVariationH2 = float(maxCurvatureVariationH2)
        self._nodes = None
        self._validity = None
        self._lapGradient = None
        self._warpSdf = None

    @staticmethod
    def fromFunction(fn, lo, hi, spacing, **kw):
        """sample `fn(points[M,2]) -> d` on a regular grid covering [lo, hi]."""
        nx = int(np.ceil((hi[0] - lo[0]) / spacing)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / spacing)) + 1
        X, Y = np.meshgrid(lo[0] + spacing * np.arange(nx), lo[1] + spacing * np.arange(ny), indexing="ij")
        pts = torch.as_tensor(np.stack([X.ravel(), Y.ravel()], 1), dtype=F64)
        return SdfRep(fn(pts).reshape(nx, ny), lo, spacing, **kw)

    def to(self, device):
        self.d, self.origin = self.d.to(device), self.origin.to(device)
        if self.fallback is not None:
            self.fallback.to(device)
        self._nodes = None
        self._validity = None
        self._lapGradient = None
        self._warpSdf = None
        self._contour = None
        return self

    def contour(self):
        """the zero level set of the sampled distance as a `SurfaceRep` (marching squares, linear interpolation on the grid edges; solid = d < 0 on the left of every edge).  The grid must cover the body
        with a margin: either every border node is fluid (d >= 0: the solid is enclosed, counter-clockwise loops, `background = 0`) or every border node is solid (a tank: clockwise loops around the fluid,
        `background = 1`).  Error: the sagitta of the linear pieces, O(spacing^2 kappa), plus the bilinear sampling of the distance itself."""
        if getattr(self, "_contour", None) is None:
            self._contour = _marching_squares(self.d.cpu().numpy(), self.origin.cpu().numpy(), self.spacing).to(self.d.device)
        return self._contour


    def bounds(self):
        ext = torch.as_tensor(self.d.shape, dtype=F64, device=self.d.device) - 1
        return self.origin, self.origin + ext * self.spacing

    def _node_fields(self):
        if self._nodes is None:
            d, s = self.d, self.spacing
            p = torch.nn.functional.pad(d[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            dx = (p[2:, 1:-1] - p[:-2, 1:-1]) / (2 * s)
            dy = (p[1:-1, 2:] - p[1:-1, :-2]) / (2 * s)
            lap = (p[2:, 1:-1] + p[:-2, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] - 4 * d) / (s * s)
            self._nodes = torch.stack([d, dx, dy, lap])
        return self._nodes

    def signed(self, pos):
        """(d, n, kappa, gradNorm) at local points."""
        return self._signed(pos)[:4]

    def _signed(self, pos):
        """Raw jets plus curvature denominator and central-stencil coverage."""
        nodes = self._node_fields()
        nx, ny = self.d.shape
        u = (pos - self.origin) / self.spacing
        uc = torch.stack([u[:, 0].clamp(0, nx - 1), u[:, 1].clamp(0, ny - 1)], 1)
        i0 = torch.stack([uc[:, 0].floor().clamp(0, nx - 2), uc[:, 1].floor().clamp(0, ny - 2)], 1).long()
        t = uc - i0
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                wgt = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
                out = out + wgt[None] * nodes[:, i0[:, 0] + dx, i0[:, 1] + dy]
        d, gx, gy, lap = out
        outside = ((u - uc) * self.spacing).norm(dim=1)             # distance beyond the sampled box: the distance keeps growing
        d = d + outside
        gn = torch.sqrt(gx * gx + gy * gy).clamp(min=1e-300)
        denominator = 1.0-d*lap
        kappa = lap/denominator
        covered = ((u >= 1).all(1) & (u[:, 0] <= nx-2) & (u[:, 1] <= ny-2))
        return d, torch.stack([gx, gy], 1)/gn[:, None], kappa, gn, denominator, covered

    def supportValidity(self, pos, supports):
        """Conservative local-model domain check over the entire support square.

        False excludes the local model; a known full/empty support can still
        bypass it. True bounds interpolated jets, but does not certify
        truncation accuracy or the original subgrid geometry.
        Cached data assumes the sampled field is static, like _node_fields().
        """
        from .sdf_guard import support_validity
        return support_validity(self._validityLevels(), self.origin, self.spacing, pos, supports)

    def _validityLevels(self):
        """Static sparse minima, shared by Torch and fused Warp queries."""
        from .sdf_guard import cell_support_limits, square_minima
        key = (self.maxKappaH, self.gradTol, self.minCurvatureDenominator, self.maxCurvatureVariationH2)
        if self._validity is None or self._validity[0] != key:
            limits = cell_support_limits(self._node_fields(), self.spacing, *key,
                                         lap_gradient=self._laplacianGradient())
            self._validity = (key, square_minima(limits))
        return self._validity[1]

    def curvatureVariation(self, pos):
        """(kappa_s, covered), tangent=(-n_y,n_x), in physical units 1/L².

        For exact SDF jets L=Delta d and D=1-dL, kappa_s=t.grad(L)/D³.
        Central differences of L require a two-node distance stencil. This
        reconstruction is empirical and does not bound variation/subgrid error.
        """
        gradient_nodes = self._laplacianGradient()
        _, n, _, _, denominator, _ = self._signed(pos)
        nx, ny = self.d.shape
        u = (pos-self.origin)/self.spacing
        uc = torch.stack([u[:, 0].clamp(0, nx-1), u[:, 1].clamp(0, ny-1)], 1)
        index = torch.stack([uc[:, 0].floor().clamp(0, nx-2), uc[:, 1].floor().clamp(0, ny-2)], 1).long()
        t = uc-index
        gradient = torch.zeros_like(pos)
        for a in (0, 1):
            for b in (0, 1):
                weight = (t[:, 0] if a else 1-t[:, 0])*(t[:, 1] if b else 1-t[:, 1])
                gradient = gradient+weight[:, None]*gradient_nodes[:, index[:, 0]+a, index[:, 1]+b].T
        tangent = torch.stack([-n[:, 1], n[:, 0]], 1)
        variation = (gradient*tangent).sum(1)/denominator**3
        covered = ((u >= 2).all(1) & (u[:, 0] <= nx-3) & (u[:, 1] <= ny-3))
        return variation, covered

    def _laplacianGradient(self):
        if self._lapGradient is None:
            lap = self._node_fields()[3]
            p = torch.nn.functional.pad(lap[None, None], (1, 1, 1, 1), mode='replicate')[0, 0]
            self._lapGradient = torch.stack([(p[2:, 1:-1]-p[:-2, 1:-1])/(2*self.spacing),
                                             (p[1:-1, 2:]-p[1:-1, :-2])/(2*self.spacing)])
        return self._lapGradient


def _marching_squares(d, origin, spacing):
    """closed polylines of the zero level set of the node values `d` [nx, ny] (positive = fluid) as a `SurfaceRep` with the solid (d < 0) on the left of every edge (see `SdfRep.contour`)."""
    nx, ny = d.shape
    inside = d < 0
    border = np.concatenate([inside[0], inside[-1], inside[1:-1, 0], inside[1:-1, -1]])
    if border.any() and not border.all():
        raise ValueError("SdfRep.contour: the sampled grid must cover the body with a margin (all border nodes fluid, or all solid)")
    background = 1 if border.all() else 0
    verts, vid, edges = [], {}, []

    def vertex(i0, j0, i1, j1):
        key = (i0, j0, i1, j1)
        if key not in vid:
            t = d[i0, j0] / (d[i0, j0] - d[i1, j1])
            vid[key] = len(verts)
            verts.append([origin[0] + spacing * (i0 + t * (i1 - i0)), origin[1] + spacing * (j0 + t * (j1 - j0))])
        return vid[key]

    for i in range(nx - 1):
        for j in range(ny - 1):
            c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]              # counter-clockwise
            f = [bool(inside[a]) for a in c]
            if all(f) or not any(f):
                continue
            exits, entries = [], []                                            # crossings in counter-clockwise order along the cell boundary: solid -> fluid (exit), fluid -> solid (entry)
            for k in range(4):
                a, b = c[k], c[(k + 1) % 4]
                if f[k] != f[(k + 1) % 4]:
                    (exits if f[k] else entries).append((len(exits) + len(entries), vertex(a[0], a[1], b[0], b[1])))
            order = sorted(exits + entries)
            kind = {v: ("x" if (n, v) in exits else "e") for n, v in order}
            seq = [(kind[v], v) for _, v in order]
            solidCentre = bool(d[i:i + 2, j:j + 2].mean() < 0)
            m = len(seq)
            for k in range(m):
                if seq[k][0] == "x":                                           # exit -> the next entry (cuts off the solid corner), or, for a connected solid across a saddle, the previous one
                    step = -1 if (m == 4 and solidCentre) else 1
                    q = (k + step) % m
                    while seq[q][0] != "e":
                        q = (q + step) % m
                    edges.append([seq[k][1], seq[q][1]])
    if not edges:
        raise ValueError("SdfRep.contour: no zero level set in the sampled grid")
    return SurfaceRep(np.asarray(verts, dtype=float), np.asarray(edges, dtype=np.int32), background=background)


class DiskArrayRep:
    'Explicit disk geometry, signed distances and periodic source images.'
    kind = "disks"

    def __init__(self, centres, radii):
        self.centres = torch.as_tensor(centres, dtype=F64).reshape(-1, 2)
        self.radii = torch.as_tensor(radii, dtype=F64).reshape(-1)
        if len(self.centres) != len(self.radii):
            raise ValueError("DiskArrayRep: centres and radii differ in length")
        self._cl = {}
        self._bounds = None

    def to(self, device):
        self.centres, self.radii = self.centres.to(device), self.radii.to(device)
        self._cl, self._bounds = {}, None
        return self

    def bounds(self):
        if self._bounds is None:
            r = self.radii[:, None]
            self._bounds = ((self.centres - r).amin(0), (self.centres + r).amax(0))
        return self._bounds

    def tiled(self, periodic: Periodic, supportMax):
        """this bundle with its periodic images: every disk at every box shift k (|k| <= 2 per periodic axis) whose image intersects the reach of the box around the body-frame origin, [-L/2 - H, L/2 + H]
        per axis (H = `supportMax`).  A query min-imaged into that box then meets every disk it can see, once (support < L / 2), so the loads of the one body are the sum over the rows without double counting.
        The body frame must be the world frame (no rotation) for the offsets to be box lengths."""
        L = periodic.length(self.centres)
        ks = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
        cen, rad = [], []
        for i, j in ks:
            if (i and L[0] == 0) or (j and L[1] == 0):
                continue
            c = self.centres + torch.stack([i * L[0], j * L[1]])
            reach = (c.abs() - 0.5 * L - float(supportMax) - self.radii[:, None])
            keep = ((reach <= 0) | (L == 0)).all(1)
            cen.append(c[keep])
            rad.append(self.radii[keep])
        out = DiskArrayRep(torch.cat(cen), torch.cat(rad)).to(self.centres.device)
        out._tileOf = (len(self.radii), len(out.radii))
        return out

    def signed(self, pos):
        """(d, n): signed distance (positive in the fluid) to the nearest disk and the unit normal into the fluid there, at body-frame points `pos` [N, 2]; no host synchronisation."""
        N = len(pos)
        out_d = torch.full((N,), float("inf"), dtype=F64, device=pos.device)
        out_n = torch.zeros((N, 2), dtype=F64, device=pos.device)
        for lo in range(0, N, 4096):
            v = pos[lo:lo + 4096, None, :] - self.centres[None]                 # [n, M, 2]
            dist = v.norm(dim=2)
            d = dist - self.radii[None]
            k = d.argmin(1)
            ar = torch.arange(len(d), device=pos.device)
            dm = d[ar, k]
            nv = v[ar, k] / dist[ar, k].clamp(min=1e-300)[:, None]
            out_d[lo:lo + 4096], out_n[lo:lo + 4096] = dm, nv
        return out_d, out_n

    def cells(self, supportMax):
        """the static cell list of the centres for the support `supportMax`: cell = supportMax + the largest radius, so every disk within reach of a query is in the 3 x 3 cells around it.  Returns
        (lo [2], cell, nx, ny, start [nx ny + 1] int32, items [M] int32 (disk indices by cell), K): K = the most disks any 3 x 3 block holds (the slots of a row cannot overflow)."""
        key = float(supportMax)
        if key not in self._cl:
            dev = self.centres.device
            cell = key + float(self.radii.max())
            lo = self.centres.amin(0) - cell
            hi = self.centres.amax(0) + cell
            dims = torch.clamp(torch.floor((hi - lo) / cell).long() + 1, min=1)
            nx, ny = int(dims[0]), int(dims[1])
            c = torch.floor((self.centres - lo) / cell).long()
            cid = c[:, 0] * ny + c[:, 1]
            order = torch.argsort(cid, stable=True)
            counts = torch.bincount(cid, minlength=nx * ny).reshape(nx, ny)
            pad = torch.nn.functional.pad(counts[None, None].to(torch.float32), (1, 1, 1, 1))
            block = torch.nn.functional.avg_pool2d(pad, 3, stride=1)[0, 0] * 9.0            # the disks of the 3 x 3 block around every cell
            K = max(1, int(block.max().round()))
            start = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), torch.cumsum(counts.reshape(-1), 0)])
            self._cl[key] = (lo, cell, nx, ny, start.to(torch.int32), order.to(torch.int32), K)
        return self._cl[key]


@dataclass
class BodyField:
    """boundary data of one body (world components): A(x') = a0 + a1 (x' - center); scalar fields: a0 [], a1 [2]; vectors: a0 [2], a1 [2,2]; `rho` the density
    of the boundary (Symmetric mode, Density).
    `perQuery = True`: a0 has a leading dimension N (the field value AT each query position, e.g. a wall pressure extrapolated from the particle itself,
    p_b = p_i + rho g (x' - x_i)) and a1 is the position gradient of that field; surface / implicit / SDF representations only."""
    a0: Optional[torch.Tensor] = None
    a1: Optional[torch.Tensor] = None
    rho: float = 1.0
    perQuery: bool = False

    @staticmethod
    def rigid(body: "Body", rho: float = 1.0):
        """velocity field v(x') = v_c + omega x (x' - c) of a rigidly moving body."""
        w = float(body.angularVelocity)
        dev = body.pose.center.device
        return BodyField(torch.as_tensor(body.linearVelocity, dtype=F64, device=dev),
                         torch.tensor([[0.0, -w], [w, 0.0]], dtype=F64, device=dev), rho)


@dataclass
class Body:
    bodyId: int = 0
    center: tuple = (0.0, 0.0)
    angle: float = 0.0
    linearVelocity: tuple = (0.0, 0.0)
    angularVelocity: float = 0.0
    reps: list = field(default_factory=list)
    linearAcceleration: tuple = (0.0, 0.0)       # prescribed motion: enter the wall pressure condition  dp/dn = rho (g - a_wall) . n
    angularAcceleration: float = 0.0
    periodic: Optional[Periodic] = None          # set by `Scene.setPeriodic`: this body sees the particles at their nearest periodic image (below)
    periodicSupport: float = 0.0                 # the largest kernel support of the particles (the reach of the images)
    bc: str = "noSlip"                           # boundary-condition policy of the wall for the solver (the warpSPH wall closures): 'noSlip' | 'freeSlip' | 'zeros' (wall velocity pinned to 0) | 'constant' (pinned to `bcValue`)
    bcValue: tuple = (0.0, 0.0)                  # the pinned wall velocity of the 'constant' policy

    dtype: object = F64                         # explicit source precision; legacy default unchanged

    def __post_init__(self):
        self.center = torch.as_tensor(self.center, dtype=self.dtype)
        self.linearVelocity = torch.as_tensor(self.linearVelocity, dtype=self.dtype)
        self.linearAcceleration = torch.as_tensor(self.linearAcceleration, dtype=self.dtype)
        self.bcValue = torch.as_tensor(self.bcValue, dtype=self.dtype)

    def accelerationAt(self, world):
        """acceleration of the material points of the body at world positions: a + alpha J s - omega^2 s (s = x - centre)."""
        s = self.relative(world)
        w, al = self.angularVelocity, self.angularAcceleration                 # floats, or 0-d device tensors while a graph is captured (graphstep.py)
        return self.linearAcceleration.to(world.device) + al * torch.stack([-s[:, 1], s[:, 0]], 1) - w * w * s

    def image(self, world):
        """the world points at their nearest periodic image of the body centre, `c + min_image(x - c)` (the points themselves without a periodic box).  A derived copy: the particle positions are never written."""
        if self.periodic is None:
            return world
        return self.center + min_image(world - self.center, self.periodic)

    def relative(self, world):
        """x - centre at the nearest image (lever arms of the loads)."""
        return min_image(world - self.center, self.periodic)

    def toLocal(self, world):
        """body-frame coordinates of world points (nearest image of the body centre in a periodic box)."""
        return self.pose.toLocal(self.image(world))

    @property
    def pose(self):
        cs = getattr(self, "_cs", None)
        if cs is None and isinstance(self.angle, torch.Tensor):
            angle = self.angle.to(device=self.center.device, dtype=torch.promote_types(self.center.dtype, self.angle.dtype))
            cs = (torch.cos(angle), torch.sin(angle))
        return Pose(self.center, self.angle, cs)

    def massProperties(self, rho: float = 1.0):
        """mass, centre of mass (body frame), polar inertia about it of the body's solid at uniform density `rho` (scene/massprops.py)."""
        from .massprops import mass_properties
        return mass_properties(self, rho)

    def move(self, dt: float):
        """explicit Euler pose update (as `warpSPH.rigidBody.integrateRigidBody`); nothing else is rebuilt."""
        self.center = self.center + dt * self.linearVelocity
        self.angle = float(self.angle) + dt * float(self.angularVelocity)
        self.linearVelocity = self.linearVelocity + dt * self.linearAcceleration.to(self.linearVelocity.device)
        self.angularVelocity = float(self.angularVelocity) + dt * float(self.angularAcceleration)


    def tiledRep(self, rep):
        """`rep` with its periodic images for the reach `periodicSupport` of the scene (cached); `rep` itself without a periodic box."""
        if self.periodic is None:
            return rep
        cache = self.__dict__.setdefault("_tileCache", {})
        key = (id(rep), self.periodicSupport)
        if key not in cache:
            cache[key] = self._tile(rep, self.periodicSupport)
        return cache[key]

    def _tile(self, rep, supportMax):
        """a periodic box: the disks of a bundle with the periodic images a query of the box around the body centre can reach (`DiskArrayRep.tiled`); the rep itself otherwise.  Images need the body not to rotate (the image
        offsets are fixed in the body frame); a single compact body needs none (the nearest image of the centre serves every row)."""
        if self.periodic is None or len(rep.radii) < 2:
            if self.periodic is not None:
                self._checkCompact(rep, supportMax)
            return rep
        t = rep.tiled(self.periodic, max(float(supportMax), self.periodicSupport))
        if len(t.radii) > len(rep.radii) and float(self.angle) != 0.0:
            raise NotImplementedError("a bundle with periodic images cannot rotate (its image offsets are fixed in the body frame)")
        return t

    def _checkCompact(self, rep, supportMax):
        """on every periodic axis the body is either COMPACT (extent from the centre + support below half the box length: the nearest image of the centre serves every row) or SPANNING (its bounds cover the whole
        window [-L/2 - H, L/2 + H] around the centre: a plate or wall that is itself periodic, e.g. a channel wall; the geometry is assumed translation invariant by L).  Anything else is refused."""
        lo, hi = rep.bounds()
        L = self.periodic.length(lo)
        H = float(supportMax)
        ext = torch.maximum(lo.abs(), hi.abs())
        compact = ext + H < 0.5 * L
        spanning = (lo <= -0.5 * L - H) & (hi >= 0.5 * L + H)
        if bool(((L > 0) & ~(compact | spanning)).any()):
            raise ValueError("a periodic body must fit its cell (extent + support below half the box length) or span it (cover the box plus a support) on every periodic axis")


    def unbounded(self):
        """Static exterior-solid/half-plane broadphase convention."""
        for rep in self.reps:
            if isinstance(rep,SurfaceRep) and rep.background:
                return True
            if isinstance(rep,BoxRep) and rep.solid == 'outside':
                return True
            if isinstance(rep,ImplicitRep) and (isinstance(rep.shape,HalfPlaneBody) or getattr(rep.shape,'solid',None) == 'outside'):
                return True
            if isinstance(rep,SdfRep) and isinstance(rep.fallback,SurfaceRep) and rep.fallback.background:
                return True
        return False

    def obb(self):
        """Local bounds; cache static geometry, keep live box/surface bounds fresh.

        A cache token owns its representation/tensor inputs. AD/capture never
        reuses a bound reduction from an earlier tape or eager evaluation.
        """
        dev = self.center.device
        controls = tuple(v for r in self.reps for v in
                         (getattr(r, 'vertices', None), getattr(r, 'lo', None), getattr(r, 'hi', None)))
        def token(v):
            return (id(v), v._version) if isinstance(v, torch.Tensor) else None
        geometry = tuple((id(r), r._geometry_key() if isinstance(r, SurfaceRep) else
                          ((token(r.lo), token(r.hi), r.solid) if isinstance(r, BoxRep) else None)) for r in self.reps)
        key = (str(dev), geometry)
        live = any(isinstance(v, torch.Tensor) and
                   (v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None) for v in controls)
        capturing = self.center.is_cuda and torch.cuda.is_current_stream_capturing()
        cache = self.__dict__.setdefault('_obbCache', {})
        if not live and not capturing and key in cache:
            return cache[key]
        los, his = zip(*[r.bounds() for r in self.reps])
        lo, hi = torch.stack([a.to(dev) for a in los]).amin(0), torch.stack([a.to(dev) for a in his]).amax(0)
        if self.periodic is not None and any(isinstance(r, DiskArrayRep) and len(r.radii) > 1 for r in self.reps):
            L = self.periodic.length(lo)
            lo, hi = torch.where(L > 0, -0.5 * L, lo), torch.where(L > 0, 0.5 * L, hi)
        cache.clear()
        if not live and not capturing:
            cache[key] = (lo, hi)
            self._obbInputs = (tuple(self.reps), controls)
        else:
            self.__dict__.pop('_obbInputs', None)
        return lo, hi

    def velocityAt(self, world):
        w = self.angularVelocity
        r = self.relative(world)
        return self.linearVelocity + w * torch.stack([-r[:, 1], r[:, 0]], 1)


class BodyKinematics:
    'Existing batched rigid-body kinematics in Torch; canonical frame copies use Pose.copy_frame_device.'

    def __init__(self, bodies, x, dtype=None):
        dev = x.device
        self.dtype = F64 if dtype is None else dtype
        self.x = x if dtype is None else x.to(dtype)
        x = self.x
        self.C = torch.stack([b.center.to(dev, self.dtype) for b in bodies])                                                       # [B, 2]
        self.periodic = bodies[0].periodic
        self._bodies = bodies
        self._vel = self._acc = self._loc = None
        self.rel = min_image(x[None] - self.C[:, None, :], self.periodic)


    @staticmethod
    def _scalars(vals, dev, dtype=F64):
        """Typed [B] scalars; tensor controls stay attached, constants cache by dtype."""
        if all(isinstance(v, torch.Tensor) for v in vals):
            return torch.stack([v.to(dev, dtype) for v in vals])
        if not any(isinstance(v, torch.Tensor) for v in vals):
            key = (tuple(float(v) for v in vals),str(dev),dtype)
            cached = _KIN_SCALARS.get(key)
            if cached is not None:
                return cached
            if torch.device(dev).type == 'cuda' and torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Warm kinematics scalar constants before CUDA graph capture, or use device scalar tensors')
            # One transfer independent of body count, then a read-only device
            # constant for subsequent eager evaluations and graph capture.
            value = torch.tensor([float(v) for v in vals],dtype=dtype).to(dev)
            _KIN_SCALARS[key] = value
            return value
        return torch.stack([v.to(dev, dtype) if isinstance(v, torch.Tensor) else torch.full((), float(v), dtype=dtype, device=dev) for v in vals])

    @staticmethod
    def _perp(r):
        return torch.stack([-r[..., 1], r[..., 0]], -1)

    @property
    def velocity(self):
        if self._vel is None:
            bs, dev = self._bodies, self.x.device
            w = self._scalars([b.angularVelocity for b in bs], dev, self.dtype)[:, None, None]
            v = torch.stack([b.linearVelocity.to(dev, self.dtype) for b in bs])[:, None, :]
            self._vel = v + w * self._perp(self.rel)
        return self._vel

    @property
    def local(self):
        """`Body.toLocal(x)` of every body: [B, N, 2] body-frame coordinates (nearest image of the centre in a periodic box; the rotation as `Pose.toLocal`)."""
        if self._loc is None:
            bs, dev = self._bodies, self.x.device
            if self.dtype == torch.float32:
                # Do not compute a double trigonometric value and round it at
                # the interface. Captured tensor controls remain live.
                cs = []
                for b in bs:
                    captured = getattr(b, '_cs', None)
                    if captured is None:
                        angle = self._scalars([b.angle], dev, self.dtype)[0]
                        captured = (angle.cos(), angle.sin())
                    cs.append(captured)
            else:
                cs = [b.pose._cs() for b in bs]
            c = self._scalars([t[0] for t in cs], dev, self.dtype)[:, None]
            s = self._scalars([t[1] for t in cs], dev, self.dtype)[:, None]
            Cc = self.C[:, None, :]
            p = self.x[None].expand(len(bs), -1, -1) if self.periodic is None else Cc + self.rel                # Body.image
            d = p - Cc
            self._loc = torch.stack([d[..., 0] * c + d[..., 1] * s, d[..., 1] * c - d[..., 0] * s], -1)
        return self._loc

    @property
    def acceleration(self):
        if self._acc is None:
            bs, dev = self._bodies, self.x.device
            w = self._scalars([b.angularVelocity for b in bs], dev, self.dtype)[:, None, None]
            al = self._scalars([b.angularAcceleration for b in bs], dev, self.dtype)[:, None, None]
            a = torch.stack([b.linearAcceleration.to(dev, self.dtype) for b in bs])[:, None, :]
            self._acc = a + al * self._perp(self.rel) - w * w * self.rel
        return self._acc


class Scene:
    def __init__(self, bodies: List[Body], device="cpu"):
        """Own a body collection without selecting an integration engine."""
        self.bodies = bodies
        self.device = device
        self.periodic = None
        for b in bodies:
            b.center = b.center.to(device)
            b.linearVelocity = b.linearVelocity.to(device)
            b.linearAcceleration = b.linearAcceleration.to(device)         # a host tensor would be copied (a synchronisation) on every `accelerationAt`
            b.bcValue = b.bcValue.to(device)
            for r in b.reps:
                r.to(device) if hasattr(r, "to") else None

    def setPeriodic(self, periodic: Optional[Periodic], support: float = 0.0):
        """a periodic box for all bodies (scene/periodic.py): every body sees the particles at the nearest image of its centre; the representations are rebuilt for the box (cached lowerings are dropped)."""
        self.periodic = periodic
        for b in self.bodies:
            b.periodic, b.periodicSupport = periodic, float(support)
            b.__dict__.pop("_tileCache", None)
            b.__dict__.pop("_fusedCache", None)
            b.__dict__.pop("_obbCache", None)
        return self

    def kinematics(self, x, dtype=None):
        """`BodyKinematics` of all bodies at the positions `x` (one batched evaluation; the last one is kept while `x` (storage and version) and every body state (the identity and in-place version of its pose /
        velocity / acceleration tensors, the value of its python-float rates and angle, the captured (cos, sin)) are unchanged).  None when the bodies do not share one periodic box (use the per-body methods)."""
        bs = self.bodies
        if not bs or any(b.periodic is not bs[0].periodic for b in bs):
            return None

        def tok(v):
            if isinstance(v, torch.Tensor):
                return (id(v), v._version)
            return tuple(tok(u) for u in v) if isinstance(v, tuple) else v

        sig = (x.data_ptr(), x._version, tuple(x.shape), dtype,
               tuple((tok(b.center), tok(b.linearVelocity), tok(b.linearAcceleration), tok(b.angularVelocity), tok(b.angularAcceleration), tok(b.angle), tok(getattr(b, "_cs", None))) for b in bs))
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        controls = (x, *(v for b in bs for v in (b.center, b.angle, b.linearVelocity,
                    b.linearAcceleration, b.angularVelocity, b.angularAcceleration,
                    *(getattr(b, '_cs', None) or ()))))
        differentiating = any(isinstance(v, torch.Tensor) and
                              (v.requires_grad or torch.autograd.forward_ad.unpack_dual(v).tangent is not None)
                              for v in controls)
        cacheable = not (capturing or differentiating)
        hit = self.__dict__.get("_kinCache")
        # A warm eager tensor would bake the old local positions into the
        # graph. Capture the transforms afresh, and never cache graph-owned
        # derived tensors for later eager calls.
        if cacheable and hit is not None and hit[0] == sig:
            return hit[1]
        kin = BodyKinematics(bs, x, dtype=dtype)
        # The signature uses tensor identities; mutable body objects alone do
        # not retain the old input tensors when their fields are replaced.
        kin._controls = controls
        if cacheable:
            self._kinCache = (sig, kin)
        else:
            self.__dict__.pop("_kinCache", None)
        return kin

    def inside(self, points, body=None):
        """True where a world point lies inside the solid of any body (surface loops: winding number; SDF / implicit primitives: negative signed distance, positive = fluid; volume: inside a triangle).
        Not an adjacency query: no support radius, any number of points (the free-surface detector samples the solid around a particle).  `body`: index of one body only."""
        pts = points.to(self.device, torch.float64)
        out = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
        for bi, bd in enumerate(self.bodies):
            if body is not None and bi != body:
                continue
            lp = bd.toLocal(pts)
            for rep in bd.reps:
                if isinstance(rep, SurfaceRep):
                    out |= rep.indicator(lp) > 0.5
                elif isinstance(rep, BoxRep):
                    out |= rep.signed(lp)[0] < 0
                elif isinstance(rep, SdfRep):
                    out |= rep.signed(lp)[0] < 0
                elif isinstance(rep, DiskArrayRep):
                    out |= bd.tiledRep(rep).signed(lp)[0] < 0
                elif isinstance(rep, ImplicitRep):
                    out |= rep.shape.signed(lp)[0] < 0
                elif isinstance(rep, VolumeRep):
                    V, E = rep.mesh.vertices, rep.mesh.elements.long()
                    a, b, c = V[E[:, 0]], V[E[:, 1]], V[E[:, 2]]
                    for k in range(0, len(lp), 20000):                      # chunked point x triangle test (barycentric signs)
                        q = lp[k:k + 20000, None, :]
                        d1 = (q[..., 0] - b[None, :, 0]) * (a[None, :, 1] - b[None, :, 1]) - (a[None, :, 0] - b[None, :, 0]) * (q[..., 1] - b[None, :, 1])
                        d2 = (q[..., 0] - c[None, :, 0]) * (b[None, :, 1] - c[None, :, 1]) - (b[None, :, 0] - c[None, :, 0]) * (q[..., 1] - c[None, :, 1])
                        d3 = (q[..., 0] - a[None, :, 0]) * (c[None, :, 1] - a[None, :, 1]) - (c[None, :, 0] - a[None, :, 0]) * (q[..., 1] - a[None, :, 1])
                        neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
                        pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
                        out[k:k + 20000] |= (~(neg & pos)).any(1)
        return out

    def signed_distance(self, points, body=None, supportMax=None, want_body=False):
        """(d [M], n [M,2], hit [M]) of world points to the solid of one body (or the nearest of all): d > 0 in the fluid, n the unit normal pointing from the wall into the fluid at the closest wall point.
        Surface loops: nearest edge (brute force over the edges, fine for a few dozen); SDF representations: the sampled distance and its gradient; implicit primitives: their own `signed`.  `hit` is False where
        no representation could answer (volume representations).  `want_body`: also return the index [M] of the body the answer belongs to (-1 where `hit` is False)."""
        pts = points.to(self.device, torch.float64)
        M = len(pts)
        bidx = torch.full((M,), -1, dtype=torch.long, device=pts.device)
        best = torch.full((M,), float("inf"), dtype=torch.float64, device=pts.device)
        normal = torch.zeros((M, 2), dtype=torch.float64, device=pts.device)
        hit = torch.zeros(M, dtype=torch.bool, device=pts.device)
        for bi, bd in enumerate(self.bodies):
            if body is not None and bi != body:
                continue
            lp = bd.toLocal(pts)
            for rep in bd.reps:
                if isinstance(rep, SurfaceRep):
                    V = rep.vertices
                    a, b = V[rep.edges[:, 0].long()], V[rep.edges[:, 1].long()]                      # [E,2]
                    e = b - a
                    t = (((lp[:, None, :] - a[None]) * e[None]).sum(2) / (e * e).sum(1)[None]).clamp(0.0, 1.0)
                    c = a[None] + t[..., None] * e[None]                                              # closest points [M,E,2]
                    dist = (lp[:, None, :] - c).norm(dim=2)
                    k = dist.argmin(1)
                    dmin = dist.gather(1, k[:, None])[:, 0]
                    cp = c[torch.arange(M, device=pts.device), k]
                    ins = rep.indicator(lp) > 0.5
                    d = torch.where(ins, -dmin, dmin)
                    # the wall normal into the fluid: the left normal of the edge points INTO the solid (solid on the left), so the fluid normal is the right normal
                    ek = e[k] / e[k].norm(dim=1, keepdim=True)
                    n_loc = torch.stack([ek[:, 1], -ek[:, 0]], 1)
                    # near a vertex the normal is the direction from the closest point to the particle (smooth across corners)
                    dirv = lp - cp
                    dn = dirv.norm(dim=1, keepdim=True)
                    n_loc = torch.where((dn > 1e-12) & (~ins[:, None]), dirv / dn.clamp(min=1e-300), n_loc)
                    n = bd.pose.vecToWorld(n_loc)
                elif isinstance(rep, BoxRep):
                    d, n_loc = rep.signed(lp)
                    n = bd.pose.vecToWorld(n_loc)
                elif isinstance(rep, SdfRep):
                    d, n_loc, _, _ = rep.signed(lp)
                    n = bd.pose.vecToWorld(n_loc)
                elif isinstance(rep, DiskArrayRep):
                    d, n_loc = bd.tiledRep(rep).signed(lp)
                    n = bd.pose.vecToWorld(n_loc)
                elif isinstance(rep, ImplicitRep):
                    d, n_loc, _ = rep.shape.signed(lp)
                    n = bd.pose.vecToWorld(n_loc)
                else:
                    continue
                better = d < best
                best = torch.where(better, d, best)
                normal = torch.where(better[:, None], n, normal)
                bidx = torch.where(better, torch.full_like(bidx, bi), bidx)
                hit |= True
        if want_body:
            return best, normal, hit, bidx
        return best, normal, hit
