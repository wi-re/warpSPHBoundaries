"""Compact polygon-edge flux with reusable device CSR and solid indicators.

Filled simple polygons, holes and their exterior complements; no triangulation,
periodic images, moving meshes or solver dispatch. Loops must not intersect.
"""
from functools import lru_cache
from types import SimpleNamespace
import operator

import numpy as np
import warp as wp

from ..edge.predicates import cross2_f64
from . import _solid_code as codegen
from .device_search import DeviceSearch, MAX_SEARCH_BYTES
from .geometry import fingerprint
from .polygon_search import PolygonAdjacency, classification_tables
from .solid import solid_functions, _condition_source
from .solid_step import SolidStep, _kernels as solid_kernels


@lru_cache(None)
def polygon_functions(kernel='w2', precision='float64', bundle='lean', registers=None):
    """Reuse the straight-edge recurrence, replacing exterior flux by an indicator.

    Flux arithmetic is fp64 or protected fp32. Search and consistent orientation
    predicates use fp64 for both. Each edge stores endpoints, normal, tangent.
    """
    base = solid_functions(2, kernel, precision, bundle, registers)
    real, vec, Geometry = base.real, base.vec, base.Geometry
    source = _condition_source(codegen.triangle(kernel, bundle, precision, compact_edge=True), base.conditioning)
    source = source.replace('g.data_low', 'geometry_low').replace('g.data', 'geometry_data')
    if base.conditioning == 'protected':
        @wp.func_native(source)
        def native(x: vec, h: real, tet: int, side: int, unsplit: int, output: wp.array2d(dtype=real), row: int,
                   geometry_data: wp.array2d(dtype=vec), geometry_low: wp.array2d(dtype=vec)) -> real: ...
        @wp.func
        def element(x: vec, h: real, edge: int, side: int, unsplit: int, output: wp.array2d(dtype=real), row: int, g: Geometry) -> real:
            return native(x, h, edge, side, unsplit, output, row, g.data, g.data_low)
    else:
        @wp.func_native(source)
        def native(x: vec, h: real, tet: int, side: int, unsplit: int, output: wp.array2d(dtype=real), row: int,
                   geometry_data: wp.array2d(dtype=vec)) -> real: ...
        @wp.func
        def element(x: vec, h: real, edge: int, side: int, unsplit: int, output: wp.array2d(dtype=real), row: int, g: Geometry) -> real:
            return native(x, h, edge, side, unsplit, output, row, g.data)

    @wp.kernel(module='unique', cuda_max_registers=registers,
               module_options={'enable_backward': False, 'fuse_fp': False, 'max_unroll': 1})
    def evaluate(q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
                 queries: wp.array(dtype=int), edges: wp.array(dtype=int), endpoints: wp.array(dtype=wp.vec3d),
                 offsets: wp.array(dtype=wp.int64), contained: wp.array(dtype=int), n: int, status: wp.array(dtype=int),
                 geometry: Geometry, pairs: wp.array2d(dtype=real)):
        i = wp.tid()
        if status[0] == 0 and wp.int64(i) < offsets[n]:
            qi = queries[i]
            edge = edges[i]
            a = (endpoints[2*edge]-q[qi])/h[qi]
            b = (endpoints[2*edge+1]-q[qi])/h[qi]
            cross = cross2_f64(a[0], a[1], b[0], b[1])
            side = int(0)
            if cross > wp.float64(0.0):side = 1
            elif cross < wp.float64(0.0):side = -1
            ignored = element(vec(q[qi]), real(h[qi]), edge, side, contained[qi], pairs, i, geometry)

    @wp.kernel(module='unique', module_options={'enable_backward': False})
    def assemble(pairs: wp.array2d(dtype=real), offsets: wp.array(dtype=wp.int64),
                 indicator: wp.array(dtype=wp.float64), contained: wp.array(dtype=int), background: wp.float64, status: wp.array(dtype=int), aggregate: wp.array2d(dtype=real)):
        channel, query = wp.tid()
        total = wp.float64(0.0)
        if status[0] == 0:
            # Full-support corrections: lambda=1, Cov=identity; other channels=0.
            correction = indicator[query]
            if contained[query] != 0:correction = background
            if channel == 0:
                total = correction
            if wp.static(bundle not in ('density', 'pressure')):
                if channel == 3 or channel == 5:total = correction
            j = offsets[query]
            while j < offsets[query+1]:
                total += wp.float64(pairs[channel, j])
                j += wp.int64(1)
        aggregate[channel, query] = real(total)
    values = vars(base).copy()
    values.update(element=element, kernel=evaluate, assemble=assemble)
    return SimpleNamespace(**values)


def _loop(points, ccw, precision):
    p = np.array(points, dtype=np.float64, copy=True)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('finite polygon loop [V,2] with at least three vertices required')
    if precision == 'float32':
        with np.errstate(over='ignore'):p = p.astype(np.float32).astype(np.float64)
    if not np.isfinite(p).all() or np.any(np.abs(p-p[0]) > 1e37):
        raise ValueError('polygon coordinates exceed finite local BVH range')
    d = np.roll(p, -1, axis=0)-p
    if np.any(np.linalg.norm(d, axis=1) == 0):
        raise ValueError('unrepresentable coordinates or zero-length polygon edge')
    local = p.astype(np.longdouble)-p[0].astype(np.longdouble)
    area = np.sum(local[:, 0]*np.roll(local[:, 1], -1)-local[:, 1]*np.roll(local[:, 0], -1))
    if area == 0:raise ValueError('degenerate polygon loop')
    if (area > 0) != ccw:p = p[::-1].copy()
    return p


class PolygonEvaluator:
    """Static simple polygon with optional disjoint holes, or its complement.

    Input winding is normalized. Holes must lie inside the outer loop; all loops
    must be simple, mutually nonintersecting and nondegenerate (intersection and
    nesting are caller contracts, not checked). solid='outside' represents a
    fluid domain inside the polygon, with solid outside and inside its holes.
    Geometry is frozen and rounded to the selected precision at construction.
    """
    def __init__(self, points, *, holes=(), solid='inside', device='cpu', kernel='w2',
                 precision='float64', bundle='lean', registers=None, cells=None):
        if solid not in ('inside', 'outside'):raise ValueError('solid must be inside or outside')
        self.api = polygon_functions(kernel, precision, bundle, registers)
        self.device = wp.get_device(device)
        self.kernel = kernel
        self.registers = registers
        self.background = int(solid == 'outside')
        loops = [_loop(points, solid == 'inside', precision)]
        loops += [_loop(h, solid != 'inside', precision) for h in holes]
        self.loops = tuple(loops)
        endpoints = np.concatenate([np.stack([p, np.roll(p, -1, axis=0)], axis=1) for p in loops])
        fractions = []
        for p in loops:
            t = np.roll(p, -1, axis=0)-p;t /= np.linalg.norm(t, axis=1)[:, None]
            prev = np.roll(t, 1, axis=0)
            angle = np.arctan2(prev[:, 0]*t[:, 1]-prev[:, 1]*t[:, 0], (prev*t).sum(axis=1))
            f = (np.pi-angle)/(2*np.pi)
            fractions.extend(np.stack([f, np.roll(f, -1)], axis=1))
        count = len(endpoints)
        self.cells = operator.index(cells) if cells is not None else min(128, max(4, int(np.ceil(np.sqrt(count)))))
        if not 1 <= self.cells <= 512:raise ValueError('classification cells must be in [1,512]')
        tables = classification_tables(endpoints, self.background, self.cells)
        low, high, occupied, cached, starts, items = tables
        if count*232+occupied.nbytes+cached.nbytes+starts.nbytes+items.nbytes > MAX_SEARCH_BYTES:
            raise ValueError('polygon static arrays exceed 1 GiB budget')
        bounds = np.stack([endpoints.min(axis=1), endpoints.max(axis=1)], axis=1)
        self.geometry = SimpleNamespace(dimension=2, elements=endpoints, bounds=bounds, revision=fingerprint(endpoints))
        self.search = DeviceSearch(self.geometry, device=self.device)
        kw = dict(device=self.device)
        self.endpoints = wp.array(np.pad(endpoints.reshape(-1, 2), ((0, 0), (0, 1))), dtype=wp.vec3d, **kw)
        self.fractions = wp.array(fractions, dtype=wp.vec2d, **kw)
        self.low, self.high = wp.vec2d(low), wp.vec2d(high)
        self.occupied = wp.array(occupied, dtype=int, **kw)
        self.cached = wp.array(cached, dtype=wp.float64, **kw)
        self.bin_starts = wp.array(starts, dtype=int, **kw)
        self.bin_items = wp.array(items, dtype=int, **kw)
        tangents = endpoints[:, 1]-endpoints[:, 0];tangents /= np.linalg.norm(tangents, axis=1)[:, None]
        normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)
        data = np.pad(np.concatenate([endpoints, normals[:, None], tangents[:, None]], axis=1), ((0, 0), (0, 0), (0, 1)))
        hi = data.astype(np.float32) if precision == 'float32' else data
        self.prepared = self.api.Geometry()
        self.prepared.dimension = 2
        self.prepared.data = wp.array(hi, dtype=self.api.vec, **kw)
        if self.api.conditioning == 'protected':
            self.prepared.data_low = wp.array(data-hi.astype(float), dtype=self.api.vec, **kw)
        self.prepared.edges = wp.empty(0, dtype=wp.vec4i, **kw)
        for array in (*loops, endpoints, bounds):array.flags.writeable = False

    @property
    def array_bytes(self):
        arrays = [self.endpoints, self.fractions, self.occupied, self.cached, self.bin_starts,
                  self.bin_items, self.prepared.data, self.prepared.edges]
        if self.api.conditioning == 'protected':arrays.append(self.prepared.data_low)
        return self.search.array_bytes+sum(a.capacity for a in arrays)

    def adjacency(self, query_count, pair_capacity):
        return PolygonAdjacency(self, query_count, pair_capacity)

    @classmethod
    def box(cls, lo, hi, *, solid='inside', **options):
        """Rectangle, including a fluid-domain rectangle with solid='outside'."""
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if lo.shape != (2,) or hi.shape != (2,) or not np.all(hi > lo):
            raise ValueError('finite rectangle bounds lo < hi required')
        return cls([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]], solid=solid, **options)

    def simulation(self, query_count, pair_capacity):
        return PolygonStep(self, query_count, pair_capacity)


class PolygonStep(SolidStep):
    """Solid moment cache built from compact particle-edge pairs plus indicator.

    contract() and the output layout match SolidStep. update() also accepts a
    caller-supplied fp64 solid indicator. No periodic images are implemented.
    """
    def __init__(self, evaluator, query_count, pair_capacity):
        self.evaluator = evaluator
        self.adjacency = evaluator.adjacency(query_count, pair_capacity)
        self.device = evaluator.device
        self.query_count = self.adjacency.query_count
        self.pair_capacity = self.adjacency.pair_capacity
        self.labels = evaluator.api.labels
        self.status = self.adjacency.status
        self._evaluate = evaluator.api.kernel
        self._assemble = evaluator.api.assemble
        _, _, self._contract, self.vector = solid_kernels(2, evaluator.kernel, evaluator.api.precision,
            evaluator.api.bundle, evaluator.registers, evaluator.api.conditioning)
        api = evaluator.api;n, k = self.query_count, self.pair_capacity
        scalar_bytes = 4 if api.precision == 'float32' else 8
        if self.adjacency.array_bytes+(api.channels*(k+n)+4*n)*scalar_bytes > MAX_SEARCH_BYTES:
            raise ValueError('polygon simulation workspace exceeds 1 GiB budget')
        self.pairs = wp.empty((api.channels, k), dtype=api.real, device=self.device)
        self.aggregate = wp.zeros((api.channels, n), dtype=api.real, device=self.device)
        self.contraction = wp.zeros(n, dtype=self.vector, device=self.device)
        self._zero_gradient = wp.zeros_like(self.contraction)
        self._ready = False

    def update(self, positions, supports, *, indicator=None):
        a, e = self.adjacency, self.evaluator
        a.update(positions, supports, indicator=indicator)
        if self.pair_capacity:
            wp.launch(self._evaluate, self.pair_capacity, inputs=[a.positions, a.supports, a.query, a.element,
                      e.endpoints, a.offsets, a.contained, self.query_count, a.status, e.prepared, self.pairs], device=self.device)
        if self.query_count:
            wp.launch(self._assemble, (len(self.labels), self.query_count), inputs=[self.pairs, a.offsets,
                      a.indicator, a.contained, wp.float64(e.background), a.status, self.aggregate], device=self.device)
        self._ready = True
        return self
