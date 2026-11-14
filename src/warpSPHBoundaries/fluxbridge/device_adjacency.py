"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Bounded, reusable CSR for moving particles, without device-to-host transfers.

Uses DeviceSearch's conservative whole-element BVH and periodic enumeration.
A count/scan/fill pipeline writes caller-sized storage; rows are heapsorted by
(element, image) on device. No global padded-capacity sort or float atomics.
"""
from functools import lru_cache
import operator

import numpy as np
import warp as wp

from .device_search import MAX_IMAGES, MAX_SEARCH_BYTES, image_ranges, traverse

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@lru_cache(None)
def _snapshot(dimension, precision):
    real = wp.float32 if precision == 'float32' else wp.float64
    vec = {(2, 'float32'): wp.vec2f, (2, 'float64'): wp.vec2d,
           (3, 'float32'): wp.vec3f, (3, 'float64'): wp.vec3d}[dimension, precision]

    @wp.kernel(module='unique', module_options={'enable_backward': False})
    def copy(positions: wp.array(dtype=vec), supports: wp.array(dtype=real),
             q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
             status: wp.array(dtype=int)):
        i = wp.tid()
        x = wp.vec3d(0.0)
        valid = wp.isfinite(supports[i]) and supports[i] > real(0)
        for axis in range(dimension):
            x[axis] = wp.float64(positions[i][axis])
            valid = valid and wp.isfinite(x[axis])
        if valid:
            q[i] = x
            h[i] = wp.float64(supports[i])
        else:
            # Keep image-range arithmetic finite even on invalid input.
            q[i] = wp.vec3d(0.0)
            h[i] = wp.float64(1.0)
            wp.atomic_max(status, 0, 4)
    return vec, real, copy


@wp.kernel
def _count(tree: wp.uint64, elements: int, q: wp.array(dtype=wp.vec3d),
           h: wp.array(dtype=wp.float64), lower: wp.array(dtype=wp.vec3d), upper: wp.array(dtype=wp.vec3d),
           origin: wp.vec3d, periods: wp.vec3d, ranges: wp.array2d(dtype=wp.int64),
           counts: wp.array(dtype=wp.int64), keys: wp.array(dtype=wp.int64),
           queries: wp.array(dtype=int), shifts: wp.array(dtype=wp.vec3d), status: wp.array(dtype=int)):
    i = wp.tid()
    counts[i] = wp.int64(0)
    if status[0] == 0:
        counts[i] = traverse(tree, i, elements, q, h, lower, upper, origin, periods,
                             ranges, wp.int64(0), False, keys, queries, shifts)


@wp.kernel
def _capacity(offsets: wp.array(dtype=wp.int64), n: int, capacity: wp.int64, status: wp.array(dtype=int)):
    if status[0] == 0 and offsets[n] > capacity:
        status[0] = 3


@wp.func_native(r'''
#define KEY(i) (*reinterpret_cast<int64_t*>((char*)keys.data+(i)*keys.strides[0]))
#define SHIFT(i) (*reinterpret_cast<wp::vec3d*>((char*)shifts.data+(i)*shifts.strides[0]))
auto exchange=[&](int64_t a,int64_t b){
    auto key=KEY(a);KEY(a)=KEY(b);KEY(b)=key;
    auto shift=SHIFT(a);SHIFT(a)=SHIFT(b);SHIFT(b)=shift;
};
auto sift=[&](int64_t root,int64_t size){
    while(root<size/2){
        int64_t child=2*root+1;
        if(child+1<size && KEY(first+child)<KEY(first+child+1))++child;
        if(KEY(first+root)>=KEY(first+child))break;
        exchange(first+root,first+child);root=child;
    }
};
for(int64_t parent=count/2;parent>0;--parent)sift(parent-1,count);
for(int64_t end=count-1;end>0;--end){exchange(first,first+end);sift(0,end);}
return 0;
#undef KEY
#undef SHIFT
''', adj_snippet='')
def _sort_row(first: wp.int64, count: wp.int64, keys: wp.array(dtype=wp.int64),
              shifts: wp.array(dtype=wp.vec3d)) -> int: ...


@wp.kernel
def _fill(tree: wp.uint64, elements: int, q: wp.array(dtype=wp.vec3d),
          h: wp.array(dtype=wp.float64), lower: wp.array(dtype=wp.vec3d), upper: wp.array(dtype=wp.vec3d),
          origin: wp.vec3d, periods: wp.vec3d, ranges: wp.array2d(dtype=wp.int64),
          offsets: wp.array(dtype=wp.int64), keys: wp.array(dtype=wp.int64),
          queries: wp.array(dtype=int), owners: wp.array(dtype=int),
          shifts: wp.array(dtype=wp.vec3d), status: wp.array(dtype=int)):
    i = wp.tid()
    if status[0] == 0:
        first = offsets[i]
        count = traverse(tree, i, elements, q, h, lower, upper, origin, periods,
                         ranges, first, True, keys, queries, shifts)
        ignored = _sort_row(first, count, keys, shifts)
        j = first
        while j < first + count:
            queries[j] = i
            owners[j] = int((keys[j] // wp.int64(MAX_IMAGES)) % wp.int64(elements))
            j += wp.int64(1)


def _size(value, name):
    value = operator.index(value)
    if value < 0 or value > 2**31 - 1:
        raise ValueError(f'{name} must be in [0, 2**31-1]')
    return value


def _array(array, dtype, size, device, name):
    if (not isinstance(array, wp.array) or array.dtype != dtype or array.shape != (size,)
            or array.device != device or not array.is_contiguous):
        raise ValueError(f'{name} must be a contiguous ({size},) Warp {dtype} array on {device}')


class DeviceAdjacency:
    """Reusable CSR workspace bound to a static DeviceSearch and particle count.

    ``update`` accepts device vec2/vec3 positions and scalar supports in the
    selected precision, snapshots them, and rebuilds CSR in place. All arrays
    retain their addresses. Only the prefix ``offsets[query_count]`` is live.
    ``status[0]`` is 0 on success, 1 for periodic integer range, 2 for excessive
    images, 3 for insufficient pair capacity, 4 for invalid positions/supports.
    Consumers MUST gate on status, including overflow. ``check`` is the explicit
    synchronizing diagnostic, to call outside a graph or measured hot loop.

    No automatic version/hash cache: rebuild after positions/supports change,
    including particle reordering. Geometry motion needs a new search. Separate
    workspaces are needed for concurrent streams or snapshots.
    """
    def __new__(cls,search,query_count,pair_capacity,**options):
        if getattr(search,'resident',False):
            from ._resident_search import ResidentAdjacency
            return ResidentAdjacency(search,query_count,pair_capacity,**options)
        return super().__new__(cls)

    def __init__(self, search, query_count, pair_capacity, *, periods=None, precision='float64'):
        self.search = search
        self.device = search.device
        self.query_count = _size(query_count, 'query_count')
        self.pair_capacity = _size(pair_capacity, 'pair_capacity')
        if precision not in ('float32', 'float64'):
            raise ValueError('precision must be float32 or float64')
        self.precision = precision
        d = search.dimension
        self.periodic = tuple(periods) if periods is not None else (0.,) * d
        if len(self.periodic) != d or any(not np.isfinite(v) or v < 0 for v in self.periodic):
            raise ValueError('periods must be finite nonnegative lengths; zero is nonperiodic')
        n, k = self.query_count, self.pair_capacity
        if n * search.count * MAX_IMAGES > 2**63 - 1:
            raise ValueError('device adjacency sort-key range exceeded')
        # q/h + image ranges + counts/offsets, and key/query/owner/shift per pair.
        if n * 96 + k * 40 + 20 > MAX_SEARCH_BYTES:
            raise ValueError('device adjacency storage exceeds 1 GiB budget')
        self.periods3 = wp.vec3d(*(self.periodic + (0.,) * (3 - d)))
        self.vec, self.real, self._copy = _snapshot(d, precision)
        kw = dict(device=self.device)
        self.positions = wp.empty(n, dtype=wp.vec3d, **kw)
        self.supports = wp.empty(n, dtype=wp.float64, **kw)
        self.ranges = wp.empty((n, 6), dtype=wp.int64, **kw)
        self.counts = wp.zeros(n + 1, dtype=wp.int64, **kw)
        self.offsets = wp.zeros_like(self.counts)
        self.keys = wp.empty(k, dtype=wp.int64, **kw)
        self.query = wp.empty(k, dtype=int, **kw)
        self.element = wp.empty_like(self.query)
        self.shift = wp.empty(k, dtype=wp.vec3d, **kw)
        self.status = wp.zeros(1, dtype=int, **kw)
        self._built = False

    @property
    def array_bytes(self):
        return sum(a.capacity for a in (self.positions, self.supports, self.ranges, self.counts,
                   self.offsets, self.keys, self.query, self.element, self.shift, self.status))

    def update(self, positions, supports):
        """Rebuild on the current Warp stream; no readback or array allocation."""
        s = self.search
        if s.geometry.revision != s.revision:
            raise ValueError('stale device search geometry; rebuild the BVH')
        n = self.query_count
        _array(positions, self.vec, n, self.device, 'positions')
        _array(supports, self.real, n, self.device, 'supports')
        self.status.zero_()
        if n:
            wp.launch(self._copy, n, inputs=[positions, supports, self.positions, self.supports, self.status], device=self.device)
        if n and s.count:
            wp.launch(image_ranges, n, inputs=[self.positions, self.supports, self.periods3,
                      s.low, s.high, self.ranges, self.status], device=self.device)
            common = [s.bvh.id, s.count, self.positions, self.supports, s.lower, s.upper,
                      wp.vec3d(s.origin), self.periods3, self.ranges]
            wp.launch(_count, n, inputs=common + [self.counts, self.keys, self.query, self.shift, self.status], device=self.device)
            wp.utils.array_scan(self.counts, self.offsets, inclusive=False)
            wp.launch(_capacity, 1, inputs=[self.offsets, n, wp.int64(self.pair_capacity), self.status], device=self.device)
            wp.launch(_fill, n, inputs=common + [self.offsets, self.keys, self.query, self.element, self.shift, self.status], device=self.device)
        else:
            self.offsets.zero_()
        self._built = True
        return self

    def check(self):
        """Synchronize and raise on invalid input/overflow. Return live pair count."""
        if not self._built:
            raise RuntimeError('adjacency has not been updated')
        code = int(self.status.numpy()[0])
        if code == 3:
            required = int(self.offsets.numpy()[-1])
            raise OverflowError(f'adjacency needs {required} pairs; capacity is {self.pair_capacity}; recreate workspace')
        if code:
            raise ValueError({1: 'periodic image integer range exceeded', 2: 'exceeds 4096 periodic images per query',
                              4: 'finite positions and positive supports required'}[code])
        return int(self.offsets.numpy()[-1])
