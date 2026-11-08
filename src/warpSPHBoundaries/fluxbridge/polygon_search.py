"""Persistent exact segment CSR and indexed solid classification for 2D loops."""
import numpy as np
import warp as wp

from ..edge.predicates import cross2_f64
from .device_adjacency import _array, _size, _snapshot, _capacity
from .device_search import MAX_SEARCH_BYTES

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@wp.func_native(r'''
#define AT(a,i) (*reinterpret_cast<decltype(a.data)>((char*)a.data+(i)*a.strides[0]))
auto outward=[](double x,bool up){
    float v=static_cast<float>(wp::min(1e38,wp::max(-1e38,x)));
    union {float f; uint32_t u;} a;a.f=v;
    if(v==0)a.u=up?1u:0x80000001u;
    else if((v>0)==up)++a.u;else --a.u;
    return a.f;
};
wp::vec3d p=AT(q,qi);double radius=AT(h,qi);wp::vec3f lo,hi;
for(int a=0;a<3;++a){lo[a]=outward(p[a]-origin[a]-radius,false);hi[a]=outward(p[a]-origin[a]+radius,true);}
auto query=wp::bvh_query_aabb(tree,lo,hi,-1);int eid=0;int64_t found=0;
while(wp::bvh_query_next(query,eid,FLT_MAX)){
    auto a=AT(endpoints,2*eid),b=AT(endpoints,2*eid+1);
    double dx=b[0]-a[0],dy=b[1]-a[1],length=wp::sqrt(dx*dx+dy*dy);
    double tx=dx/length,ty=dy/length;
    double px=(p[0]-a[0])/radius,py=(p[1]-a[1])/radius;
    double t=wp::min(length/radius,wp::max(0.,px*tx+py*ty));
    double ex=px-t*tx,ey=py-t*ty;
    // Projection cancellation grows with the endpoint/support ratio. Retain
    // uncertain tangencies conservatively rather than dropping interactions.
    double margin=1.4210854715202004e-14*(1.+wp::abs(px)+wp::abs(py)+wp::abs(t));
    double limit=1.+margin;
    if(ex*ex+ey*ey>limit*limit)continue;
    if(write){AT(edges,first+found)=eid;AT(queries,first+found)=qi;}
    ++found;
}
return found;
#undef AT
''', adj_snippet='')
def _traverse(tree: wp.uint64, qi: int, q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
              endpoints: wp.array(dtype=wp.vec3d), origin: wp.vec3d, first: wp.int64, write: bool,
              edges: wp.array(dtype=int), queries: wp.array(dtype=int)) -> wp.int64: ...


@wp.func_native(r'''
#define KEY(i) (*reinterpret_cast<int*>((char*)edges.data+(i)*edges.strides[0]))
auto exchange=[&](int64_t a,int64_t b){int tmp=KEY(a);KEY(a)=KEY(b);KEY(b)=tmp;};
auto sift=[&](int64_t root,int64_t size){
    while(root<size/2){int64_t child=2*root+1;
        if(child+1<size && KEY(first+child)<KEY(first+child+1))++child;
        if(KEY(first+root)>=KEY(first+child))break;
        exchange(first+root,first+child);root=child;}
};
for(int64_t parent=count/2;parent>0;--parent)sift(parent-1,count);
for(int64_t end=count-1;end>0;--end){exchange(first,first+end);sift(0,end);}
return 0;
#undef KEY
''', adj_snippet='')
def _sort(first: wp.int64, count: wp.int64, edges: wp.array(dtype=int)) -> int: ...


@wp.kernel
def _count(tree: wp.uint64, q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
           endpoints: wp.array(dtype=wp.vec3d), origin: wp.vec3d,
           counts: wp.array(dtype=wp.int64), edges: wp.array(dtype=int), queries: wp.array(dtype=int),
           status: wp.array(dtype=int)):
    i = wp.tid()
    counts[i] = wp.int64(0)
    if status[0] == 0:
        counts[i] = _traverse(tree, i, q, h, endpoints, origin, wp.int64(0), False, edges, queries)


@wp.kernel
def _fill(tree: wp.uint64, q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
          endpoints: wp.array(dtype=wp.vec3d), origin: wp.vec3d,
          offsets: wp.array(dtype=wp.int64), edges: wp.array(dtype=int), queries: wp.array(dtype=int),
          status: wp.array(dtype=int)):
    i = wp.tid()
    if status[0] == 0:
        first = offsets[i]
        count = _traverse(tree, i, q, h, endpoints, origin, first, True, edges, queries)
        ignored = _sort(first, count, edges)


@wp.kernel
def _classify(q: wp.array(dtype=wp.vec3d), h: wp.array(dtype=wp.float64),
              endpoints: wp.array(dtype=wp.vec3d), fractions: wp.array(dtype=wp.vec2d),
              low: wp.vec2d, high: wp.vec2d, cells: int, background: wp.float64,
              occupied: wp.array(dtype=int), cached: wp.array(dtype=wp.float64),
              starts: wp.array(dtype=int), items: wp.array(dtype=int),
              supplied: wp.array(dtype=wp.float64), use_supplied: bool,
              indicator: wp.array(dtype=wp.float64), contained: wp.array(dtype=int), status: wp.array(dtype=int)):
    i = wp.tid()
    value = wp.float64(0.0)
    contained[i] = 0
    if status[0] == 0:
        distance = wp.float64(0.0)
        for axis in range(2):
            extent = wp.max(wp.abs(q[i][axis]-low[axis]), wp.abs(q[i][axis]-high[axis]))/h[i]
            distance += extent*extent
        if distance < wp.float64(1.0)-wp.float64(1.4210854715202004e-14):
            contained[i] = 1
        if use_supplied:
            value = supplied[i]
            if not wp.isfinite(value) or value < wp.float64(0.0) or value > wp.float64(1.0):
                wp.atomic_max(status, 0, 4)
                value = wp.float64(0.0)
        else:
            value = background
            p = wp.vec2d(q[i][0], q[i][1])
            if p[0] >= low[0] and p[0] <= high[0] and p[1] >= low[1] and p[1] <= high[1]:
                cx = wp.clamp(int(wp.floor((p[0]-low[0])/(high[0]-low[0])*wp.float64(cells))), 0, cells-1)
                cy = wp.clamp(int(wp.floor((p[1]-low[1])/(high[1]-low[1])*wp.float64(cells))), 0, cells-1)
                cell = cx*cells+cy
                if occupied[cell] == 0:
                    value = cached[cell]
                else:
                    winding = int(0)
                    boundary = wp.float64(-1.0)
                    for j in range(starts[cy], starts[cy+1]):
                        e = items[j]
                        a = endpoints[2*e]
                        b = endpoints[2*e+1]
                        ax = (a[0]-p[0])/h[i]
                        ay = (a[1]-p[1])/h[i]
                        bx = (b[0]-p[0])/h[i]
                        by = (b[1]-p[1])/h[i]
                        cross = cross2_f64(ax, ay, bx, by)
                        if a[1] <= p[1] and p[1] < b[1] and cross > wp.float64(0.0):
                            winding += 1
                        if b[1] <= p[1] and p[1] < a[1] and cross < wp.float64(0.0):
                            winding -= 1
                        if cross == wp.float64(0.0) and ax*bx+ay*by <= wp.float64(0.0):
                            boundary = wp.float64(0.5)
                            if ax == wp.float64(0.0) and ay == wp.float64(0.0):
                                boundary = fractions[e][0]
                            elif bx == wp.float64(0.0) and by == wp.float64(0.0):
                                boundary = fractions[e][1]
                    value = background+wp.float64(winding)
                    if boundary >= wp.float64(0.0):
                        value = boundary
    indicator[i] = value


def classification_tables(endpoints, background, cells):
    """Support-independent cell occupancy and y-bin crossings; construction only."""
    low = endpoints.min(axis=(0, 1)); high = endpoints.max(axis=(0, 1))
    scaled = (endpoints-low)/(high-low)*cells
    first = np.floor(np.nextafter(scaled.min(axis=1), -np.inf)).astype(int).clip(0, cells-1)
    last = np.floor(np.nextafter(scaled.max(axis=1), np.inf)).astype(int).clip(0, cells-1)
    occupied = np.zeros((cells, cells), np.int32)
    bins = [[] for _ in range(cells)]
    for e, (a, b) in enumerate(zip(first, last)):
        occupied[a[0]:b[0]+1, a[1]:b[1]+1] = 1
        for y in range(a[1], b[1]+1):bins[y].append(e)
    cached = np.full((cells, cells), float(background))
    for y, ids in enumerate(bins):
        xs = np.flatnonzero(occupied[:, y] == 0)
        if not len(xs) or not ids:continue
        p = low+(np.stack([xs+.5, np.full(len(xs), y+.5)], axis=1)/cells)*(high-low)
        a = endpoints[ids, 0];b = endpoints[ids, 1]
        ax = a[None, :, 0]-p[:, None, 0];ay = a[None, :, 1]-p[:, None, 1]
        bx = b[None, :, 0]-p[:, None, 0];by = b[None, :, 1]-p[:, None, 1]
        cross = ax*by-ay*bx
        up = (a[None, :, 1] <= p[:, None, 1]) & (p[:, None, 1] < b[None, :, 1]) & (cross > 0)
        down = (b[None, :, 1] <= p[:, None, 1]) & (p[:, None, 1] < a[None, :, 1]) & (cross < 0)
        cached[xs, y] += (up.astype(int)-down).sum(axis=1)
    starts = np.concatenate([[0], np.cumsum([len(b) for b in bins])]).astype(np.int32)
    return low, high, occupied.ravel(), cached.ravel(), starts, np.array(sum(bins, []), np.int32)


class PolygonAdjacency:
    """Fixed-count, bounded particle-edge CSR and solid indicator; no periodic images.

    update() has no readback or Warp-array allocation. Only offsets[N] entries
    are live, gated on status==0. check() is the explicit synchronizing check.
    Caller-supplied indicators must be finite solid fractions in [0,1], including
    half/angle fractions on edges/vertices, at the current query positions.
    """
    def __init__(self, evaluator, query_count, pair_capacity):
        self.evaluator = evaluator
        self.device = evaluator.device
        self.query_count = _size(query_count, 'query_count')
        self.pair_capacity = _size(pair_capacity, 'pair_capacity')
        n, k = self.query_count, self.pair_capacity
        if 60*n+8*k+20 > MAX_SEARCH_BYTES:
            raise ValueError('polygon adjacency storage exceeds 1 GiB budget')
        self.vec, self.real, self._copy = _snapshot(2, evaluator.api.precision)
        kw = dict(device=self.device)
        self.positions = wp.empty(n, dtype=wp.vec3d, **kw)
        self.supports = wp.empty(n, dtype=wp.float64, **kw)
        self.counts = wp.zeros(n+1, dtype=wp.int64, **kw)
        self.offsets = wp.zeros_like(self.counts)
        self.query = wp.empty(k, dtype=int, **kw)
        self.element = wp.empty_like(self.query)
        self.indicator = wp.zeros(n, dtype=wp.float64, **kw)
        self.contained = wp.zeros(n, dtype=int, **kw)
        self.status = wp.zeros(1, dtype=int, **kw)
        self._built = False

    @property
    def array_bytes(self):
        return sum(a.capacity for a in (self.positions, self.supports, self.counts, self.offsets,
                                       self.query, self.element, self.indicator, self.contained, self.status))

    def update(self, positions, supports, *, indicator=None):
        n, e = self.query_count, self.evaluator
        if e.geometry.revision != e.search.revision:
            raise ValueError('stale polygon geometry; rebuild the evaluator')
        _array(positions, self.vec, n, self.device, 'positions')
        _array(supports, self.real, n, self.device, 'supports')
        if indicator is not None:_array(indicator, wp.float64, n, self.device, 'indicator')
        self.status.zero_()
        if n:
            wp.launch(self._copy, n, inputs=[positions, supports, self.positions, self.supports, self.status], device=self.device)
            common = [e.search.bvh.id, self.positions, self.supports, e.endpoints, wp.vec3d(e.search.origin)]
            wp.launch(_count, n, inputs=common+[self.counts, self.element, self.query, self.status], device=self.device)
            wp.utils.array_scan(self.counts, self.offsets, inclusive=False)
            wp.launch(_capacity, 1, inputs=[self.offsets, n, wp.int64(self.pair_capacity), self.status], device=self.device)
            wp.launch(_fill, n, inputs=common+[self.offsets, self.element, self.query, self.status], device=self.device)
            wp.launch(_classify, n, inputs=[self.positions, self.supports, e.endpoints, e.fractions,
                      e.low, e.high, e.cells, wp.float64(e.background), e.occupied, e.cached, e.bin_starts, e.bin_items,
                      indicator if indicator is not None else self.indicator, indicator is not None,
                      self.indicator, self.contained, self.status], device=self.device)
        else:self.offsets.zero_()
        self._built = True
        return self

    def check(self):
        if not self._built:raise RuntimeError('adjacency has not been updated')
        code = int(self.status.numpy()[0])
        if code == 3:
            raise OverflowError(f'adjacency needs {int(self.offsets.numpy()[-1])} pairs; capacity is {self.pair_capacity}; recreate workspace')
        if code:raise ValueError('finite positions, positive supports and solid indicators in [0,1] required')
        return int(self.offsets.numpy()[-1])
