"""Whole-element traversal of the SPH particle compact-hash layout.

Borrows sortedPositions/sortedSupports/sortIndex/hashTable/sortedCellTable and
integer indexing from warpSPHCore compactHash (source eea63bd). Torch inputs use
zero-copy Warp views; no Core builder, global dtype setting or native dispatch is
invoked. Explicit device cell width/radius bounds replace host grid readbacks.
"""
from functools import lru_cache
from types import SimpleNamespace
import operator
import warp as wp
from .wp_func import functions
from .device_buffers import require_array
from ._integer_ops import Scan64, MergePairs


@wp.func
def _hash(x: int,y: int,length: int):
    # Identical uint32 wrap and primes to compactHash/wp_hashCells.py.
    return int((wp.uint32(x)*wp.uint32(73856093)+wp.uint32(y)*wp.uint32(19349663))%wp.uint32(length))


@wp.func
def _sift(values: wp.array(dtype=int),first: int,size: int,initial: int):
    root=initial
    while root<size//2:
        child=2*root+1
        if child+1<size and values[first+child]<values[first+child+1]:child=child+1
        if values[first+root]>=values[first+child]:break
        temp=values[first+root];values[first+root]=values[first+child];values[first+child]=temp
        root=child


@wp.kernel(enable_backward=False)
def _sort_rows(offsets: wp.array(dtype=int),owners: wp.array(dtype=int),status: wp.array(dtype=int)):
    q=wp.tid()
    if status[0]==0:
        first=offsets[q];size=offsets[q+1]-first;parent=size//2
        while parent>0:parent=parent-1;_sift(owners,first,size,parent)
        end=size-1
        while end>0:
            temp=owners[first];owners[first]=owners[first+end];owners[first+end]=temp
            _sift(owners,first,end,0);end=end-1


@wp.kernel(enable_backward=False)
def _join_status(source: wp.array(dtype=int),status: wp.array(dtype=int)):
    if source[0]!=0:wp.atomic_max(status,0,source[0])


@lru_cache(None)
def kernels(precision,index_type):
    api=functions(precision);real,vec,power=api.real,api.vec,api.power
    margin=64*(2**-23 if precision=='float32' else 2**-52)
    tiny=1e-2 if precision=='float32' else 1e-4
    max_cells=2**24 if precision=='float32' else 2**31-1

    @wp.kernel(module='unique',enable_backward=False)
    def parameters(qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),
                   bound: wp.array(dtype=real),status: wp.array(dtype=int)):
        valid=wp.isfinite(width[0]) and width[0]>real(0.0) and wp.isfinite(bound[0]) and bound[0]>real(0.0)
        for j in range(2):valid=valid and wp.isfinite(qmin[j]) and cells[j]>0 and cells[j]<=max_cells
        if not valid:wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def ranges(lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),qmin: wp.array(dtype=real),
               cells: wp.array(dtype=int),width: wp.array(dtype=real),bound: wp.array(dtype=real),
               capacity: wp.int64,starts: wp.array(dtype=wp.vec2i),sizes: wp.array(dtype=wp.vec2i),
               counts: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
        e=wp.tid();valid=wp.isfinite(width[0]) and width[0]>real(0.0) and wp.isfinite(bound[0]) and bound[0]>real(0.0)
        first=wp.vec2i(0);size=wp.vec2i(0)
        for j in range(2):
            valid=valid and cells[j]>0 and wp.isfinite(qmin[j])
            lo=(lower[e][j]-bound[0]-qmin[j])/width[0]
            hi=(upper[e][j]+bound[0]-qmin[j])/width[0]
            valid=valid and wp.isfinite(lo) and wp.isfinite(hi)
            if valid:
                padding=real(margin)*wp.max(real(1.0),wp.max(wp.abs(lo),wp.abs(hi)))
                first[j]=int(wp.clamp(wp.floor(lo-padding),real(0.0),real(cells[j]-1)))
                last=int(wp.clamp(wp.floor(hi+padding),real(0.0),real(cells[j]-1)))
                size[j]=last-first[j]+1
        count=wp.int64(size[0])*wp.int64(size[1]);counts[e]=wp.int64(0)
        starts[e]=first;sizes[e]=size
        if not valid:wp.atomic_max(status,0,4)
        elif count>capacity:wp.atomic_max(status,0,3)
        else:counts[e]=count

    @wp.kernel(module='unique',enable_backward=False)
    def tasks(starts: wp.array(dtype=wp.vec2i),sizes: wp.array(dtype=wp.vec2i),offsets: wp.array(dtype=wp.int64),
              live: wp.array(dtype=wp.int64),status: wp.array(dtype=int),owners: wp.array(dtype=int),cells: wp.array(dtype=wp.vec2i)):
        i=wp.tid();owners[i]=-1;cells[i]=wp.vec2i(0)
        if status[0]==0 and wp.int64(i)<live[0]:
            lo=int(0);hi=starts.shape[0]
            while lo<hi:
                mid=lo+(hi-lo)//2
                if offsets[mid+1]<=wp.int64(i):lo=mid+1
                else:hi=mid
            local=int(wp.int64(i)-offsets[lo]);size=sizes[lo]
            owners[i]=lo;cells[i]=starts[lo]+wp.vec2i(local%size[0],local//size[0])

    @wp.kernel(module='unique',enable_backward=False)
    def snapshot(source: wp.array(dtype=vec),radius: wp.array(dtype=real),scales: wp.array(dtype=int),
                 q: wp.array(dtype=vec),h: wp.array(dtype=real),status: wp.array(dtype=int)):
        i=wp.tid();x=source[i];r=radius[i]
        valid=wp.isfinite(r) and r>real(0.0)
        for j in range(3):valid=valid and wp.isfinite(x[j])
        valid=valid and x[2]==real(0.0)
        if valid:
            for k in range(scales.shape[0]):
                f=power(r,scales[k]);g=power(r,wp.abs(scales[k]))
                valid=valid and wp.isfinite(f) and f>real(0.0) and wp.isfinite(g) and g>real(0.0)
        q[i]=x;h[i]=r
        if not valid:h[i]=real(-1.0);wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def verify(sorted_q: wp.array2d(dtype=real),sorted_h: wp.array(dtype=real),order: wp.array(dtype=index_type),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),bound: wp.array(dtype=real),seen: wp.array(dtype=int),status: wp.array(dtype=int),
               qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),
               hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64)):
        slot=wp.tid();i=wp.int64(order[slot]);valid=status[0]==0 and i>=wp.int64(0) and i<wp.int64(q.shape[0])
        if valid:
            wp.atomic_add(seen,int(i),1)
            for j in range(2):valid=valid and sorted_q[slot,j]==q[int(i)][j]
            valid=valid and sorted_h[slot]==h[int(i)] and h[int(i)]<=bound[0]
            # Validate cell membership too: copying sorted positions without
            # rebuilding the caller's index must not silently drop pairs.
            cell=wp.vec2i(0)
            for j in range(2):
                t=(sorted_q[slot,j]-qmin[j])/width[0]
                valid=valid and wp.isfinite(t)
                if wp.isfinite(t):cell[j]=int(wp.clamp(wp.floor(t),real(0.0),real(cells[j]-1)))
            found=int(0)
            if valid:
                linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
                bucket=_hash(cell[0],cell[1],hash_table.shape[0]);begin=hash_table[bucket,0];length=hash_table[bucket,1]
                valid=begin>=0 and length>0 and begin<=cell_table.shape[0] and length<=cell_table.shape[0]-begin
                if valid:
                    for c in range(begin,begin+length):
                        if cell_table[c,0]==linear:
                            first=cell_table[c,1];count=cell_table[c,2]
                            if first>=wp.int64(0) and count>wp.int64(0) and first<=wp.int64(slot) and wp.int64(slot)-first<count:found=found+1
            valid=valid and found==1
        if not valid:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def verify_seen(seen: wp.array(dtype=int),status: wp.array(dtype=int)):
        if seen[wp.tid()]!=1:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def verify_parameters(source_min: wp.array(dtype=real),source_cells: wp.array(dtype=int),source_width: wp.array(dtype=real),source_bound: wp.array(dtype=real),
                          qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),bound: wp.array(dtype=real),status: wp.array(dtype=int)):
        valid=source_width[0]==width[0] and source_bound[0]==bound[0]
        for j in range(2):valid=valid and source_min[j]==qmin[j] and source_cells[j]==cells[j]
        if not valid:wp.atomic_max(status,0,5)

    @wp.func
    def candidate(qi: int,e: int,lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),
                  spans: wp.array(dtype=real),q: wp.array(dtype=vec),h: wp.array(dtype=real),status: wp.array(dtype=int)):
        distance=real(0.0)
        for j in range(2):
            delta=wp.max(real(0.0),wp.max(lower[e][j]-q[qi][j],q[qi][j]-upper[e][j]))/h[qi]
            distance=distance+delta*delta
        inside=distance<=real(1.0)+real(margin)
        if inside and spans[e]/h[qi]<real(tiny):wp.atomic_max(status,0,4)
        return inside

    @wp.kernel(module='unique',enable_backward=False)
    def count_cells(work_elements: wp.array(dtype=int),work_cells: wp.array(dtype=wp.vec2i),live: wp.array(dtype=wp.int64),
               sorted_positions: wp.array2d(dtype=real),order: wp.array(dtype=index_type),hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64),
               cells: wp.array(dtype=int),lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),spans: wp.array(dtype=real),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),lanes: int,counts: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
        task,lane=wp.tid()
        if status[0]==0 and wp.int64(task)<live[0]:
            e=work_elements[task];cell=work_cells[task]
            linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
            bucket=_hash(cell[0],cell[1],hash_table.shape[0])
            begin=hash_table[bucket,0];length=hash_table[bucket,1]
            if length<0 or begin< -1 or begin>cell_table.shape[0] or length>cell_table.shape[0]-wp.max(begin,0) or (length>0 and begin<0):wp.atomic_max(status,0,5)
            else:
                for c in range(begin,begin+length):
                    if cell_table[c,0]==linear:
                        first=cell_table[c,1];end=first+cell_table[c,2]
                        if first<wp.int64(0) or end>wp.int64(order.shape[0]) or end<first:wp.atomic_max(status,0,5)
                        else:
                            slot=first+wp.int64(lane)
                            while slot<end:
                                qi=int(order[int(slot)])
                                if candidate(qi,e,lower,upper,spans,q,h,status):wp.atomic_add(counts,qi,wp.int64(1))
                                slot=slot+wp.int64(lanes)

    @wp.kernel(module='unique',enable_backward=False)
    def fill_cells(work_elements: wp.array(dtype=int),work_cells: wp.array(dtype=wp.vec2i),live: wp.array(dtype=wp.int64),
               sorted_positions: wp.array2d(dtype=real),order: wp.array(dtype=index_type),hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64),
               cells: wp.array(dtype=int),lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),spans: wp.array(dtype=real),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),lanes: int,offsets: wp.array(dtype=int),cursors: wp.array(dtype=int),pq: wp.array(dtype=int),pe: wp.array(dtype=int),status: wp.array(dtype=int)):
        task,lane=wp.tid()
        if status[0]==0 and wp.int64(task)<live[0]:
            e=work_elements[task];cell=work_cells[task]
            linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
            bucket=_hash(cell[0],cell[1],hash_table.shape[0])
            begin=hash_table[bucket,0];length=hash_table[bucket,1]
            if length<0 or begin< -1 or begin>cell_table.shape[0] or length>cell_table.shape[0]-wp.max(begin,0) or (length>0 and begin<0):wp.atomic_max(status,0,5)
            else:
                for c in range(begin,begin+length):
                    if cell_table[c,0]==linear:
                        first=cell_table[c,1];end=first+cell_table[c,2]
                        if first<wp.int64(0) or end>wp.int64(order.shape[0]) or end<first:wp.atomic_max(status,0,5)
                        else:
                            slot=first+wp.int64(lane)
                            while slot<end:
                                qi=int(order[int(slot)])
                                if candidate(qi,e,lower,upper,spans,q,h,status):row=offsets[qi]+wp.atomic_add(cursors,qi,1);pq[row]=qi;pe[row]=e
                                slot=slot+wp.int64(lanes)

    return SimpleNamespace(**locals())


@wp.kernel(enable_backward=False)
def _capacity(offsets: wp.array(dtype=wp.int64),capacity: wp.int64,status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
    total=offsets[offsets.shape[0]-1]
    if total>capacity:wp.atomic_max(status,0,3)
    live[0]=total
    if status[0]!=0:live[0]=wp.int64(0)


@wp.kernel(enable_backward=False)
def _offsets(source: wp.array(dtype=wp.int64),status: wp.array(dtype=int),out: wp.array(dtype=int)):
    i=wp.tid();out[i]=0
    if status[0]==0:out[i]=int(source[i])


@wp.kernel(enable_backward=False)
def _reverse_keys(pe: wp.array(dtype=int),live: wp.array(dtype=wp.int64),status: wp.array(dtype=int),
                  keys: wp.array(dtype=wp.int64),values: wp.array(dtype=int)):
    row=wp.tid();capacity=wp.int64(pe.shape[0])
    key=wp.int64(9223372036854775807)-capacity+wp.int64(row)
    if status[0]==0 and wp.int64(row)<live[0]:key=wp.int64(pe[row])*capacity+wp.int64(row)
    keys[row]=key;values[row]=row


@wp.kernel(enable_backward=False)
def _reverse_offsets(keys: wp.array(dtype=wp.int64),status: wp.array(dtype=int),out: wp.array(dtype=int)):
    e=wp.tid();lo=int(0);hi=keys.shape[0];key=wp.int64(e)*wp.int64(keys.shape[0])
    if status[0]==0:
        while lo<hi:
            mid=lo+(hi-lo)//2
            if keys[mid]<key:lo=mid+1
            else:hi=mid
    out[e]=lo


def _size(value,name):
    value=operator.index(value)
    if not 0<=value<=2**31-1:raise ValueError(f'{name} must fit nonnegative int32')
    return value


def _view(value):
    if isinstance(value,wp.array):return value
    if type(value).__module__.startswith('torch'):
        return wp.from_torch(value)  # Borrow exact dtype/device; no tensor .to(), .cpu() or copies.
    raise ValueError('compact-hash arrays must be Warp arrays or zero-copy Torch tensors')


class PreparedSearch:
    def __init__(self,geometry,*,particle_grid,cell_width,support_bound,cell_capacity,device='cpu',precision=None):
        self.geometry=geometry;self.revision=geometry.revision;self.device=wp.get_device(device);self.precision=geometry.precision
        if self.device!=geometry.device or precision not in (None,self.precision):raise ValueError('search dtype/device must match geometry')
        if particle_grid.D!=2:raise ValueError('triangle particle-grid traversal requires dimension 2')
        self.resident=True;self.dimension=2;self.count=geometry.element_count;self.api=functions(self.precision)
        self.lanes=32 if self.device.is_cuda else 1
        self.particle_grid=particle_grid
        self.producer_status=getattr(particle_grid,'status',None)
        if self.producer_status is not None:
            require_array(self.producer_status,(1,),wp.int32,self.device,'particle-grid status')
        self.sorted_positions=_view(particle_grid.sortedPositions);self.sorted_supports=_view(particle_grid.sortedSupports)
        self.sort_index=_view(particle_grid.sortIndex);self.hash_table=_view(particle_grid.hashTable);self.cell_table=_view(particle_grid.sortedCellTable)
        self.source_min=_view(particle_grid.qMin);self.source_cells=_view(particle_grid.numCells)
        self.source_width=_view(cell_width);self.source_bound=_view(support_bound)
        self.particle_count=self.sorted_positions.shape[0]
        n=self.particle_count
        for name,array,shape,dtype in (
            ('sortedPositions',self.sorted_positions,(n,2),self.api.real),('sortedSupports',self.sorted_supports,(n,),self.api.real),
            ('qMin',self.source_min,(2,),self.api.real),('numCells',self.source_cells,(2,),wp.int32),
            ('cell_width',self.source_width,(1,),self.api.real),('support_bound',self.source_bound,(1,),self.api.real)):
            require_array(array,shape,dtype,self.device,name)
        if self.sort_index.dtype not in (wp.int32,wp.int64):raise ValueError('sortIndex must be int32/int64')
        require_array(self.sort_index,(n,),self.sort_index.dtype,self.device,'sortIndex')
        for name,array,dtype,columns in (('hashTable',self.hash_table,wp.int32,2),('sortedCellTable',self.cell_table,wp.int64,3)):
            if array.ndim!=2 or array.shape[1]!=columns:raise ValueError(name+' has an incompatible compact-hash layout')
            require_array(array,array.shape,dtype,self.device,name)
        if not self.hash_table.shape[0]:raise ValueError('compact hash needs at least one bucket')
        self.cell_capacity=_size(cell_capacity,'cell_capacity')
        if self.cell_capacity*12+(self.count+1)*64>2**30:raise ValueError('cell task storage exceeds 1 GiB budget')
        self.kernels=kernels(self.precision,self.sort_index.dtype);kw=dict(device=self.device)
        self.qmin=wp.clone(self.source_min);self.cells=wp.clone(self.source_cells)
        self.width=wp.clone(self.source_width);self.support_bound=wp.clone(self.source_bound)
        self.status=wp.clone(geometry.status)
        wp.launch(self.kernels.parameters,1,inputs=[self.qmin,self.cells,self.width,self.support_bound,self.status],**kw)
        starts=wp.empty(self.count,dtype=wp.vec2i,**kw);sizes=wp.empty_like(starts)
        counts=wp.zeros(self.count+1,dtype=wp.int64,**kw);scan=Scan64(self.count+1,self.device)
        self.cell_live=wp.zeros(1,dtype=wp.int64,**kw)
        self.work_elements=wp.empty(self.cell_capacity,dtype=int,**kw);self.work_cells=wp.empty(self.cell_capacity,dtype=wp.vec2i,**kw)
        if self.count:wp.launch(self.kernels.ranges,self.count,inputs=[geometry.lower,geometry.upper,self.qmin,self.cells,self.width,self.support_bound,wp.int64(self.cell_capacity),starts,sizes,counts,self.status],**kw)
        scan.run(counts)
        wp.launch(_capacity,1,inputs=[scan.output,wp.int64(self.cell_capacity),self.status,self.cell_live],**kw)
        if self.cell_capacity:wp.launch(self.kernels.tasks,self.cell_capacity,inputs=[starts,sizes,scan.output,self.cell_live,self.status,self.work_elements,self.work_cells],**kw)
        self.cell_offsets=scan.output
        self.array_bytes=sum(a.capacity for a in (self.qmin,self.cells,self.width,self.support_bound,self.status,self.cell_live,self.work_elements,self.work_cells,self.cell_offsets))
        self.build_scratch_bytes=starts.capacity+sizes.capacity+counts.capacity+scan.array_bytes-scan.output.capacity

    def check(self):
        code=int(self.status.numpy()[0])
        if code==3:raise OverflowError('element-cell task capacity exceeded; recreate search with a larger cell_capacity')
        if code:raise ValueError('invalid device geometry or particle-grid parameters')
        return int(self.cell_live.numpy()[0])

    def workspace(self,query_count,pair_capacity,*,periods=None,precision=None,scales=None,status_source=None,build_reverse=True):
        if query_count!=self.particle_count:raise ValueError('query count must match the borrowed particle grid')
        return ResidentAdjacency(self,query_count,pair_capacity,periods=periods,precision=precision,scales=scales,status_source=status_source,build_reverse=build_reverse)

    def prepare(self,*args,**kwargs):
        raise ValueError('use workspace(...).update(typed_queries,supports) with an up-to-date particle grid')


class ResidentAdjacency:
    def __init__(self,search,query_count,pair_capacity,*,periods=None,precision=None,scales=None,status_source=None,build_reverse=True):
        if periods is not None and (len(periods)!=2 or any(periods)):raise NotImplementedError('resident selected-type periodic search requires two zero periods')
        if precision not in (None,search.precision):raise ValueError('adjacency precision must match device geometry')
        self.search=search;self.device=search.device;self.precision=search.precision;self.resident=True
        self.query_count=_size(query_count,'query_count');self.pair_capacity=_size(pair_capacity,'pair_capacity')
        if self.query_count!=search.particle_count:raise ValueError('query count must match the borrowed particle grid')
        self.api=search.api;n=self.query_count;k=self.pair_capacity;kw=dict(device=self.device)
        scalar_bytes=4 if self.precision=='float32' else 8
        if n*(4*scalar_bytes+64)+k*(3*scalar_bytes+32)+(search.count+1)*4>2**30:
            raise ValueError('resident adjacency/scan/sort storage exceeds 1 GiB budget')
        self.positions=wp.empty(n,dtype=self.api.vec,**kw);self.supports=wp.empty(n,dtype=self.api.real,**kw)
        self.query=wp.empty(k,dtype=int,**kw);self.element=wp.empty_like(self.query)
        self.shift=wp.zeros(k,dtype=self.api.vec,**kw)
        self.counts=wp.zeros(n+1,dtype=wp.int64,**kw);self.scan=Scan64(n+1,self.device)
        self.offsets=wp.empty(n+1,dtype=int,**kw);self.live_count=wp.zeros(1,dtype=wp.int64,**kw)
        self.status=wp.empty(1,dtype=int,**kw)
        self.build_reverse=bool(build_reverse)
        self.sort=MergePairs(k,self.device) if self.build_reverse else None
        self.reverse=self.sort.sorted_values if self.build_reverse else wp.empty(0,dtype=int,**kw)
        self.reverse_offsets=wp.empty(search.count+1 if self.build_reverse else 0,dtype=int,**kw)
        self.scales=wp.empty(0,dtype=int,**kw) if scales is None else scales
        self.status_source=search.geometry.status if status_source is None else status_source
        self.cursors=wp.empty(n,dtype=int,**kw);self.seen=wp.empty(n,dtype=int,**kw)
        self._built=False
        self.array_bytes=sum(getattr(self,name).capacity for name in ('positions','supports','query','element','shift','counts','offsets','live_count','status','reverse_offsets','cursors','seen'))+self.scan.array_bytes+(self.sort.array_bytes if self.build_reverse else 0)

    def update(self,positions,supports):
        s=self.search;n=self.query_count;kw=dict(device=self.device)
        require_array(positions,(n,),self.api.vec,self.device,'positions')
        require_array(supports,(n,),self.api.real,self.device,'supports')
        if s.geometry.revision is not s.revision:raise ValueError('stale geometry snapshot')
        wp.copy(self.status,s.status)
        if s.producer_status is not None:
            wp.launch(_join_status,1,inputs=[s.producer_status,self.status],**kw)
        wp.launch(_join_status,1,inputs=[self.status_source,self.status],**kw)
        self.seen.zero_()
        self.counts.zero_()
        self.cursors.zero_()
        if n:
            wp.launch(s.kernels.snapshot,n,inputs=[positions,supports,self.scales,self.positions,self.supports,self.status],**kw)
            wp.launch(s.kernels.verify,n,inputs=[s.sorted_positions,s.sorted_supports,s.sort_index,self.positions,self.supports,
                      s.support_bound,self.seen,self.status,s.qmin,s.cells,s.width,s.hash_table,s.cell_table],**kw)
            wp.launch(s.kernels.verify_seen,n,inputs=[self.seen,self.status],**kw)
        wp.launch(s.kernels.verify_parameters,1,inputs=[s.source_min,s.source_cells,s.source_width,s.source_bound,
                  s.qmin,s.cells,s.width,s.support_bound,self.status],**kw)
        if s.cell_capacity:
            wp.launch(s.kernels.count_cells,(s.cell_capacity,s.lanes),inputs=self._common()+[self.counts,self.status],**kw)
        self.scan.run(self.counts)
        wp.launch(_capacity,1,inputs=[self.scan.output,wp.int64(self.pair_capacity),self.status,self.live_count],**kw)
        wp.launch(_offsets,n+1,inputs=[self.scan.output,self.status,self.offsets],**kw)
        if s.cell_capacity:
            wp.launch(s.kernels.fill_cells,(s.cell_capacity,s.lanes),inputs=self._common()+[self.offsets,self.cursors,self.query,self.element,self.status],**kw)
        if n:wp.launch(_sort_rows,n,inputs=[self.offsets,self.element,self.status],**kw)
        if self.build_reverse and self.pair_capacity:
            wp.launch(_reverse_keys,self.pair_capacity,inputs=[self.element,self.live_count,self.status,self.sort.keys[0],self.sort.values[0]],**kw)
            self.sort.run()
        if self.build_reverse:wp.launch(_reverse_offsets,s.count+1,inputs=[self.sort.sorted_keys,self.status,self.reverse_offsets],**kw)
        self._built=True
        return self

    def _common(self):
        s=self.search
        return [s.work_elements,s.work_cells,s.cell_live,s.sorted_positions,s.sort_index,s.hash_table,s.cell_table,
                s.cells,s.geometry.lower,s.geometry.upper,s.geometry.spans,self.positions,self.supports,s.lanes]

    def check(self):
        if not self._built:raise RuntimeError('adjacency has not been updated')
        self.search.check()
        code=int(self.status.numpy()[0])
        if code==3:
            required=int(self.scan.output.numpy()[-1])
            raise OverflowError(f'adjacency needs {required} pairs; capacity is {self.pair_capacity}')
        if code:raise ValueError('stale/invalid particle grid' if code==5 else 'invalid device geometry/query/support or conditioning/scaling domain')
        return int(self.live_count.numpy()[0])
