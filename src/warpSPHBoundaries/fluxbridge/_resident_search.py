"""Whole-element traversal of the SPH particle compact-hash layout.

Borrows sortedPositions/sortedSupports/sortIndex/hashTable/sortedCellTable and
integer indexing from warpSPHCore compactHash (source eea63bd). Torch inputs use
zero-copy Warp views; no Core builder, global dtype setting or native dispatch is
invoked. Explicit device cell width/radius bounds replace host grid readbacks.
"""
from functools import lru_cache
from types import SimpleNamespace
import operator
from numbers import Integral
import warp as wp
from .wp_func import functions
from .device_buffers import require_array,array_span
from ._integer_ops import Scan64, MergePairs
from ._device_lifetime import advance


@wp.func
def _hash(x: int,y: int,z: int,length: int):
    # Identical uint32 wrap and primes to compactHash/wp_hashCells.py.
    return int((wp.uint32(x)*wp.uint32(73856093)+wp.uint32(y)*wp.uint32(19349663)+wp.uint32(z)*wp.uint32(83492791))%wp.uint32(length))


@wp.kernel(enable_backward=False)
def _join_status(source: wp.array(dtype=int),status: wp.array(dtype=int)):
    if source[0]!=0:wp.atomic_max(status,0,source[0])


@lru_cache(None)
def frame_kernels(precision,dimension,periodic):
    from warpSPHCore.math.wp_distance import project_mod,_modulo_distance_value
    api=functions(precision);real,vec=api.real,api.vec
    tolerance=64*(2**-23 if precision=='float32' else 2**-52)
    corner_count=1<<dimension

    @wp.func
    def local(world:vec,center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
              low:wp.array(dtype=real),high:wp.array(dtype=real),flags:wp.array(dtype=bool)):
        delta=world
        for j in range(dimension):
            if wp.static(periodic):
                if flags[j]:delta[j]=project_mod(delta[j],low[j],high[j])
                delta[j]=_modulo_distance_value(delta[j],center[j],flags[j],low[j],high[j])
            else:delta[j]=delta[j]-center[j]
        result=vec(real(0.0))
        for j in range(dimension):
            for k in range(dimension):result[j]=result[j]+rotation[k,j]*delta[k]
        return result

    @wp.func
    def image_shift(world:vec,shift:vec,center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                    low:wp.array(dtype=real),high:wp.array(dtype=real),flags:wp.array(dtype=bool)):
        # Queries retain their nearest-centre coordinates. Express each existing
        # element image relative to that same query image, then rotate its offset.
        # Compact bodies produce zero; spanning tiles retain the necessary shifts.
        relative=shift
        for j in range(dimension):
            if wp.static(periodic):
                if flags[j]:
                    x=project_mod(world[j],low[j],high[j]);length=high[j]-low[j]
                    d=_modulo_distance_value(x,center[j],True,low[j],high[j])
                    winding=wp.round(((x-center[j])-d)/length)
                    relative[j]=relative[j]-winding*length
        result=vec(real(0.0))
        for j in range(dimension):
            for k in range(dimension):result[j]=result[j]+rotation[k,j]*relative[k]
        return result

    @wp.func
    def source_translation(world:vec,delta:vec,image:vec,center:wp.array(dtype=real),
                           low:wp.array(dtype=real),high:wp.array(dtype=real),flags:wp.array(dtype=bool)):
        # delta is the displacement from the closest frame-origin image.
        # image is the extra translation from that image to the chosen body.
        translation=vec(real(0.))
        for axis in range(dimension):
            if flags[axis]:
                length=high[axis]-low[axis]
                winding=wp.round(((world[axis]-center[axis])-delta[axis])/length)
                translation[axis]=(winding+image[axis]/length)*length
        return translation

    @wp.func
    def wrapped_translation(original:vec,snapshot:vec,translation:vec,low:wp.array(dtype=real),
                            high:wp.array(dtype=real),flags:wp.array(dtype=bool)):
        image=translation
        for axis in range(dimension):
            if flags[axis]:
                length=high[axis]-low[axis]
                query_winding=wp.round((original[axis]-snapshot[axis])/length)
                source_winding=wp.round(translation[axis]/length)
                image[axis]=(source_winding-query_winding)*length
        return image

    @wp.kernel(module='unique',enable_backward=False)
    def guard(center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        valid=bool(True)
        for i in range(dimension):
            valid=valid and wp.isfinite(center[i])
            for j in range(dimension):
                value=real(0.0)
                for k in range(dimension):value=value+rotation[k,i]*rotation[k,j]
                target=real(0.0)
                if i==j:target=real(1.0)
                valid=valid and wp.isfinite(value) and wp.abs(value-target)<=real(tolerance)
        a=vec(rotation[0,0],rotation[1,0],real(0.0));b=vec(rotation[0,1],rotation[1,1],real(0.0))
        determinant=a[0]*b[1]-a[1]*b[0]
        if wp.static(dimension==3):
            a[2]=rotation[2,0];b[2]=rotation[2,1]
            determinant=wp.dot(wp.cross(a,b),vec(rotation[0,2],rotation[1,2],rotation[2,2]))
        if not valid or determinant<=real(0.0):wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def bounds(lower:wp.array(dtype=vec),upper:wp.array(dtype=vec),center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
               world_lower:wp.array(dtype=vec),world_upper:wp.array(dtype=vec),status:wp.array(dtype=int)):
        e=wp.tid();lo=vec(real(wp.inf));hi=vec(real(-wp.inf))
        if status[0]==0:
            for corner in range(corner_count):
                p=lower[e];world=vec(real(0.0))
                for j in range(dimension):
                    if corner&(1<<j):p[j]=upper[e][j]
                for j in range(dimension):
                    world[j]=center[j]
                    for k in range(dimension):world[j]=world[j]+rotation[j,k]*p[k]
                    lo[j]=wp.min(lo[j],world[j]);hi[j]=wp.max(hi[j],world[j])
            valid=bool(True)
            for j in range(dimension):
                valid=valid and wp.isfinite(lo[j]) and wp.isfinite(hi[j])
            if not valid:wp.atomic_max(status,0,4)
        if wp.static(dimension==2):lo[2]=real(0.0);hi[2]=real(0.0)
        world_lower[e]=lo;world_upper[e]=hi

    @wp.kernel(module='unique',enable_backward=False)
    def queries(world:wp.array2d(dtype=real),center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                low:wp.array(dtype=real),high:wp.array(dtype=real),flags:wp.array(dtype=bool),out:wp.array(dtype=vec),status:wp.array(dtype=int)):
        i=wp.tid();p=vec(real(0.0));valid=status[0]==0
        for j in range(dimension):p[j]=world[i,j];valid=valid and wp.isfinite(p[j])
        value=vec(real(wp.nan))
        if valid:value=local(p,center,rotation,low,high,flags)
        for j in range(dimension):valid=valid and wp.isfinite(value[j])
        if not valid:wp.atomic_max(status,0,4)
        out[i]=value

    @wp.kernel(module='unique',enable_backward=False)
    def gate_queries(out:wp.array(dtype=vec),status:wp.array(dtype=int)):
        if status[0]!=0:out[wp.tid()]=vec(real(wp.nan))

    @wp.kernel(module='unique',enable_backward=False)
    def vectors(source:wp.array2d(dtype=real),rotation:wp.array2d(dtype=real),inverse:bool,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid();valid=status[0]==0;value=vec(real(0.0))
        for j in range(dimension):
            for k in range(dimension):
                factor=rotation[j,k]
                if inverse:factor=rotation[k,j]
                value[j]=value[j]+factor*source[i,k]
            valid=valid and wp.isfinite(value[j])
        if not valid:wp.atomic_max(status,0,4)
        for j in range(dimension):out[i,j]=value[j]

    @wp.kernel(module='unique',enable_backward=False)
    def gate_vectors(out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:
            i,j=wp.tid();out[i,j]=real(wp.nan)

    @wp.kernel(module='unique',enable_backward=False)
    def tensors(source:wp.array3d(dtype=real),rotation:wp.array2d(dtype=real),inverse:bool,out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid();valid=status[0]==0
        # Finite Cartesian contraction, with one row held locally. No N-tensor
        # temporary or retained transformed material field is manufactured.
        for j in range(dimension):
            row=vec(real(0.0))
            for b in range(dimension):
                for a in range(dimension):
                    left=rotation[j,a]
                    if inverse:left=rotation[a,j]
                    row[b]=row[b]+left*source[i,a,b]
            for k in range(dimension):
                value=real(0.0)
                for b in range(dimension):
                    right=rotation[k,b]
                    if inverse:right=rotation[b,k]
                    value=value+row[b]*right
                out[i,j,k]=value;valid=valid and wp.isfinite(value)
        if not valid:wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def gate_tensors(out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:
            i,j,k=wp.tid();out[i,j,k]=real(wp.nan)

    return SimpleNamespace(**locals())


@lru_cache(None)
def kernels(precision,index_type,dimension=2,images=False,framed=False,discs=False):
    from warpSPHCore.math.wp_distance import project_mod
    api=functions(precision);real,vec,power=api.real,api.vec,api.power
    frame=frame_kernels(precision,dimension,images)
    margin=64*(2**-23 if precision=='float32' else 2**-52)
    tiny=1e-2 if precision=='float32' else 1e-4
    max_cells=2**24 if precision=='float32' else 2**31-1
    if discs:
        from ._disc_circle import circle_functions
        disc_overlap=circle_functions(precision).overlap

    @wp.func
    def greater(a: int,sa: vec,b: int,sb: vec):
        result=a>b
        if a==b:
            result=sa[0]>sb[0]
            if sa[0]==sb[0]:
                result=sa[1]>sb[1]
                if sa[1]==sb[1]:result=sa[2]>sb[2]
        return result

    @wp.func
    def sift(values: wp.array(dtype=int),shifts: wp.array(dtype=vec),first: int,size: int,initial: int):
        root=initial
        while root<size//2:
            child=2*root+1
            if child+1<size and greater(values[first+child+1],shifts[first+child+1],values[first+child],shifts[first+child]):child=child+1
            if not greater(values[first+child],shifts[first+child],values[first+root],shifts[first+root]):break
            value=values[first+root];shift=shifts[first+root]
            values[first+root]=values[first+child];shifts[first+root]=shifts[first+child]
            values[first+child]=value;shifts[first+child]=shift;root=child

    @wp.kernel(module='unique',enable_backward=False)
    def sort_rows(offsets: wp.array(dtype=int),values: wp.array(dtype=int),shifts: wp.array(dtype=vec),status: wp.array(dtype=int)):
        q=wp.tid()
        if status[0]==0:
            first=offsets[q];size=offsets[q+1]-first;parent=size//2
            while parent>0:parent=parent-1;sift(values,shifts,first,size,parent)
            end=size-1
            while end>0:
                value=values[first];shift=shifts[first]
                values[first]=values[first+end];shifts[first]=shifts[first+end]
                values[first+end]=value;shifts[first+end]=shift
                sift(values,shifts,first,end,0);end=end-1

    @wp.kernel(module='unique',enable_backward=False)
    def image_ranges(lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),
                     periodic: wp.array(dtype=bool),bound: wp.array(dtype=real),capacity: wp.int64,
                     starts: wp.array(dtype=wp.vec3i),sizes: wp.array(dtype=wp.vec3i),counts: wp.array(dtype=wp.int64),
                     skip: wp.array(dtype=int),status: wp.array(dtype=int)):
        e=wp.tid();first=wp.vec3i(0);size=wp.vec3i(1);valid=status[0]==0;count=wp.int64(1)
        if skip.shape[0] and skip[e] != 0:
            counts[e]=wp.int64(0);starts[e]=first;sizes[e]=size
            return
        for j in range(dimension):
            if periodic[j] and valid:
                length=qmax[j]-qmin[j]
                lo=(qmin[j]-upper[e][j]-bound[0])/length
                hi=(qmax[j]-lower[e][j]+bound[0])/length
                pad=real(margin)*wp.max(real(1.0),wp.max(wp.abs(lo),wp.abs(hi)))
                a=wp.ceil(lo-pad);b=wp.floor(hi+pad)
                valid=wp.isfinite(a) and wp.isfinite(b) and wp.abs(a)<=real(max_cells) and wp.abs(b)<=real(max_cells)
                if valid:
                    extent=wp.max(wp.int64(0),wp.int64(int(b))-wp.int64(int(a))+wp.int64(1))
                    if extent>capacity:wp.atomic_max(status,0,8);valid=False
                    else:first[j]=int(a);size[j]=int(extent)
            if valid:
                if wp.int64(size[j])>capacity or (size[j]>0 and count>capacity//wp.int64(size[j])):
                    wp.atomic_max(status,0,8);valid=False
                else:count=count*wp.int64(size[j])
        counts[e]=wp.int64(0);starts[e]=first;sizes[e]=size
        if valid:counts[e]=count
        elif status[0]==0:wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def image_fill(starts: wp.array(dtype=wp.vec3i),sizes: wp.array(dtype=wp.vec3i),offsets: wp.array(dtype=wp.int64),
                   live: wp.array(dtype=wp.int64),qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),
                   owners: wp.array(dtype=int),shifts: wp.array(dtype=vec),status: wp.array(dtype=int)):
        row=wp.tid();owners[row]=0;shifts[row]=vec(real(0.0))
        if status[0]==0 and wp.int64(row)<live[0]:
            lo=int(0);hi=starts.shape[0]
            while lo<hi:
                mid=lo+(hi-lo)//2
                if offsets[mid+1]<=wp.int64(row):lo=mid+1
                else:hi=mid
            local=int(wp.int64(row)-offsets[lo]);size=sizes[lo]
            index=starts[lo]+wp.vec3i(local%size[0],(local//size[0])%size[1],local//(size[0]*size[1]))
            shift=vec(real(0.0))
            for j in range(dimension):shift[j]=real(index[j])*(qmax[j]-qmin[j])
            owners[row]=lo;shifts[row]=shift

    @wp.kernel(module='unique',enable_backward=False)
    def compact_disc_guard(centers:wp.array(dtype=vec),radii:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                           low:wp.array(dtype=real),high:wp.array(dtype=real),periodic:wp.array(dtype=bool),
                           status:wp.array(dtype=int)):
        e=wp.tid()
        for axis in range(dimension):
            if periodic[axis]:
                center=real(0.)
                for j in range(dimension):
                    center+=rotation[axis,j]*centers[e][j]
                if wp.abs(center)+radii[e]>=(high[axis]-low[axis])*real(.5):
                    wp.atomic_max(status,0,9)

    @wp.kernel(module='unique',enable_backward=False)
    def domain_guard(qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),periodic: wp.array(dtype=bool),bound: wp.array(dtype=real),
                     disc_exterior:bool,status: wp.array(dtype=int)):
        for j in range(dimension):
            if periodic[j] and not wp.static(images):wp.atomic_max(status,0,10 if disc_exterior else 4)
            if wp.static(images):
                length=qmax[j]-qmin[j]
                if not wp.isfinite(qmin[j]) or not wp.isfinite(qmax[j]) or not wp.isfinite(length) or length<=real(0.0):wp.atomic_max(status,0,4)
                # Preserve Scene.Periodic.checkSupport's domain. Oversized
                # supports are not a different periodic integration model.
                if periodic[j] and bound[0]>=length/real(2.0):wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def parameters(qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),
                   bound: wp.array(dtype=real),status: wp.array(dtype=int)):
        valid=wp.isfinite(width[0]) and width[0]>real(0.0) and wp.isfinite(bound[0]) and bound[0]>real(0.0)
        total=wp.int64(1)
        for j in range(dimension):
            valid=valid and wp.isfinite(qmin[j]) and cells[j]>0 and cells[j]<=max_cells
            if valid:
                valid=total<=wp.int64(9223372036854775807)//wp.int64(cells[j])
                if valid:total=total*wp.int64(cells[j])
        if not valid:wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def ranges(lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),qmin: wp.array(dtype=real),
               cells: wp.array(dtype=int),width: wp.array(dtype=real),bound: wp.array(dtype=real),
               capacity: wp.int64,image_elements: wp.array(dtype=int),image_shifts: wp.array(dtype=vec),image_live: wp.array(dtype=wp.int64),starts: wp.array(dtype=wp.vec3i),sizes: wp.array(dtype=wp.vec3i),
               counts: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
        row=wp.tid();e=row;shift=vec(real(0.0))
        active=bool(True)
        if wp.static(images):
            active=wp.int64(row)<image_live[0] and status[0]==0
            if active:e=image_elements[row];shift=image_shifts[row]
        valid=wp.isfinite(width[0]) and width[0]>real(0.0) and wp.isfinite(bound[0]) and bound[0]>real(0.0)
        first=wp.vec3i(0);size=wp.vec3i(1)
        for j in range(dimension):
            valid=valid and cells[j]>0 and wp.isfinite(qmin[j])
            lo=real(0.0);hi=real(0.0)
            if active:
                if wp.static(discs):
                    # Subtract the grid origin before expanding the support
                    # so small supports survive a large common translation.
                    low=lower[e][j]-qmin[j]
                    high=upper[e][j]-qmin[j]
                    if wp.static(images):
                        low+=shift[j]
                        high+=shift[j]
                    lo=(low-bound[0])/width[0]
                    hi=(high+bound[0])/width[0]
                    if not wp.isfinite(lo) or not wp.isfinite(hi):
                        # A finite world bound may overflow in grid units.
                        # Conservatively visit this axis and filter per query.
                        lo=real(0.0);hi=real(cells[j]-1)
                else:
                    lo=(lower[e][j]+shift[j]-bound[0]-qmin[j])/width[0]
                    hi=(upper[e][j]+shift[j]+bound[0]-qmin[j])/width[0]
            valid=valid and wp.isfinite(lo) and wp.isfinite(hi)
            if valid:
                padding=real(margin)*wp.max(real(1.0),wp.max(wp.abs(lo),wp.abs(hi)))
                first[j]=int(wp.clamp(wp.floor(lo-padding),real(0.0),real(cells[j]-1)))
                last=int(wp.clamp(wp.floor(hi+padding),real(0.0),real(cells[j]-1)))
                size[j]=last-first[j]+1
        count=wp.int64(1);counts[row]=wp.int64(0)
        for j in range(dimension):
            if size[j]>0 and count<=capacity//wp.int64(size[j]):count=count*wp.int64(size[j])
            else:count=capacity+wp.int64(1)
        starts[row]=first;sizes[row]=size
        if not active:count=wp.int64(0)
        if not valid:wp.atomic_max(status,0,4)
        elif count>capacity:wp.atomic_max(status,0,3)
        else:counts[row]=count

    @wp.kernel(module='unique',enable_backward=False)
    def tasks(starts: wp.array(dtype=wp.vec3i),sizes: wp.array(dtype=wp.vec3i),offsets: wp.array(dtype=wp.int64),
              live: wp.array(dtype=wp.int64),status: wp.array(dtype=int),owners: wp.array(dtype=int),cells: wp.array(dtype=wp.vec3i)):
        i=wp.tid();owners[i]=-1;cells[i]=wp.vec3i(0)
        if status[0]==0 and wp.int64(i)<live[0]:
            lo=int(0);hi=starts.shape[0]
            while lo<hi:
                mid=lo+(hi-lo)//2
                if offsets[mid+1]<=wp.int64(i):lo=mid+1
                else:hi=mid
            local=int(wp.int64(i)-offsets[lo]);size=sizes[lo]
            owners[i]=lo;cells[i]=starts[lo]+wp.vec3i(local%size[0],(local//size[0])%size[1],local//(size[0]*size[1]))

    @wp.kernel(module='unique',enable_backward=False)
    def snapshot(source: wp.array(dtype=vec),radius: wp.array(dtype=real),scales: wp.array(dtype=int),
                 q: wp.array(dtype=vec),h: wp.array(dtype=real),qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),periodic: wp.array(dtype=bool),status: wp.array(dtype=int)):
        i=wp.tid();x=source[i];r=radius[i]
        valid=wp.isfinite(r) and r>real(0.0)
        for j in range(3):valid=valid and wp.isfinite(x[j])
        if wp.static(dimension==2):valid=valid and x[2]==real(0.0)
        if valid:
            for k in range(scales.shape[0]):
                f=power(r,scales[k]);g=power(r,wp.abs(scales[k]))
                valid=valid and wp.isfinite(f) and f>real(0.0) and wp.isfinite(g) and g>real(0.0)
        if wp.static(images and not framed):
            for j in range(dimension):
                if periodic[j]:
                    length=qmax[j]-qmin[j];ratio=(x[j]-qmin[j])/length
                    valid=valid and wp.isfinite(ratio) and wp.abs(ratio)<=real(max_cells)
                    if wp.isfinite(ratio):x[j]=project_mod(x[j],qmin[j],qmax[j])
        q[i]=x;h[i]=r
        if not valid:h[i]=real(-1.0);wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def verify(sorted_q: wp.array2d(dtype=real),sorted_h: wp.array(dtype=real),order: wp.array(dtype=index_type),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),bound: wp.array(dtype=real),seen: wp.array(dtype=int),status: wp.array(dtype=int),
               qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),
               hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64),
               center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),qmax:wp.array(dtype=real),periodic:wp.array(dtype=bool),query_first:int):
        if status[0]!=0:return
        slot=wp.tid();global_i=wp.int64(order[slot])
        if global_i<wp.int64(0) or global_i>=wp.int64(order.shape[0]):
            wp.atomic_max(status,0,5);return
        i=global_i-wp.int64(query_first)
        if i<wp.int64(0) or i>=wp.int64(q.shape[0]):return
        valid=True
        if valid:
            wp.atomic_add(seen,int(i),1)
            position=vec(real(0.0))
            for j in range(dimension):position[j]=sorted_q[slot,j]
            if wp.static(framed):position=frame.local(position,center,rotation,qmin,qmax,periodic)
            for j in range(dimension):valid=valid and position[j]==q[int(i)][j]
            valid=valid and sorted_h[slot]==h[int(i)] and h[int(i)]<=bound[0]
            # Validate cell membership too: copying sorted positions without
            # rebuilding the caller's index must not silently drop pairs.
            cell=wp.vec3i(0)
            for j in range(dimension):
                t=(sorted_q[slot,j]-qmin[j])/width[0]
                valid=valid and wp.isfinite(t)
                if wp.isfinite(t):cell[j]=int(wp.clamp(wp.floor(t),real(0.0),real(cells[j]-1)))
            found=int(0)
            if valid:
                linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
                if wp.static(dimension==3):linear=linear+wp.int64(cells[0])*wp.int64(cells[1])*wp.int64(cell[2])
                bucket=_hash(cell[0],cell[1],cell[2],hash_table.shape[0]);begin=hash_table[bucket,0];length=hash_table[bucket,1]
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
        if status[0]==0 and seen[wp.tid()]!=1:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def verify_parameters(source_min: wp.array(dtype=real),source_cells: wp.array(dtype=int),source_width: wp.array(dtype=real),source_bound: wp.array(dtype=real),
                          source_max: wp.array(dtype=real),source_periodic: wp.array(dtype=bool),grid_periodic:wp.array(dtype=bool),
                          qmin: wp.array(dtype=real),cells: wp.array(dtype=int),width: wp.array(dtype=real),bound: wp.array(dtype=real),
                          qmax: wp.array(dtype=real),periodic: wp.array(dtype=bool),disc_exterior:bool,status: wp.array(dtype=int)):
        valid=source_width[0]==width[0] and source_bound[0]==bound[0]
        for j in range(dimension):
            valid=valid and source_min[j]==qmin[j] and source_cells[j]==cells[j] and source_periodic[j]==periodic[j]
            if wp.static(images):valid=valid and source_max[j]==qmax[j]
            if disc_exterior and (source_periodic[j] or grid_periodic[j]):wp.atomic_max(status,0,10)
        if not valid:wp.atomic_max(status,0,5)

    @wp.func
    def candidate(qi: int,e: int,lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),
                  spans: wp.array(dtype=real),q: wp.array(dtype=vec),h: wp.array(dtype=real),shift: vec,status: wp.array(dtype=int)):
        if wp.static(discs):
            # Disc stages bind these two arguments to centers and radii.
            center=lower[e]
            if wp.static(images):
                center+=shift
            return disc_overlap(q[qi],center,h[qi],spans[e])
        distance=real(0.0)
        for j in range(dimension):
            relative=q[qi][j]-shift[j]
            delta=wp.max(real(0.0),wp.max(lower[e][j]-relative,relative-upper[e][j]))/h[qi]
            distance=distance+delta*delta
        inside=distance<=real(1.0)+real(margin)
        if inside and spans[e]/h[qi]<real(tiny):wp.atomic_max(status,0,4)
        return inside

    @wp.kernel(module='unique',enable_backward=False)
    def count_cells(work_elements: wp.array(dtype=int),work_cells: wp.array(dtype=wp.vec3i),live: wp.array(dtype=wp.int64),
               sorted_positions: wp.array2d(dtype=real),order: wp.array(dtype=index_type),hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64),
               cells: wp.array(dtype=int),lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),spans: wp.array(dtype=real),image_elements: wp.array(dtype=int),image_shifts: wp.array(dtype=vec),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),center: wp.array(dtype=real),rotation: wp.array2d(dtype=real),qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),periodic: wp.array(dtype=bool),lanes: int,query_first:int,counts: wp.array(dtype=wp.int64),status: wp.array(dtype=int)):
        task,lane=wp.tid()
        if status[0]==0 and wp.int64(task)<live[0]:
            e=work_elements[task];cell=work_cells[task];shift=vec(real(0.0))
            if wp.static(images):shift=image_shifts[e];e=image_elements[e]
            linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
            if wp.static(dimension==3):linear=linear+wp.int64(cells[0])*wp.int64(cells[1])*wp.int64(cell[2])
            bucket=_hash(cell[0],cell[1],cell[2],hash_table.shape[0])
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
                                qi=int(order[int(slot)])-query_first
                                if qi<0 or qi>=q.shape[0]:
                                    slot=slot+wp.int64(lanes);continue
                                local_shift=shift
                                if wp.static(framed and (not discs or images)):
                                    world=vec(real(0.0))
                                    for j in range(dimension):world[j]=sorted_positions[int(slot),j]
                                    local_shift=frame.image_shift(world,shift,center,rotation,qmin,qmax,periodic)
                                if candidate(qi,e,lower,upper,spans,q,h,local_shift,status):wp.atomic_add(counts,qi,wp.int64(1))
                                slot=slot+wp.int64(lanes)

    @wp.kernel(module='unique',enable_backward=False)
    def fill_cells(work_elements: wp.array(dtype=int),work_cells: wp.array(dtype=wp.vec3i),live: wp.array(dtype=wp.int64),
               sorted_positions: wp.array2d(dtype=real),order: wp.array(dtype=index_type),hash_table: wp.array2d(dtype=int),cell_table: wp.array2d(dtype=wp.int64),
               cells: wp.array(dtype=int),lower: wp.array(dtype=vec),upper: wp.array(dtype=vec),spans: wp.array(dtype=real),image_elements: wp.array(dtype=int),image_shifts: wp.array(dtype=vec),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),center: wp.array(dtype=real),rotation: wp.array2d(dtype=real),qmin: wp.array(dtype=real),qmax: wp.array(dtype=real),periodic: wp.array(dtype=bool),lanes: int,query_first:int,offsets: wp.array(dtype=int),cursors: wp.array(dtype=int),pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),status: wp.array(dtype=int)):
        task,lane=wp.tid()
        if status[0]==0 and wp.int64(task)<live[0]:
            e=work_elements[task];cell=work_cells[task];shift=vec(real(0.0))
            if wp.static(images):shift=image_shifts[e];e=image_elements[e]
            linear=wp.int64(cell[0])+wp.int64(cells[0])*wp.int64(cell[1])
            if wp.static(dimension==3):linear=linear+wp.int64(cells[0])*wp.int64(cells[1])*wp.int64(cell[2])
            bucket=_hash(cell[0],cell[1],cell[2],hash_table.shape[0])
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
                                qi=int(order[int(slot)])-query_first
                                if qi<0 or qi>=q.shape[0]:
                                    slot=slot+wp.int64(lanes);continue
                                local_shift=shift
                                if wp.static(framed and (not discs or images)):
                                    world=vec(real(0.0))
                                    for j in range(dimension):world[j]=sorted_positions[int(slot),j]
                                    local_shift=frame.image_shift(world,shift,center,rotation,qmin,qmax,periodic)
                                if candidate(qi,e,lower,upper,spans,q,h,local_shift,status):
                                    row=offsets[qi]+wp.atomic_add(cursors,qi,1);pq[row]=qi;pe[row]=e
                                    shifts[row]=local_shift
                                slot=slot+wp.int64(lanes)

    return SimpleNamespace(**locals())


@wp.kernel(enable_backward=False)
def _capacity(offsets: wp.array(dtype=wp.int64),capacity: wp.int64,status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
    total=offsets[offsets.shape[0]-1]
    if total>capacity:wp.atomic_max(status,0,3)
    live[0]=total
    if status[0]!=0:live[0]=wp.int64(0)


@wp.kernel(enable_backward=False)
def _image_capacity(offsets: wp.array(dtype=wp.int64),capacity: wp.int64,status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
    total=offsets[offsets.shape[0]-1]
    if total>capacity:wp.atomic_max(status,0,8)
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
    if not isinstance(value,Integral):raise ValueError(f'{name} must be static integer metadata')
    value=operator.index(value)
    if not 0<=value<=2**31-1:raise ValueError(f'{name} must fit nonnegative int32')
    return value


def _view(value):
    if isinstance(value,wp.array):return value
    if type(value).__module__.startswith('torch'):
        return wp.from_torch(value,requires_grad=False)  # Borrow exact dtype/device; no tensor .to(), .cpu() or copies.
    raise ValueError('compact-hash arrays must be Warp arrays or zero-copy Torch tensors')


def _layout(array):
    return (array.ptr,array.shape,array.strides,array.dtype,array.device)


class PreparedSearch:
    def __init__(self,geometry,*,particle_grid,cell_width,support_bound,cell_capacity,device='cpu',precision=None,periodic=None,domain_max=None,image_capacity=None,frame=None,_shared_tasks=None):
        self.discs = getattr(geometry,'is_discs',False)
        self.disc_exterior = self.discs and geometry.solid == 'outside'
        if self.discs and not self.disc_exterior and periodic is not None and frame is None:
            raise NotImplementedError('periodic disc search requires a framed search')
        polygon = getattr(geometry,'boundary_edges',False)
        spanning = polygon and geometry.periodic_seams is not None
        if polygon and periodic is not None and frame is None:
            raise NotImplementedError('periodic polygon images require a framed search')
        if spanning and periodic is None:
            raise NotImplementedError('polygon cut sides require a periodic search')
        self.spanning_polygon = spanning
        self.periodic_polygon = polygon and periodic is not None
        self.geometry=geometry;self.revision=geometry.revision;self.device=wp.get_device(device);self.precision=geometry.precision
        if self.device!=geometry.device or precision not in (None,self.precision):raise ValueError('search dtype/device must match geometry')
        if particle_grid.D!=geometry.dimension:raise ValueError('particle-grid dimension must match geometry')
        self.resident=True;self.dimension=geometry.dimension;self.count=geometry.element_count;self.api=functions(self.precision)
        self.framed=frame is not None
        if self.framed:center,rotation=self._frame_inputs(frame)
        self.lanes=32 if self.device.is_cuda else 1
        self.particle_grid=particle_grid
        self.producer_status=getattr(particle_grid,'status',None)
        if self.producer_status is not None:
            require_array(self.producer_status,(1,),wp.int32,self.device,'particle-grid status')
        self.sorted_positions=_view(particle_grid.sortedPositions);self.sorted_supports=_view(particle_grid.sortedSupports)
        self.sort_index=_view(particle_grid.sortIndex);self.hash_table=_view(particle_grid.hashTable);self.cell_table=_view(particle_grid.sortedCellTable)
        self.source_min=_view(particle_grid.qMin);self.source_cells=_view(particle_grid.numCells)
        self.source_width=_view(cell_width);self.source_bound=_view(support_bound)
        # Hold the original objects alive, and enforce their borrowed address/
        # layout contract before preparing work or recording a graph. Equal
        # values in newly allocated storage do not update existing graph bindings.
        self._bindings={name:_layout(_view(getattr(particle_grid,name))) for name in (
            'sortedPositions','sortedSupports','sortIndex','hashTable','sortedCellTable','qMin','numCells')}
        self._producer_binding=None if self.producer_status is None else _layout(self.producer_status)
        self.particle_count=self.sorted_positions.shape[0]
        n=self.particle_count
        for name,array,shape,dtype in (
            ('sortedPositions',self.sorted_positions,(n,self.dimension),self.api.real),('sortedSupports',self.sorted_supports,(n,),self.api.real),
            ('qMin',self.source_min,(self.dimension,),self.api.real),('numCells',self.source_cells,(self.dimension,),wp.int32),
            ('cell_width',self.source_width,(1,),self.api.real),('support_bound',self.source_bound,(1,),self.api.real)):
            require_array(array,shape,dtype,self.device,name)
        if self.sort_index.dtype not in (wp.int32,wp.int64):raise ValueError('sortIndex must be int32/int64')
        require_array(self.sort_index,(n,),self.sort_index.dtype,self.device,'sortIndex')
        for name,array,dtype,columns in (('hashTable',self.hash_table,wp.int32,2),('sortedCellTable',self.cell_table,wp.int64,3)):
            if array.ndim!=2 or array.shape[1]!=columns:raise ValueError(name+' has an incompatible compact-hash layout')
            require_array(array,array.shape,dtype,self.device,name)
        if not self.hash_table.shape[0]:raise ValueError('compact hash needs at least one bucket')
        self.periodic_images=periodic is not None and not self.disc_exterior
        producer_periodic=getattr(particle_grid,'periodicT',None)
        self.source_periodic=_view(periodic) if periodic is not None else producer_periodic
        self._exterior_grid_periodic=(_view(producer_periodic) if self.disc_exterior and producer_periodic is not None
                                     and periodic is not None else None)
        if self._exterior_grid_periodic is not None:
            require_array(self._exterior_grid_periodic,(self.dimension,),wp.bool,self.device,'particle-grid periodic flags')
        if self.source_periodic is not None:require_array(self.source_periodic,(self.dimension,),wp.bool,self.device,'periodic flags')
        self.source_max=_view(domain_max) if domain_max is not None else getattr(particle_grid,'qMax',None)
        if self.periodic_images and self.source_max is None:raise ValueError('periodic search requires typed domain_max')
        if self.source_max is not None:require_array(self.source_max,(self.dimension,),self.api.real,self.device,'domain_max')
        self.image_capacity=_size(self.count if image_capacity is None else image_capacity,'image_capacity') if self.periodic_images else 0
        self.cell_capacity=_size(cell_capacity,'cell_capacity')
        if self.cell_capacity*16+(self.count+1)*64+self.image_capacity*128>2**30:raise ValueError('cell/image task storage exceeds 1 GiB budget')
        self.kernels=kernels(self.precision,self.sort_index.dtype,self.dimension,self.periodic_images,self.framed,self.discs);kw=dict(device=self.device)
        self.frame_api=frame_kernels(self.precision,self.dimension,self.periodic_images) if self.framed else None
        self.frame_center=wp.clone(center,requires_grad=False) if self.framed else wp.empty(0,dtype=self.api.real,**kw)
        self.frame_rotation=wp.clone(rotation,requires_grad=False) if self.framed else wp.empty((0,0),dtype=self.api.real,**kw)
        self.world_lower=wp.empty_like(geometry.lower) if self.framed else geometry.lower
        self.world_upper=wp.empty_like(geometry.upper) if self.framed else geometry.upper
        self.qmin=wp.clone(self.source_min,requires_grad=False);self.cells=wp.clone(self.source_cells,requires_grad=False)
        self.width=wp.clone(self.source_width,requires_grad=False);self.support_bound=wp.clone(self.source_bound,requires_grad=False)
        self.periodic=wp.zeros(self.dimension,dtype=bool,**kw) if self.source_periodic is None else wp.clone(self.source_periodic,requires_grad=False)
        self.qmax=wp.empty(self.dimension,dtype=self.api.real,**kw) if self.source_max is None else wp.clone(self.source_max,requires_grad=False)
        for name in ('qMax','periodicT'):
            if getattr(particle_grid,name,None) is not None:self._bindings[name]=_layout(_view(getattr(particle_grid,name)))
        self.status=wp.clone(geometry.status,requires_grad=False)
        self.range_count=self.image_capacity if self.periodic_images else self.count
        wp.launch(self.kernels.parameters,1,inputs=[self.qmin,self.cells,self.width,self.support_bound,self.status],**kw)
        self.range_starts=wp.empty(self.range_count,dtype=wp.vec3i,**kw);self.range_sizes=wp.empty_like(self.range_starts)
        starts=self.range_starts;sizes=self.range_sizes
        self.range_counts=wp.zeros(self.range_count+1,dtype=wp.int64,**kw);self.range_scan=Scan64(self.range_count+1,self.device)
        counts=self.range_counts;scan=self.range_scan
        self.image_elements=wp.empty(self.image_capacity,dtype=int,**kw);self.image_shifts=wp.empty(self.image_capacity,dtype=self.api.vec,**kw)
        self.image_live=wp.zeros(1,dtype=wp.int64,**kw)
        self.geometry_generation=wp.clone(geometry.generation,requires_grad=False)
        self.generation=wp.zeros(1,dtype=wp.int64,**kw)
        self.cell_live=wp.zeros(1,dtype=wp.int64,**kw)
        if _shared_tasks is None:
            self.work_elements=wp.empty(self.cell_capacity,dtype=int,**kw)
            self.work_cells=wp.empty(self.cell_capacity,dtype=wp.vec3i,**kw)
        else:
            self.work_elements, self.work_cells = _shared_tasks
            require_array(self.work_elements,(self.cell_capacity,),wp.int32,self.device,'shared task elements')
            require_array(self.work_cells,(self.cell_capacity,),wp.vec3i,self.device,'shared task cells')
        if self.periodic_images:
            self.image_starts=wp.empty(self.count,dtype=wp.vec3i,**kw);self.image_sizes=wp.empty_like(self.image_starts)
            self.image_counts=wp.zeros(self.count+1,dtype=wp.int64,**kw);self.image_scan=Scan64(self.count+1,self.device)
        self.rebuild_device()
        self.cell_offsets=scan.output
        self.array_bytes=sum(a.capacity for a in (self.qmin,self.cells,self.width,self.support_bound,self.status,self.cell_live,self.work_elements,self.work_cells,self.cell_offsets))
        self.build_scratch_bytes=starts.capacity+sizes.capacity+counts.capacity+scan.array_bytes-scan.output.capacity
        self.array_bytes+=self.build_scratch_bytes+self.geometry_generation.capacity+self.generation.capacity+self.image_live.capacity+self.periodic.capacity+self.qmax.capacity+self.image_elements.capacity+self.image_shifts.capacity
        if self.periodic_images:self.array_bytes+=self.image_starts.capacity+self.image_sizes.capacity+self.image_counts.capacity+self.image_scan.array_bytes
        if self.framed:
            self.array_bytes+=self.frame_center.capacity+self.frame_rotation.capacity+self.world_lower.capacity+self.world_upper.capacity
            retained=[a for owner in (self,geometry) for a in vars(owner).values() if isinstance(a,wp.array)]
            for scan in (self.range_scan,self.image_scan) if self.periodic_images else (self.range_scan,):
                retained.extend(a for level in scan.levels for a in level)
            self._frame_retained_spans=tuple(array_span(a) for a in retained)

    def _frame_inputs(self,frame):
        if not isinstance(frame,(tuple,list)) or len(frame)!=2:raise ValueError('frame requires (centre,rotation) device arrays')
        center,rotation=frame;d=self.dimension
        require_array(center,(d,),self.api.real,self.device,'frame centre')
        require_array(rotation,(d,d),self.api.real,self.device,'frame rotation')
        return center,rotation

    def update_frame_device(self,center,rotation):
        """Snapshot one body's frame and rebuild its world search bounds/tasks.

        Local facets, conditioning data, origins and field bases are unchanged.
        The caller supplies body-local queries, using local_queries_device.
        """
        if not self.framed:raise ValueError('construct search with frame=(centre,rotation) before frame updates')
        center,rotation=self._frame_inputs((center,rotation))
        wp.copy(self.frame_center,center);wp.copy(self.frame_rotation,rotation)
        return self.rebuild_device()

    def _frame_output(self,source,out,status,queries,tensors=False):
        if not self.framed:raise ValueError('frame transforms require a framed search')
        rank=3 if tensors else 2
        if not isinstance(source,wp.array) or source.ndim!=rank:raise ValueError('frame source requires an (N,D) vector or (N,D,D) tensor Warp array')
        n=source.shape[0];shape=(n,self.dimension,self.dimension) if tensors else (n,self.dimension)
        require_array(source,shape,self.api.real,self.device,'frame source',contiguous=False)
        if queries and n!=self.particle_count:raise ValueError('query count must match the particle producer')
        require_array(out,(n,) if queries else shape,self.api.vec if queries else self.api.real,self.device,'frame output')
        require_array(status,(1,),wp.int32,self.device,'frame action status')
        spans=[array_span(a) for a in (source,out,status)]+list(self._frame_retained_spans)
        def overlap(a,b):return a[0]<b[1] and b[0]<a[1]
        if any(overlap(spans[i],spans[j]) for i in (1,2) for j in range(len(spans)) if j!=i):
            raise ValueError('frame outputs/status must not overlap inputs or retained state')
        return n

    def local_queries_device(self,world_positions,*,out,status):
        """Transform world producer positions into caller-owned geometry-frame queries."""
        n=self._frame_output(world_positions,out,status,True);kw=dict(device=self.device)
        wp.copy(status,self.status)
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[self.geometry.generation,self.geometry_generation,self.geometry.status,status],**kw)
        if self.producer_status is not None:wp.launch(_join_status,1,inputs=[self.producer_status,status],**kw)
        if n:
            wp.launch(self.frame_api.queries,n,inputs=[world_positions,self.frame_center,self.frame_rotation,self.qmin,self.qmax,self.periodic,out,status],**kw)
            wp.launch(self.frame_api.gate_queries,n,inputs=[out,status],**kw)
        return out

    def vectors_to_world_device(self,values,*,out,status):
        return self._vectors_device(values,out,status,False)

    def vectors_to_local_device(self,values,*,out,status):
        return self._vectors_device(values,out,status,True)

    def _vectors_device(self,values,out,status,inverse):
        n=self._frame_output(values,out,status,False);kw=dict(device=self.device)
        wp.copy(status,self.status)
        if n:
            wp.launch(self.frame_api.vectors,n,inputs=[values,self.frame_rotation,inverse,out,status],**kw)
            wp.launch(self.frame_api.gate_vectors,out.shape,inputs=[out,status],**kw)
        return out

    def tensors_to_world_device(self,values,*,out,status):
        """Rotate Cartesian matrices: out = R values R^T, without allocation."""
        return self._tensors_device(values,out,status,False)

    def tensors_to_local_device(self,values,*,out,status):
        """Rotate Cartesian matrices: out = R^T values R, without allocation."""
        return self._tensors_device(values,out,status,True)

    def _tensors_device(self,values,out,status,inverse):
        n=self._frame_output(values,out,status,False,tensors=True);kw=dict(device=self.device)
        wp.copy(status,self.status)
        if n:
            wp.launch(self.frame_api.tensors,n,inputs=[values,self.frame_rotation,inverse,out,status],**kw)
            wp.launch(self.frame_api.gate_tensors,out.shape,inputs=[out,status],**kw)
        return out

    def rebuild_device(self):
        """Rebuild tasks after geometry/domain changes, retaining every buffer."""
        self.validate_bindings();kw=dict(device=self.device);g=self.geometry
        wp.launch(advance,1,inputs=[self.generation],**kw)
        wp.copy(self.geometry_generation,g.generation)
        wp.copy(self.qmin,self.source_min);wp.copy(self.cells,self.source_cells)
        wp.copy(self.width,self.source_width);wp.copy(self.support_bound,self.source_bound)
        wp.copy(self.status,g.status)
        if self.source_periodic is not None:wp.copy(self.periodic,self.source_periodic)
        if self.source_max is not None:wp.copy(self.qmax,self.source_max)
        wp.launch(self.kernels.domain_guard,1,inputs=[self.qmin,self.qmax,self.periodic,self.support_bound,self.disc_exterior,self.status],**kw)
        if self._exterior_grid_periodic is not None:
            wp.launch(self.kernels.domain_guard,1,inputs=[self.qmin,self.qmax,self._exterior_grid_periodic,
                      self.support_bound,True,self.status],**kw)
        wp.launch(self.kernels.parameters,1,inputs=[self.qmin,self.cells,self.width,self.support_bound,self.status],**kw)
        if self.framed:
            wp.launch(self.frame_api.guard,1,inputs=[self.frame_center,self.frame_rotation,self.status],**kw)
            if self.count:wp.launch(self.frame_api.bounds,self.count,inputs=[g.lower,g.upper,self.frame_center,self.frame_rotation,self.world_lower,self.world_upper,self.status],**kw)
        if self.periodic_images:
            self.image_counts.zero_()
            skip = None
            if self.discs and self.count:
                wp.launch(self.kernels.compact_disc_guard,self.count,inputs=[
                    g.centers,g.radii,self.frame_rotation,self.qmin,self.qmax,self.periodic,self.status],**kw)
            if self.periodic_polygon:
                from ._device_periodic_contact import kernels
                chart = kernels(self.precision, False)
                args = [self.frame_rotation,self.periodic,self.qmin,self.qmax,self.status]
                if self.spanning_polygon:
                    wp.launch(chart.guard_chart,1,inputs=[g.cut_chart,*args],**kw)
                    skip = g.seam_marks
                elif self.count:
                    wp.launch(chart.guard_compact,self.count,inputs=[g.elements,*args],**kw)
            if self.count:wp.launch(self.kernels.image_ranges,self.count,inputs=[self.world_lower,self.world_upper,self.qmin,self.qmax,self.periodic,self.support_bound,wp.int64(self.image_capacity),self.image_starts,self.image_sizes,self.image_counts,skip,self.status],**kw)
            self.image_scan.run(self.image_counts)
            wp.launch(_image_capacity,1,inputs=[self.image_scan.output,wp.int64(self.image_capacity),self.status,self.image_live],**kw)
            if self.image_capacity:wp.launch(self.kernels.image_fill,self.image_capacity,inputs=[self.image_starts,self.image_sizes,self.image_scan.output,self.image_live,self.qmin,self.qmax,self.image_elements,self.image_shifts,self.status],**kw)
        self.range_counts.zero_()
        if self.range_count:wp.launch(self.kernels.ranges,self.range_count,inputs=[self.world_lower,self.world_upper,self.qmin,self.cells,self.width,self.support_bound,wp.int64(self.cell_capacity),self.image_elements,self.image_shifts,self.image_live,self.range_starts,self.range_sizes,self.range_counts,self.status],**kw)
        self.range_scan.run(self.range_counts)
        wp.launch(_capacity,1,inputs=[self.range_scan.output,wp.int64(self.cell_capacity),self.status,self.cell_live],**kw)
        if self.cell_capacity:wp.launch(self.kernels.tasks,self.cell_capacity,inputs=[self.range_starts,self.range_sizes,self.range_scan.output,self.cell_live,self.status,self.work_elements,self.work_cells],**kw)
        return self

    def validate_bindings(self):
        if self.particle_grid.D!=self.dimension:raise ValueError('particle-grid dimension binding changed; recreate search and its batches/graphs')
        for name,saved in self._bindings.items():
            current=_view(getattr(self.particle_grid,name,None))
            if _layout(current)!=saved:
                raise ValueError(f'particle-grid {name} binding changed; recreate search and its batches/graphs')
        current=getattr(self.particle_grid,'status',None)
        if (current is None)!=(self.producer_status is None):
            raise ValueError('particle-grid status binding changed; recreate search and its batches/graphs')
        if current is not None and (not isinstance(current,wp.array) or _layout(current)!=self._producer_binding):
            raise ValueError('particle-grid status binding changed; recreate search and its batches/graphs')

    def check(self):
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[self.geometry.generation,self.geometry_generation,self.geometry.status,self.status],device=self.device)
        code=int(self.status.numpy()[0])
        if code==3:raise OverflowError('element-cell task capacity exceeded; recreate search with a larger cell_capacity')
        if code==8:raise OverflowError('periodic image capacity exceeded; recreate search with a larger image_capacity')
        if code==9:raise ValueError('periodic discs must lie strictly within a half-period of the frame origin')
        if code==10:raise NotImplementedError('circular exterior geometry requires a nonperiodic domain')
        if code==7:raise ValueError('geometry changed: call search.rebuild_device before updating adjacency')
        if code:raise ValueError('invalid device geometry or particle-grid parameters')
        return int(self.cell_live.numpy()[0])

    def workspace(self,query_count,pair_capacity,*,periods=None,precision=None,scales=None,status_source=None,build_reverse=True,query_window=False):
        self.validate_bindings()
        query_count=_size(query_count,'query_count')
        if not query_window and query_count!=self.particle_count:raise ValueError('query count must match the borrowed particle grid')
        return ResidentAdjacency(self,query_count,pair_capacity,periods=periods,precision=precision,scales=scales,status_source=status_source,build_reverse=build_reverse,query_window=query_window)

    def prepare(self,*args,**kwargs):
        raise ValueError('use workspace(...).update(typed_queries,supports) with an up-to-date particle grid')


class ResidentAdjacency:
    def __init__(self,search,query_count,pair_capacity,*,periods=None,precision=None,scales=None,status_source=None,build_reverse=True,query_window=False):
        if periods is not None:raise NotImplementedError('periodic arguments are unsupported; omit periods for fixed nonperiodic device search')
        if precision not in (None,search.precision):raise ValueError('adjacency precision must match device geometry')
        self.search=search;self.device=search.device;self.precision=search.precision;self.resident=True
        self.query_count=_size(query_count,'query_count');self.pair_capacity=_size(pair_capacity,'pair_capacity')
        if type(query_window) is not bool:raise ValueError('query_window must be boolean metadata')
        if self.query_count>search.particle_count or (not query_window and self.query_count!=search.particle_count):raise ValueError('query count must match the borrowed particle grid or a bounded explicit query window')
        self.query_window=query_window;self.query_first=0
        self.api=search.api;n=self.query_count;k=self.pair_capacity;kw=dict(device=self.device)
        if scales is not None:
            if not isinstance(scales,wp.array) or scales.ndim!=1:raise ValueError('scales must be a one-dimensional Warp int32 array')
            require_array(scales,scales.shape,wp.int32,self.device,'scales')
        if status_source is not None:require_array(status_source,(1,),wp.int32,self.device,'status source')
        if type(build_reverse) is not bool:raise ValueError('build_reverse must be boolean metadata')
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
        self.search_generation=wp.empty(1,dtype=wp.int64,**kw)
        self.geometry_generation=wp.empty(1,dtype=wp.int64,**kw)
        self.cursors=wp.empty(n,dtype=int,**kw);self.seen=wp.empty(n,dtype=int,**kw)
        self._built=False
        self.generation=wp.zeros(1,dtype=wp.int64,**kw)
        self.array_bytes=sum(getattr(self,name).capacity for name in ('positions','supports','query','element','shift','counts','offsets','live_count','status','reverse_offsets','cursors','seen','generation','search_generation','geometry_generation'))+self.scan.array_bytes+(self.sort.array_bytes if self.build_reverse else 0)

    def update(self,positions,supports,*,query_first=0):
        if type(query_first) is not int or query_first<0 or query_first+self.query_count>self.search.particle_count or (query_first and not self.query_window):
            raise ValueError('query_first must select an in-range prepared query window')
        self.query_first=query_first
        s=self.search;n=self.query_count;kw=dict(device=self.device)
        require_array(positions,(n,),self.api.vec,self.device,'positions')
        require_array(supports,(n,),self.api.real,self.device,'supports')
        if s.geometry.revision is not s.revision:raise ValueError('stale geometry snapshot')
        s.validate_bindings()
        wp.launch(advance,1,inputs=[self.generation],**kw)
        wp.copy(self.status,s.status)
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[s.geometry.generation,s.geometry_generation,s.geometry.status,self.status],**kw)
        wp.copy(self.search_generation,s.generation)
        wp.copy(self.geometry_generation,s.geometry_generation)
        if s.producer_status is not None:
            wp.launch(_join_status,1,inputs=[s.producer_status,self.status],**kw)
        wp.launch(_join_status,1,inputs=[self.status_source,self.status],**kw)
        self.seen.zero_()
        self.counts.zero_()
        self.cursors.zero_()
        if n:
            wp.launch(s.kernels.snapshot,n,inputs=[positions,supports,self.scales,self.positions,self.supports,s.qmin,s.qmax,s.periodic,self.status],**kw)
            wp.launch(s.kernels.verify,s.particle_count,inputs=[s.sorted_positions,s.sorted_supports,s.sort_index,self.positions,self.supports,
                      s.support_bound,self.seen,self.status,s.qmin,s.cells,s.width,s.hash_table,s.cell_table,s.frame_center,s.frame_rotation,s.qmax,s.periodic,self.query_first],**kw)
            wp.launch(s.kernels.verify_seen,n,inputs=[self.seen,self.status],**kw)
        wp.launch(s.kernels.verify_parameters,1,inputs=[s.source_min,s.source_cells,s.source_width,s.source_bound,
                  s.qmax if s.source_max is None else s.source_max,s.periodic if s.source_periodic is None else s.source_periodic,
                  s.periodic if s._exterior_grid_periodic is None else s._exterior_grid_periodic,
                  s.qmin,s.cells,s.width,s.support_bound,s.qmax,s.periodic,s.disc_exterior,self.status],**kw)
        if s.cell_capacity:
            wp.launch(s.kernels.count_cells,(s.cell_capacity,s.lanes),inputs=self._common()+[self.counts,self.status],**kw)
        self.scan.run(self.counts)
        wp.launch(_capacity,1,inputs=[self.scan.output,wp.int64(self.pair_capacity),self.status,self.live_count],**kw)
        wp.launch(_offsets,n+1,inputs=[self.scan.output,self.status,self.offsets],**kw)
        if s.cell_capacity:
            wp.launch(s.kernels.fill_cells,(s.cell_capacity,s.lanes),inputs=self._common()+[self.offsets,self.cursors,self.query,self.element,self.shift,self.status],**kw)
        if n:wp.launch(s.kernels.sort_rows,n,inputs=[self.offsets,self.element,self.shift,self.status],**kw)
        if self.build_reverse and self.pair_capacity:
            wp.launch(_reverse_keys,self.pair_capacity,inputs=[self.element,self.live_count,self.status,self.sort.keys[0],self.sort.values[0]],**kw)
            self.sort.run()
        if self.build_reverse:wp.launch(_reverse_offsets,s.count+1,inputs=[self.sort.sorted_keys,self.status,self.reverse_offsets],**kw)
        self._built=True
        return self

    def _common(self):
        s=self.search
        g=s.geometry
        first=g.centers if s.discs else g.lower
        extent=g.radii if s.discs else g.spans
        return [s.work_elements,s.work_cells,s.cell_live,s.sorted_positions,s.sort_index,s.hash_table,s.cell_table,
                s.cells,first,g.upper,extent,s.image_elements,s.image_shifts,self.positions,self.supports,s.frame_center,s.frame_rotation,s.qmin,s.qmax,s.periodic,s.lanes,self.query_first]

    def check(self):
        if not self._built:raise RuntimeError('adjacency has not been updated')
        self.search.check()
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[self.search.generation,self.search_generation,self.search.status,self.status],device=self.device)
        code=int(self.status.numpy()[0])
        if code==3:
            required=int(self.scan.output.numpy()[-1])
            raise OverflowError(f'adjacency needs {required} pairs; capacity is {self.pair_capacity}')
        if code==7:raise ValueError('search changed: update adjacency with current geometry-frame queries')
        if code==10:raise NotImplementedError('circular exterior geometry requires a nonperiodic domain')
        if code:raise ValueError('stale/invalid particle grid' if code==5 else 'invalid device geometry/query/support or conditioning/scaling domain')
        return int(self.live_count.numpy()[0])
