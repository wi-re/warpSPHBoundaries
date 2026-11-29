"""Two bounded polynomial channels shared by triangle differential consumers.

One forward jet is translated and contracted at a time. Once all six forward
outputs have consumed the analytic edge sums, the same storage holds two
load-contracted polynomial channels. No full six-jet moment pack or private
polynomial vector is retained. The endpoint integration runs once per pair.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .triangle_func import functions as triangle_functions

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision,degree,block=32):
    from ._device_differential import transpose_kernels,translation_function,kernels as field_kernels,combined_kernels
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    base=transpose_kernels(precision,2,6,True,degree);Loads,load=base.Loads,base.load
    translate=translation_function(precision,degree);power=api.power
    output,prepare=api.output,api.edge_row
    A=(degree+1)*(degree+2)//2
    values_type=wp.types.vector(length=2,dtype=real)

    @wp.func
    def moment(plan:Plan,work:wp.array2d(dtype=real),worker:int,h:real,scales:wp.array(dtype=int),col:int,valid:int):
        value=real(0.0)
        if valid==1:value=output(plan,work,worker,col)*power(h,scales[col])
        elif valid<0:value=real(wp.nan)
        return value

    @wp.func
    def forward_family(plan:Plan,work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),worker:int,h:real,
                       scales:wp.array(dtype=int),delta:vec,coefficients:wp.array3d(dtype=real),e:int,j:int,valid:int):
        for a in range(coefficients.shape[1]):moments[worker,a]=moment(plan,work,worker,h,scales,j*wp.static(A)+a,valid)
        translate(moments,worker,0,wp.static(A),delta)
        values=values_type(real(0.0));errors=values_type(real(0.0))
        for a in range(coefficients.shape[1]):
            weight=moments[worker,a]
            for c in range(2):
                term=coefficients[e,a,c]*weight;new=values[c]+term
                if wp.abs(values[c])>=wp.abs(term):errors[c]=errors[c]+((values[c]-new)+term)
                else:errors[c]=errors[c]+((term-new)+values[c])
                values[c]=new
        return values+errors

    jet_values=wp.types.matrix(shape=(6,2),dtype=real)
    @wp.func
    def physical_pair(plan:Plan,work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),worker:int,h:real,
                      scales:wp.array(dtype=int),delta:vec,loads:Loads,qi:int,valid:int):
        count=moments.shape[1]//2
        ell=jet_values(real(0.0))
        for j in range(6):
            for c in range(2):ell[j,c]=load(loads,qi,c,j)
        for a in range(count):
            total=values_type(real(0.0));error=values_type(real(0.0))
            for j in range(6):
                weight=moment(plan,work,worker,h,scales,j*count+a,valid)
                for c in range(2):
                    term=weight*ell[j,c];new=total[c]+term
                    if wp.abs(total[c])>=wp.abs(term):error[c]=error[c]+((total[c]-new)+term)
                    else:error[c]=error[c]+((term-new)+total[c])
                    total[c]=new
            for c in range(2):moments[worker,c*count+a]=total[c]+error[c]
        for c in range(2):translate(moments,worker,c*count,count,delta)

    @wp.kernel(module='unique',enable_backward=False)
    def combined(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                 pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                 work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),coefficients:wp.array3d(dtype=real),
                 reverse:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),loads:Loads,volumes:wp.array(dtype=real),
                 pairs:wp.array2d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        worker=wp.tid();lane=worker%wp.static(block)
        workers=wp.max(wp.static(block),(work.shape[0]//wp.static(block))*wp.static(block))
        for first in range(0,pairs.shape[0],workers):
            row=first+worker;key=int(2147483647)
            if status[0]==0 and row<pairs.shape[0]:
                if row<reverse_offsets[out.shape[0]]:key=pe[row]
            keys=wp.tile(key);rows=wp.tile(row);wp.tile_sort(keys,rows)
            e=wp.tile_extract(keys,lane);row=wp.tile_extract(rows,lane);active=e!=2147483647
            valid=int(0);delta=vec(real(0.0));qi=int(0)
            if active:
                qi=pq[row];delta=queries[qi]-shifts[row]-origins[e]
                valid=prepare(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,worker)
                for j in range(6):
                    values=forward_family(plan,work,moments,worker,supports[qi],scales,delta,coefficients,e,j,valid)
                    for c in range(2):pairs[row,j*2+c]=values[c]
            left=wp.tile_zeros(shape=wp.static(block),dtype=real,storage='shared')
            right=wp.tile_zeros(shape=wp.static(block),dtype=real,storage='shared')
            if active:physical_pair(plan,work,moments,worker,supports[qi],scales,delta,loads,qi,valid)
            for c in range(2):
                for a in range(out.shape[1]):
                    total=real(0.0)
                    if active:total=volumes[qi]*moments[worker,c*wp.static(A)+a]
                    wp.tile_scatter_masked(left,lane,total,True)
                    for stage in range(wp.static(block.bit_length()-1)):
                        stage=wp.static(stage);offset=int(wp.static(1<<stage));previous=wp.max(0,lane-offset);other=real(0.0)
                        if wp.static(stage%2==0):other=wp.tile_extract(left,previous)
                        else:other=wp.tile_extract(right,previous)
                        previous_key=wp.tile_extract(keys,previous)
                        if lane>=offset and previous_key==e:total=total+other
                        if wp.static(stage%2==0):wp.tile_scatter_masked(right,lane,total,True)
                        else:wp.tile_scatter_masked(left,lane,total,True)
                    next_key=wp.tile_extract(keys,wp.min(wp.static(block)-1,lane+1))
                    if active and (lane==wp.static(block)-1 or next_key!=e):wp.atomic_add(out,e,a,c,total)
            wp.tile_scatter_masked(left,lane,real(0.0),False)

    @wp.kernel(module='unique',enable_backward=False)
    def contract(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                 pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                 work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),
                 terms:wp.array2d(dtype=int),factors:wp.array(dtype=real),offsets:wp.array(dtype=int),coefficients:wp.array3d(dtype=real),
                 pairs:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int)):
        worker=wp.tid()
        for row in range(worker,pairs.shape[0],work.shape[0]):
            if status[0]==0 and wp.int64(row)<live[0]:
                qi=pq[row];e=pe[row];delta=queries[qi]-shifts[row]-origins[e]
                valid=prepare(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,worker)
                for j in range(6):
                    values=forward_family(plan,work,moments,worker,supports[qi],scales,delta,coefficients,e,j,valid)
                    for c in range(2):pairs[row,j*2+c]=values[c]
            else:
                value=real(0.0)
                if status[0]!=0:value=real(wp.nan)
                for j in range(12):pairs[row,j]=value

    @wp.kernel(module='unique',enable_backward=False)
    def transpose(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                  pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                  work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),
                  terms:wp.array2d(dtype=int),factors:wp.array(dtype=real),offsets:wp.array(dtype=int),
                  reverse:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),loads:Loads,volumes:wp.array(dtype=real),
                  out:wp.array3d(dtype=real),residual:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        worker=wp.tid()
        for e in range(worker,out.shape[0],work.shape[0]):
            for a in range(out.shape[1]):
                for c in range(2):out[e,a,c]=real(0.0)
            if status[0]==0:
                for k in range(reverse_offsets[e],reverse_offsets[e+1]):
                    row=reverse[k];qi=pq[row];delta=queries[qi]-shifts[row]-origins[e]
                    valid=prepare(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,worker)
                    physical_pair(plan,work,moments,worker,supports[qi],scales,delta,loads,qi,valid)
                    for c in range(2):
                        for a in range(out.shape[1]):out[e,a,c]=out[e,a,c]+volumes[qi]*moments[worker,c*wp.static(A)+a]
            for a in range(out.shape[1]):
                for c in range(2):
                    if not wp.isfinite(out[e,a,c]):wp.atomic_max(status,0,6)

    finite=combined_kernels(precision,2,6,True,degree,True,atomic=True).finite
    return SimpleNamespace(combined=combined,contract=contract,transpose=transpose,Loads=Loads,load=load,
                           guard=base.guard,gate=base.gate,finite=finite,assemble=field_kernels(precision,2,6,True).assemble,
                           grouped=True,atomic=True,block=block)
