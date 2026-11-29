"""Constant element fields on shared adjacency: forward values and adjoint loads."""
from functools import lru_cache
import warp as wp
from ._triangle_direct import kernels,metadata
from ._reductions import group_sum_function


@lru_cache(None)
def field_kernel(precision,kernel,kind,entries,components,transpose,lanes=1):
    weight=kernels(precision,kernel,kind,entries).weight
    types=metadata(precision);real,vec3=types.real,types.vec
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    count=len(entries);tile=min(4,max(1,16//count),components);sums=wp.types.vector(length=count*tile,dtype=real)
    reduce=group_sum_function(precision,lanes)
    @wp.func
    def pair(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),
             q:wp.array(dtype=vec3),h:wp.array(dtype=real),
             elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),qi:int,p:int,unused_output:wp.array2d(dtype=real)):
        e=elements[p]
        return weight(vec(vertices[e,0,0],vertices[e,0,1]),vec(vertices[e,1,0],vertices[e,1,1]),vec(vertices[e,2,0],vertices[e,2,1]),
                      vec(q[qi][0]-shifts[p][0],q[qi][1]-shifts[p][1]),h[qi])
    @wp.kernel(module='unique',enable_backward=False)
    def forward(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                fields:wp.array2d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();qi=tid//wp.static((components+tile-1)//tile);component_tile=tid%wp.static((components+tile-1)//tile)
        total=sums(real(0.));error=sums(real(0.))
        if status[0]==0:
            for p in range(offsets[qi],offsets[qi+1]):
                value=pair(vertices,facets,starts,q,h,elements,shifts,qi,p,fields);e=elements[p]
                for c in range(wp.static(tile)):
                    component=component_tile*wp.static(tile)+c
                    if component<wp.static(components):
                        for j in range(wp.static(count)):
                            index=wp.static(j*tile)+c;term=value[j]*fields[e,component];updated=total[index]+term
                            if wp.abs(total[index])>=wp.abs(term):error[index]+=(total[index]-updated)+term
                            else:error[index]+=(term-updated)+total[index]
                            total[index]=updated
        for c in range(wp.static(tile)):
            component=component_tile*wp.static(tile)+c
            if component<wp.static(components):
                for j in range(wp.static(count)):
                    result=total[wp.static(j*tile)+c]+error[wp.static(j*tile)+c]
                    out[qi,wp.static(entries[j][0]),component]=result
    @wp.kernel(module='unique',enable_backward=False)
    def adjoint(vertices:wp.array3d(dtype=real),facets:wp.array2d(dtype=vec3),starts:wp.array(dtype=int),q:wp.array(dtype=vec3),h:wp.array(dtype=real),
                queries:wp.array(dtype=int),elements:wp.array(dtype=int),shifts:wp.array(dtype=vec3),
                indices:wp.array(dtype=int),offsets:wp.array(dtype=int),loads:wp.array3d(dtype=real),volumes:wp.array(dtype=real),
                workers:int,out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tid=wp.tid();target=tid//(wp.static(lanes)*workers);lane=tid%wp.static(lanes);worker=(tid//wp.static(lanes))%workers
        e=target//wp.static(components);component=target%wp.static(components);total=real(0.);error=real(0.)
        if status[0]==0:
            for row in range(offsets[e]+worker*wp.static(lanes)+lane,offsets[e+1],workers*wp.static(lanes)):
                p=indices[row];qi=queries[p];values=pair(vertices,facets,starts,q,h,elements,shifts,qi,p,out)
                for j in range(wp.static(count)):
                    value=volumes[qi]*loads[qi,wp.static(entries[j][0]),component]*values[j];updated=total+value
                    if wp.abs(total)>=wp.abs(value):error+=(total-updated)+value
                    else:error+=(value-updated)+total
                    total=updated
        value=reduce(total,error)
        if lane==0:wp.atomic_add(out,e,component,value)
    return forward,adjoint,tile
