"""Device-side tetrahedral angular-panel preparation in explicit fp64 geometry.

Numerical directions, weights and cached radii are rounded to the evaluation
dtype at the output boundary. Integer prefix scans allocate the exact rule;
no quadrature arrays are read back to generate nodes or cache indices.
"""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import warp as wp
from .quadrature_plan import gauss_rule
from .panel_code import TOOLS,DISJOINT,SECTOR

wp.set_module_options({'enable_backward':False,'fuse_fp':False})
MAX_RULE_BYTES=2**30





@lru_cache(None)
def functions(precision):
    real=wp.float64 if precision=='float64' else wp.float32
    vec=wp.types.vector(length=3,dtype=real)
    @wp.func_native(TOOLS+DISJOINT)
    def disjoint(facets:wp.array2d(dtype=wp.vec3d),start:int,query:wp.vec3d,h:wp.float64)->int: ...
    @wp.func_native((TOOLS+SECTOR).replace('FB_REAL','double' if precision=='float64' else 'float'))
    def sector(facets:wp.array2d(dtype=wp.vec3d),start:int,query:wp.vec3d,h:wp.float64,sector:int,
               order:int,cubic:int,points:wp.array(dtype=wp.float64),gauss_weights:wp.array(dtype=wp.float64),
               write:int,node_first:int,cache_first:int,info:wp.array2d(dtype=wp.float64),flags:wp.array2d(dtype=int))->wp.vec2l: ...
    @wp.kernel
    def reject(facets:wp.array2d(dtype=wp.vec3d),starts:wp.array(dtype=int),elements:wp.array(dtype=int),
               queries:wp.array(dtype=wp.vec3d),supports:wp.array(dtype=wp.float64),skip:wp.array(dtype=int)):
        row=wp.tid();skip[row]=disjoint(facets,starts[elements[row]],queries[row],supports[row])
    @wp.kernel
    def count(facets:wp.array2d(dtype=wp.vec3d),starts:wp.array(dtype=int),elements:wp.array(dtype=int),
              queries:wp.array(dtype=wp.vec3d),supports:wp.array(dtype=wp.float64),skip:wp.array(dtype=int),order:int,cubic:int,
              points:wp.array(dtype=wp.float64),gauss_weights:wp.array(dtype=wp.float64),
              info:wp.array2d(dtype=wp.float64),flags:wp.array2d(dtype=int),
              counts:wp.array(dtype=wp.int64),cache_counts:wp.array(dtype=wp.int64),failure:wp.array(dtype=int)):
        branch=wp.tid();row=branch//24
        if skip[row]==0:
            sizes=sector(facets,starts[elements[row]],queries[row],supports[row],branch%24,order,cubic,
                points,gauss_weights,0,0,0,info,flags)
            if sizes[0]<wp.int64(0):wp.atomic_max(failure,0,1)
            counts[branch+1]=wp.max(sizes[0],wp.int64(0));cache_counts[branch+1]=wp.max(sizes[1],wp.int64(0))
    @wp.kernel
    def fill(facets:wp.array2d(dtype=wp.vec3d),starts:wp.array(dtype=int),elements:wp.array(dtype=int),
             queries:wp.array(dtype=wp.vec3d),supports:wp.array(dtype=wp.float64),skip:wp.array(dtype=int),order:int,cubic:int,
             points:wp.array(dtype=wp.float64),gauss_weights:wp.array(dtype=wp.float64),
             info:wp.array2d(dtype=wp.float64),flags:wp.array2d(dtype=int),
             offsets:wp.array(dtype=wp.int64),cache_offsets:wp.array(dtype=wp.int64),failure:wp.array(dtype=int)):
        branch=wp.tid();row=branch//24
        if skip[row]==0:
            sizes=sector(facets,starts[elements[row]],queries[row],supports[row],branch%24,order,cubic,
                points,gauss_weights,1,int(offsets[branch]),int(cache_offsets[branch]),info,flags)
            if sizes[0]!=offsets[branch+1]-offsets[branch] or sizes[1]!=cache_offsets[branch+1]-cache_offsets[branch]:
                wp.atomic_max(failure,0,2)
    @wp.kernel
    def generate(info:wp.array2d(dtype=wp.float64),flags:wp.array2d(dtype=int),order:int,
                 points:wp.array(dtype=wp.float64),gauss_weights:wp.array(dtype=wp.float64),
                 directions:wp.array(dtype=vec),weights:wp.array(dtype=real),radii:wp.array(dtype=real),indices:wp.array(dtype=int),kinds:wp.array(dtype=int)):
        node=wp.tid();interval=node//order;j=node%order
        if flags[interval,1]==2:
            b=(points[j]+wp.float64(1.))/wp.float64(2.)
            y=wp.vec3d(info[interval,0]+b*info[interval,3],info[interval,1]+b*info[interval,4],info[interval,2]+b*info[interval,5])
            radius=wp.length(y);u=y/radius;index=flags[interval,0]+j
            directions[node]=vec(real(u[0]),real(u[1]),real(u[2]))
            weights[node]=real(info[interval,9]*gauss_weights[j]);radii[index]=real(radius)
            indices[node]=index;kinds[index]=1
            return
        theta=info[interval,6]+info[interval,7]*points[j]
        sn=wp.sin(theta);cs=wp.cos(theta)
        directions[node]=vec(real(info[interval,0]*cs+info[interval,3]*sn),
            real(info[interval,1]*cs+info[interval,4]*sn),real(info[interval,2]*cs+info[interval,5]*sn))
        weights[node]=real(info[interval,9]*gauss_weights[j]*sn)
        outer=flags[interval,1]!=0;index=flags[interval,0]
        if not outer:index=index+j
        indices[node]=index
        if flags[interval,2]!=0 and (not outer or j==0):
            radius=wp.float64(1.)
            if not outer:radius=info[interval,8]/cs
            radii[index]=real(radius)
            kinds[index]=0
    @wp.kernel
    def row_counts(offsets:wp.array(dtype=wp.int64),cache_offsets:wp.array(dtype=wp.int64),
                   nodes:wp.array(dtype=int),profiles:wp.array(dtype=int),tiles:wp.array(dtype=int),failure:wp.array(dtype=int)):
        row=wp.tid();nodes[row]=int(offsets[24*row]);profiles[row]=int(cache_offsets[24*row])
        if row+1<nodes.shape[0]:
            size=offsets[24*(row+1)]-offsets[24*row]
            if size>wp.int64(2000000):wp.atomic_max(failure,0,3)
            tiles[row+1]=(int(size)+255)//256
    @wp.kernel
    def tile_rows(tile_offsets:wp.array(dtype=int),rows:wp.array(dtype=int)):
        row=wp.tid()
        for tile in range(tile_offsets[row],tile_offsets[row+1]):rows[tile]=row
    return SimpleNamespace(real=real,vec=vec,reject=reject,count=count,fill=fill,generate=generate,row_counts=row_counts,tile_rows=tile_rows)


def samples(batch,local,queries,supports,order):
    """Count, scan, allocate and fill one rule on the selected Warp device."""
    from warp.utils import array_scan
    ev=batch.evaluator;api=functions(ev.precision);device=ev.device;kw=dict(device=device)
    count=batch.count;branches=24*count
    if not count or not ev.host_plan.requests:
        return dict(directions=wp.empty(0,dtype=api.vec,**kw),weights=wp.empty(0,dtype=api.real,**kw),
            radii=wp.empty(0,dtype=api.real,**kw),profile_index=wp.empty(0,dtype=int,**kw),
            profile_kind=wp.empty(0,dtype=int,**kw),
            node_offsets=wp.zeros(count+1,dtype=int,**kw),profile_offsets=wp.zeros(count+1,dtype=int,**kw),
            tile_offsets=wp.zeros(count+1,dtype=int,**kw),tile_rows=wp.empty(0,dtype=int,**kw),tiles=0)
    faces=wp.array(local,dtype=wp.vec3d,**kw);q=wp.array(queries,dtype=wp.vec3d,**kw);h=wp.array(supports,dtype=wp.float64,**kw)
    starts=wp.array(ev.geometry.starts,dtype=int,**kw);skip=wp.empty(count,dtype=int,**kw)
    points,weights=gauss_rule(order).T
    points=wp.array(np.ascontiguousarray(points),dtype=wp.float64,**kw)
    gauss=wp.array(np.ascontiguousarray(weights),dtype=wp.float64,**kw)
    counts=wp.zeros(branches+1,dtype=wp.int64,**kw);cached=wp.zeros_like(counts)
    offsets=wp.empty_like(counts);cache_offsets=wp.empty_like(counts);failure=wp.zeros(1,dtype=int,**kw)
    empty_info=wp.empty((0,10),dtype=wp.float64,**kw);empty_flags=wp.empty((0,3),dtype=int,**kw)
    wp.launch(api.reject,count,inputs=[faces,starts,batch.pe,q,h,skip],device=device)
    shared=[faces,starts,batch.pe,q,h,skip,order,int(ev.host_plan.kernel=='cubic'),points,gauss]
    wp.launch(api.count,branches,inputs=shared+[empty_info,empty_flags,counts,cached,failure],device=device)
    array_scan(counts,offsets);array_scan(cached,cache_offsets)
    # Two device-to-host scalar totals determine allocation. No node/radius data
    # is copied back for panel construction, sorting or index generation.
    totals=wp.empty(2,dtype=wp.int64,device='cpu',pinned=device.is_cuda)
    wp.copy(totals,offsets,dest_offset=0,src_offset=branches,count=1)
    wp.copy(totals,cache_offsets,dest_offset=1,src_offset=branches,count=1)
    wp.synchronize_device(device)
    total,unique=map(int,totals.numpy())
    if failure.numpy()[0]:raise ValueError('device tetrahedral panel/sample budget exceeded')
    if max(total,unique)>2**31-1:raise ValueError('device quadrature indices exceed int32 capacity')
    nodes=wp.empty(count+1,dtype=int,**kw);profile_offsets=wp.empty_like(nodes);tile_counts=wp.zeros_like(nodes);tile_offsets=wp.empty_like(nodes)
    wp.launch(api.row_counts,count+1,inputs=[offsets,cache_offsets,nodes,profile_offsets,tile_counts,failure],device=device)
    array_scan(tile_counts,tile_offsets)
    tile_total=wp.empty(1,dtype=int,device='cpu',pinned=device.is_cuda)
    wp.copy(tile_total,tile_offsets,src_offset=count,count=1);wp.synchronize_device(device);tiles=int(tile_total.numpy()[0])
    if failure.numpy()[0]:raise ValueError('device tetrahedral sample budget exceeded per interaction')
    scalars=unique*len(ev.host_plan.profiles)+tiles*len(ev.host_plan.requests)
    width=8 if ev.precision=='float64' else 4
    storage=width*(4*total+unique+4*count)+4*(total+unique+tiles+3*(count+1))+max(width*scalars,92*(total//order))
    if storage>MAX_RULE_BYTES:raise ValueError('device tet quadrature storage exceeds the 1 GiB per-rule budget')
    result=dict(directions=wp.empty(total,dtype=api.vec,**kw),weights=wp.empty(total,dtype=api.real,**kw),
        radii=wp.empty(unique,dtype=api.real,**kw),profile_index=wp.empty(total,dtype=int,**kw),
        profile_kind=wp.empty(unique,dtype=int,**kw),
        node_offsets=nodes,profile_offsets=profile_offsets,tile_offsets=tile_offsets,
        tile_rows=wp.empty(tiles,dtype=int,**kw),tiles=tiles)
    info=wp.empty((total//order,10),dtype=wp.float64,**kw);flags=wp.empty((total//order,3),dtype=int,**kw)
    wp.launch(api.fill,branches,inputs=shared+[info,flags,offsets,cache_offsets,failure],device=device)
    if total:
        wp.launch(api.generate,total,inputs=[info,flags,order,points,gauss,result['directions'],result['weights'],result['radii'],result['profile_index'],result['profile_kind']],device=device)
    wp.launch(api.tile_rows,count,inputs=[tile_offsets,result['tile_rows']],device=device)
    if failure.numpy()[0]:raise ValueError('device quadrature count/fill disagreement')
    return result
