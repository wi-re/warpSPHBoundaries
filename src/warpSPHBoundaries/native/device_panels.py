"""Native FP64 angular-panel preparation with selected-dtype output arrays."""
import numpy as np
import torch
from ..fluxbridge.quadrature_plan import gauss_rule
from ._panel_build import panel_build
MAX_RULE_BYTES=2**30

def samples(batch,local,queries,supports,order):
    ev=batch.evaluator;device=ev.device;dtype=ev.dtype;count=batch.count;branches=24*count
    def empty(shape,dtype):return torch.empty(shape,device=device,dtype=dtype)
    def zeros(shape,dtype):return torch.zeros(shape,device=device,dtype=dtype)
    if not count or not ev.host_plan.requests:
        return dict(directions=empty((0,3),dtype),weights=empty(0,dtype),radii=empty(0,dtype),profile_index=empty(0,torch.int32),profile_kind=empty(0,torch.int32),node_offsets=zeros(count+1,torch.int32),profile_offsets=zeros(count+1,torch.int32),tile_offsets=zeros(count+1,torch.int32),tile_rows=empty(0,torch.int32),tiles=0)
    tensor=lambda a,kind:torch.tensor(np.asarray(a).copy(),device=device,dtype=kind)
    points,weights=gauss_rule(order).T
    counts=zeros(branches+1,torch.int64);cached=zeros(branches+1,torch.int64);offsets=empty(branches+1,torch.int64);cache_offsets=empty(branches+1,torch.int64);failure=zeros(1,torch.int32)
    data=[tensor(local,torch.float64),ev.starts,batch.pe,tensor(queries,torch.float64),tensor(supports,torch.float64),empty(count,torch.int32),tensor(points,torch.float64),tensor(weights,torch.float64),empty((0,10),torch.float64),empty((0,3),torch.int32),counts,cached,failure,offsets,cache_offsets,empty(0,torch.int32),empty(0,torch.int32),empty(0,torch.int32),empty(0,torch.int32),empty(0,torch.int32),empty((0,3),dtype),empty(0,dtype),empty(0,dtype),empty(0,torch.int32),empty(0,torch.int32)]
    api=panel_build(ev.precision);cubic=int(ev.host_plan.kernel=='cubic')
    if device.type=='cuda':torch.cuda.current_stream(device).wait_event(ev.ready)
    def run(mode):
        if device.type=='cuda':
            stream=torch.cuda.current_stream(device)
            for a in data:a.record_stream(stream)
        api.run(data,mode,order,cubic)
    run(0);torch.cumsum(counts,0,out=offsets);torch.cumsum(cached,0,out=cache_offsets)
    total,unique=map(int,torch.stack((offsets[-1],cache_offsets[-1])).cpu().numpy())
    if failure.item():raise ValueError('device tetrahedral panel/sample budget exceeded')
    if max(total,unique)>2**31-1:raise ValueError('device quadrature indices exceed int32 capacity')
    nodes=empty(count+1,torch.int32);profiles=empty(count+1,torch.int32);tile_counts=zeros(count+1,torch.int32);tile_offsets=empty(count+1,torch.int32)
    data[15:19]=[nodes,profiles,tile_counts,tile_offsets];run(1);torch.cumsum(tile_counts,0,out=tile_offsets);tiles=int(tile_offsets[-1].item())
    if failure.item():raise ValueError('device tetrahedral sample budget exceeded per interaction')
    scalars=unique*len(ev.host_plan.profiles)+tiles*len(ev.host_plan.requests);width=8 if ev.precision=='float64' else 4
    storage=width*(4*total+unique+4*count)+4*(total+unique+tiles+3*(count+1))+max(width*scalars,92*(total//order))
    if storage>MAX_RULE_BYTES:raise ValueError('device tet quadrature storage exceeds the 1 GiB per-rule budget')
    result=dict(directions=empty((total,3),dtype),weights=empty(total,dtype),radii=empty(unique,dtype),profile_index=empty(total,torch.int32),profile_kind=empty(unique,torch.int32),node_offsets=nodes,profile_offsets=profiles,tile_offsets=tile_offsets,tile_rows=empty(tiles,torch.int32),tiles=tiles)
    data[8]=empty((total//order,10),torch.float64);data[9]=empty((total//order,3),torch.int32);data[19:]=[result['tile_rows'],result['directions'],result['weights'],result['radii'],result['profile_index'],result['profile_kind']]
    run(2)
    if total:run(3)
    run(4)
    if failure.item():raise ValueError('device quadrature count/fill disagreement')
    return result
