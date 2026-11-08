"""Unchanged two-order tetrahedral and polynomial-field preparation policies."""
from types import SimpleNamespace
import numpy as np
import torch
from ..fluxbridge import tet_plan as host
from .tetra import wait,field_runtime

NAMES=('requests','coefficients','lengths','bounds','constants','inner_scaled','inner_lengths','directions','radii','weights','node_offsets','profile_index','profile_offsets','profile_kind','bound_queries','bound_supports','profiles','partials','tile_offsets','tile_rows')

class Rule(SimpleNamespace):
    @property
    def tensors(self):return tuple(getattr(self,name) for name in NAMES)

def build(batch,local,queries,supports,order):
    ev=batch.evaluator
    if ev.preparation=='device':
        from .device_panels import samples
        data=samples(batch,local,queries,supports,order)
        plan=Rule(**dict(zip(NAMES[:7],ev.plan)),**data)
        plan.bound_queries=batch.evaluation_queries.clone()
        plan.bound_supports=torch.tensor(np.asarray(supports).copy(),device=ev.device,dtype=ev.dtype)
        plan.profiles=torch.empty((plan.radii.shape[0],len(ev.host_plan.profiles)),device=ev.device,dtype=ev.dtype)
        plan.partials=torch.empty((plan.tiles,len(ev.host_plan.requests)),device=ev.device,dtype=ev.dtype);plan.ready=None
        if ev.device.type=='cuda':plan.ready=torch.cuda.Event(external=True);plan.ready.record(torch.cuda.current_stream(ev.device))
        return plan
    dirs=[];radii=[];weights=[];offsets=[0];indices=[];profile_offsets=[0];kinds=[]
    for row,ei in enumerate(batch.neighbors.element):
        facets=local[ev.geometry.starts[ei]:ev.geometry.starts[ei+1]]
        if not ev.host_plan.requests or host.disjoint(facets,queries[row],supports[row]):u,r,w,kind=np.empty((0,3)),np.empty(0),np.empty(0),np.empty(0,np.int32)
        else:u,r,w,kind=host.prepared_samples(facets,queries[row],supports[row],ev.host_plan.kernel,order)
        if len(r)>2_000_000:raise ValueError('tet quadrature sample budget exceeded')
        dtype=np.float64 if ev.precision=='float64' else np.float32
        if not np.any(kind):unique_radius,inverse=np.unique(r.astype(dtype),return_inverse=True);unique_kind=np.zeros(len(unique_radius),np.int32)
        else:
            stored=np.empty(len(r),dtype=[('kind',np.int32),('radius',dtype)]);stored['kind']=kind;stored['radius']=r
            unique,inverse=np.unique(stored,return_inverse=True);unique_radius,unique_kind=unique['radius'],unique['kind']
        dirs.append(u);radii.append(unique_radius);kinds.append(unique_kind);weights.append(w);offsets.append(offsets[-1]+len(r))
        indices.append(inverse+profile_offsets[-1]);profile_offsets.append(profile_offsets[-1]+len(unique_radius))
    if not dirs:dirs=[np.empty((0,3))];radii=[np.empty(0)];weights=[np.empty(0)]
    tile_counts=(np.diff(offsets)+255)//256;tile_offsets=np.r_[0,np.cumsum(tile_counts)]
    scratch=profile_offsets[-1]*len(ev.host_plan.profiles)+int(tile_offsets[-1])*len(ev.host_plan.requests)
    if scratch*(8 if ev.precision=='float64' else 4)>2**30:raise ValueError('tet quadrature profile/tile storage exceeds the 1 GiB per-rule budget')
    tensor=lambda a,integer=False:torch.tensor(np.asarray(a).copy(),device=ev.device,dtype=torch.int32 if integer else ev.dtype)
    plan=Rule(**dict(zip(NAMES[:7],ev.plan)))
    plan.directions=tensor(np.concatenate(dirs));plan.radii=tensor(np.concatenate(radii));plan.weights=tensor(np.concatenate(weights));plan.node_offsets=tensor(offsets,True)
    plan.profile_index=tensor(np.concatenate(indices) if indices else np.empty(0),True);plan.profile_offsets=tensor(profile_offsets,True);plan.profile_kind=tensor(np.concatenate(kinds) if kinds else np.empty(0,np.int32),True)
    plan.bound_queries=batch.evaluation_queries.clone();plan.bound_supports=tensor(supports)
    plan.profiles=torch.empty((profile_offsets[-1],len(ev.host_plan.profiles)),device=ev.device,dtype=ev.dtype)
    plan.tiles=int(tile_offsets[-1]);plan.partials=torch.empty((plan.tiles,len(ev.host_plan.requests)),device=ev.device,dtype=ev.dtype)
    plan.tile_offsets=tensor(tile_offsets,True);plan.tile_rows=tensor(np.repeat(np.arange(batch.count),tile_counts),True);plan.ready=None
    if ev.device.type=='cuda':plan.ready=torch.cuda.Event(external=True);plan.ready.record(torch.cuda.current_stream(ev.device))
    return plan

def prepare(batch,plan,work):
    wait(batch,plan,(*plan.tensors,work));batch.evaluator.api.prepare(plan.tensors,work)

def bind(batch,minimum_order=None):
    ev=batch.evaluator;previous=getattr(batch,'quadrature',{}).get('promotions',0) if minimum_order is not None else 0
    tolerance=1e-14 if ev.precision=='float64' else 1e-5
    pad=lambda a:np.pad(a,((0,0),(0,3-a.shape[1])))
    queries=pad(batch.queries[batch.neighbors.query])-pad(batch.neighbors.shift)-ev.element_origins[batch.neighbors.element]
    supports=batch.supports[batch.neighbors.query];local=ev.geometry.facets.copy();owners=np.repeat(np.arange(len(ev.geometry.elements)),np.diff(ev.geometry.starts));local-=ev.element_origins[owners,None,:]
    order=ev.nodes if minimum_order is None else minimum_order;plan=build(batch,local,queries,supports,order);prepare(batch,plan,batch.work);promotions=0;error=0.
    if batch.work.numel():
        while True:
            other=order+8 if order<64 else 56;high=build(batch,local,queries,supports,other);check=torch.empty_like(batch.work);prepare(batch,high,check)
            low_values=batch.work.cpu().numpy();high_values=check.cpu().numpy();error=float(np.max(abs(low_values-high_values)/(1+abs(high_values))))
            if np.isfinite(error) and error<=tolerance:break
            if order>=64:raise ValueError(f'tet quadrature did not converge: mixed difference {error}')
            plan=high;order=other;batch.work=check;promotions+=1
    batch.integration_plan=plan
    if batch.is_field_batch and batch.work.numel():batch.comparison_plan=high;batch.comparison_work=check
    batch.quadrature=dict(nodes=order,requested_nodes=ev.nodes,comparison_nodes=other if batch.work.numel() else None,worst_mixed_difference=error,budget=tolerance,promotions=previous+promotions,samples=plan.weights.shape[0],cached_radii=plan.radii.shape[0],preparation=ev.preparation,geometry_precision='float64',control='two-rule convergence on normalized requested moments; not a certified error bound')
    batch.quadrature_bytes=sum(a.numel()*a.element_size() for a in plan.tensors[7:])
    if batch.work.numel():batch.quadrature.update(comparison_sample_count=high.weights.shape[0],comparison_cached_radii=high.radii.shape[0])
    if ev.preparation=='host':batch.quadrature['unique_profile_arguments']=plan.radii.shape[0]

def contract(batch,plan,work,out):
    data=field_runtime(batch,plan,work,out);wait(batch,plan,data);batch.evaluator.api.field_contract(data,batch.evaluator.dimensions)

def setup_field(batch):
    ev=batch.evaluator;owner=batch.owner
    if not hasattr(owner,'term_offsets'):
        counts=np.bincount(owner.host_plan.terms[:,0],minlength=len(owner.alphas))
        owner.term_offsets=torch.tensor(np.r_[0,np.cumsum(counts)].astype(np.int32),device=ev.device,dtype=torch.int32);owner.tet_ready=None
        if ev.device.type=='cuda':owner.tet_ready=torch.cuda.Event(external=True);owner.tet_ready.record(torch.cuda.current_stream(ev.device))
    batch.field_weights=torch.empty((batch.count,len(owner.alphas)),device=ev.device,dtype=ev.dtype);batch.field_weight_errors=torch.empty_like(batch.field_weights);batch.field_ready=None
    if ev.device.type=='cuda':batch.field_ready=torch.cuda.Event(external=True);batch.field_ready.record(torch.cuda.current_stream(ev.device))
    if not batch.count or not batch.columns:return
    tolerance=1e-12 if ev.precision=='float64' else 1e-5;promotions=0
    while True:
        contract(batch,batch.integration_plan,batch.work,batch.pairs)
        other=torch.empty_like(batch.pairs);contract(batch,batch.comparison_plan,batch.comparison_work,other)
        value=batch.pairs.cpu().numpy();reference=other.cpu().numpy();error=float(np.max(abs(value-reference)/(1+abs(reference))))
        if np.isfinite(error) and error<=tolerance:break
        order=batch.quadrature['nodes']
        if order>=32:raise ValueError(f'tet polynomial field did not converge in {ev.precision}: mixed difference {error}; use a better conditioned field/precision')
        bind(batch,minimum_order=order+8);promotions+=1
    batch.quadrature.update(field_mixed_difference=error,field_budget=tolerance,field_promotions=promotions)
    del batch.comparison_plan,batch.comparison_work
