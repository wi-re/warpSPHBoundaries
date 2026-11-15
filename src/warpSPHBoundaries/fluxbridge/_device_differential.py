"""Union analytic field jets with a bounded once-per-interaction workspace."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .triangle_func import functions as triangle_functions

wp.set_module_options({'enable_backward':False,'fuse_fp':False})
WORKSPACE_BYTES=8*1024*1024
CUDA_WORKSPACE_BYTES=128*1024*1024


def workspace_budget(device):
    # Measured 8/32/64/128 MiB CUDA sweep: degree-nine FP64 remains below
    # 1 M interactions/s at 64 MiB. Low degrees stop at two blocks/SM instead
    # of allocating this entire allowance. CPU keeps its smaller row workspace.
    return CUDA_WORKSPACE_BYTES if device.is_cuda else WORKSPACE_BYTES


def compact_plan(evaluator):
    """Exact integer liveness map; mutually exclusive triangle modes overlap."""
    from .triangle_plan import compile_plan
    _,arrays=compile_plan(evaluator.host_plan.requests,evaluator.host_plan.kernel,evaluator.host_plan.compact)
    slots=[[-1]*3 for _ in arrays['groups']];used=set(arrays['terms']);boundary=arrays['interior_start'][0];counts=[]
    for first,last in ((0,boundary),(boundary,len(slots))):
        count=0
        for group in range(first,last):
            for axis in range(3):
                if (group,axis) in used:slots[group][axis]=count;count+=1
        counts.append(count)
    evaluator.plan.compact=1
    evaluator.plan.slots=wp.array(slots,dtype=int,device=evaluator.device).reshape((len(slots),3))
    evaluator.width=max(1,*counts)+1
    evaluator.static_bytes+=evaluator.plan.slots.capacity


@lru_cache(None)
def kernels(precision,components,jets,vector):
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    interaction=api.interaction_row;power=api.power
    accumulation=wp.types.vector(length=components,dtype=real)

    @wp.kernel(module='unique',enable_backward=False)
    def contract(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                 pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                 work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),
                 terms:wp.array2d(dtype=int),factors:wp.array(dtype=real),offsets:wp.array(dtype=int),coefficients:wp.array3d(dtype=real),
                 pairs:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int)):
        slot=wp.tid()
        for row in range(slot,pairs.shape[0],work.shape[0]):
            if status[0]==0 and wp.int64(row)<live[0]:
                interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,row,slot)
                delta=queries[pq[row]]-shifts[row]-origins[pe[row]]
                count=coefficients.shape[1]
                for jet in range(wp.static(jets)):
                    values=accumulation(real(0.0));residuals=accumulation(real(0.0))
                    for a in range(count):
                        weight=real(0.0);residual=real(0.0)
                        for t in range(offsets[a],offsets[a+1]):
                            term=factors[t]*moments[slot,jet*count+terms[t,1]]
                            for j in range(3):term=term*power(delta[j],terms[t,2+j])
                            new=weight+term
                            if wp.abs(weight)>=wp.abs(term):residual=residual+((weight-new)+term)
                            else:residual=residual+((term-new)+weight)
                            weight=new
                        weight=weight+residual
                        for c in range(wp.static(components)):
                            term=coefficients[pe[row],a,c]*weight;new=values[c]+term
                            if wp.abs(values[c])>=wp.abs(term):residuals[c]=residuals[c]+((values[c]-new)+term)
                            else:residuals[c]=residuals[c]+((term-new)+values[c])
                            values[c]=new
                    for c in range(wp.static(components)):pairs[row,jet*wp.static(components)+c]=values[c]+residuals[c]
            else:
                value=real(0.0)
                if status[0]!=0:value=real(wp.nan)
                for c in range(pairs.shape[1]):pairs[row,c]=value

    @wp.kernel(module='unique',enable_backward=False)
    def assemble(pairs:wp.array2d(dtype=real),offsets:wp.array(dtype=int),status:wp.array(dtype=int),
                 value:wp.array2d(dtype=real),gradient:wp.array3d(dtype=real),hessian:wp.array4d(dtype=real),
                 laplacian:wp.array2d(dtype=real),divergence:wp.array(dtype=real),curl:wp.array(dtype=real)):
        qi=wp.tid()
        for jet in range(wp.static(jets)):
            for c in range(wp.static(components)):
                total=real(0.0);residual=real(0.0)
                if status[0]==0:
                    for row in range(offsets[qi],offsets[qi+1]):
                        term=pairs[row,jet*wp.static(components)+c]-residual;new=total+term
                        residual=(new-total)-term;total=new
                else:total=real(wp.nan)
                if jet==0:value[qi,c]=total
                if jet==1:gradient[qi,c,0]=total
                if jet==2:gradient[qi,c,1]=total
                if wp.static(jets==6):
                    if jet==3:hessian[qi,c,0,0]=total
                    if jet==4:hessian[qi,c,0,1]=total;hessian[qi,c,1,0]=total
                    if jet==5:hessian[qi,c,1,1]=total
        if wp.static(jets==6):
            for c in range(wp.static(components)):laplacian[qi,c]=hessian[qi,c,0,0]+hessian[qi,c,1,1]
        if wp.static(vector):
            divergence[qi]=gradient[qi,0,0]+gradient[qi,1,1]
            curl[qi]=gradient[qi,1,0]-gradient[qi,0,1]

    return SimpleNamespace(contract=contract,assemble=assemble)


def initialize(batch):
    owner=batch.owner;ev=batch.evaluator;n=batch.query_count;c=owner.components
    batch.field_weights=wp.empty((0,0),dtype=ev.api.real,device=ev.device)
    batch.field_relative=wp.empty(0,dtype=ev.api.vec,device=ev.device)
    batch.gradient=wp.empty((n,c,2),dtype=ev.api.real,device=ev.device)
    batch.hessian=wp.empty((n if owner.hessian else 0,c,2,2),dtype=ev.api.real,device=ev.device)
    batch.laplacian=wp.empty((n if owner.hessian else 0,c),dtype=ev.api.real,device=ev.device)
    vector=owner.field.shape==(2,)
    batch.divergence=wp.empty(n if vector else 0,dtype=ev.api.real,device=ev.device)
    batch.curl=wp.empty(n if vector else 0,dtype=ev.api.real,device=ev.device)
    batch.jet_api=kernels(ev.precision,c,len(owner.derivatives),vector)
    batch.results=dict(interpolation=batch.values.reshape((n,)+owner.field.shape),gradient=batch.gradient.reshape((n,)+owner.field.shape+(2,)))
    if owner.hessian:
        batch.results.update(hessian=batch.hessian.view(wp.types.matrix(shape=(2,2),dtype=ev.api.real)).reshape((n,)+owner.field.shape),laplacian=batch.laplacian.reshape((n,)+owner.field.shape))
    if vector:batch.results.update(divergence=batch.divergence,curl=batch.curl)


def launch(batch):
    ev=batch.evaluator;o=batch.owner;batch.refresh_status();batch.transpose_launched=False
    if batch.work.shape[0]:
        wp.launch(batch.jet_api.contract,batch.work.shape[0],inputs=[batch.q,batch.h,ev.facets,ev.starts,batch.pq,batch.pe,batch.shifts,
                  ev.plan,ev.scales,batch.work,batch.moments,o.origins,o.terms,o.factors,o.term_offsets,o.coefficients,batch.pairs,
                  batch.neighbors.live_count,batch.status],device=ev.device)
    if batch.query_count:
        wp.launch(batch.jet_api.assemble,batch.query_count,inputs=[batch.pairs,batch.offsets,batch.status,batch.values,batch.gradient,
                  batch.hessian,batch.laplacian,batch.divergence,batch.curl],device=ev.device)
    batch.launched=True
    return batch.results
