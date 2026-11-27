"""Union analytic field jets with a bounded once-per-interaction workspace."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from ._static_array import static_array
from .triangle_func import functions as triangle_functions

wp.set_module_options({'enable_backward':False,'fuse_fp':False})
WORKSPACE_BYTES=8*1024*1024
CUDA_WORKSPACE_BYTES=128*1024*1024


def workspace_budget(device):
    # Bounded CUDA allowance, budgeted from the live layout at construction.
    # Low degrees stop at the worker cap; reduced rows improve high-degree
    # concurrency without increasing this ceiling. CPU retains its smaller pool.
    return CUDA_WORKSPACE_BYTES if device.is_cuda else WORKSPACE_BYTES


def uses_channels(owner):
    """Measured CUDA vector/all-six-jet domain; shape metadata only."""
    return owner.evaluator.device.is_cuda and owner.field.shape==(2,) and len(owner.derivatives)==6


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
    evaluator.plan.slots=static_array(slots,dtype=int,device=evaluator.device).reshape((len(slots),3))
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


def initialize_results(batch):
    owner=batch.owner;ev=batch.evaluator;n=batch.query_count;c=owner.components
    batch.gradient=wp.empty((n,c,2),dtype=ev.api.real,device=ev.device)
    batch.hessian=wp.empty((n if owner.hessian else 0,c,2,2),dtype=ev.api.real,device=ev.device)
    batch.laplacian=wp.empty((n if owner.hessian else 0,c),dtype=ev.api.real,device=ev.device)
    vector=owner.field.shape==(2,)
    batch.divergence=wp.empty(n if vector else 0,dtype=ev.api.real,device=ev.device)
    batch.curl=wp.empty(n if vector else 0,dtype=ev.api.real,device=ev.device)
    batch.results=dict(interpolation=batch.values.reshape((n,)+owner.field.shape),gradient=batch.gradient.reshape((n,)+owner.field.shape+(2,)))
    if owner.hessian:
        batch.results.update(hessian=batch.hessian.view(wp.types.matrix(shape=(2,2),dtype=ev.api.real)).reshape((n,)+owner.field.shape),laplacian=batch.laplacian.reshape((n,)+owner.field.shape))
    if vector:batch.results.update(divergence=batch.divergence,curl=batch.curl)
    from ._device_results import DeviceResults
    batch.output_contract=DeviceResults(tuple(batch.results.values()),ev.precision,ev.device)


def initialize(batch):
    owner=batch.owner;ev=batch.evaluator;c=owner.components
    batch.field_weights=wp.empty((0,0),dtype=ev.api.real,device=ev.device)
    batch.field_relative=wp.empty(0,dtype=ev.api.vec,device=ev.device)
    initialize_results(batch)
    vector=owner.field.shape==(2,)
    channels=None
    if uses_channels(owner):
        from ._device_triangle_channels import kernels as channel_kernels
        channels=channel_kernels(ev.precision,owner.field.degree,32 if owner.field.degree==9 else 256)
    batch.jet_api=channels if channels is not None else kernels(ev.precision,c,len(owner.derivatives),vector)
    if batch.differential_transpose:
        batch.transpose_residual=wp.empty((0,0,0),dtype=ev.api.real,device=ev.device)
        batch.transpose_api=channels if channels is not None else transpose_kernels(ev.precision,c,len(owner.derivatives),vector,owner.field.degree,local_reduction=not ev.device.is_cuda)
        if channels is not None:batch.combined_api=channels
        else:
            batch.combined_api=combined_kernels(ev.precision,c,len(owner.derivatives),vector,owner.field.degree,ev.width>=c*len(owner.alphas) and c<=len(owner.derivatives),local_reduction=not ev.device.is_cuda)
        batch.empty_loads=wp.empty(0,dtype=ev.api.real,device=ev.device)


def launch(batch):
    ev=batch.evaluator;o=batch.owner;batch.refresh_status();batch.transpose_launched=False
    if batch.work.shape[0]:
        wp.launch(batch.jet_api.contract,batch.work.shape[0],inputs=[batch.q,batch.h,ev.facets,ev.starts,batch.pq,batch.pe,batch.shifts,
                  ev.plan,ev.scales,batch.work,batch.moments,o.origins,o.terms,o.factors,o.term_offsets,o.coefficients,batch.pairs,
                  batch.neighbors.live_count,batch.status],device=ev.device)
    if batch.query_count:
        wp.launch(batch.jet_api.assemble,batch.query_count,inputs=[batch.pairs,batch.offsets,batch.status,batch.values,batch.gradient,
                  batch.hessian,batch.laplacian,batch.divergence,batch.curl],device=ev.device)
    batch.output_contract.run(batch.status)
    batch.launched=True
    return batch.results


@lru_cache(None)
def translation_function(precision,degree):
    api=triangle_functions(precision);real,vec=api.real,api.vec;power=api.power

    @wp.func
    def translate(moments:wp.array2d(dtype=real),worker:int,first:int,count:int,delta:vec):
        for axis in range(2):
            axis=wp.static(axis)
            order=int(wp.static(degree))
            while order>=0:
                b=order
                while b>=0:
                    a=order-b;target=order*(order+1)//2+b
                    n=a
                    if wp.static(axis==1):n=b
                    total=real(0.0);correction=real(0.0)
                    k=int(0);choose=int(1)
                    while k<=n:
                        x=k;y=b
                        if wp.static(axis==1):x=a;y=k
                        source=(x+y)*(x+y+1)//2+y
                        term=real(choose)*moments[worker,first+source]*power(delta[wp.static(axis)],n-k)
                        new=total+term
                        if wp.abs(total)>=wp.abs(term):correction=correction+((total-new)+term)
                        else:correction=correction+((term-new)+total)
                        total=new
                        choose=choose*(n-k)//(k+1);k=k+1
                    moments[worker,first+target]=total+correction
                    b=b-1
                order=order-1
    return translate


@lru_cache(None)
def transpose_kernels(precision,components,jets,vector,degree,compensated=False,local_reduction=False):
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    interaction=api.interaction_row;power=api.power
    translate=translation_function(precision,degree)
    folded=components<=jets
    channels=components if folded else jets
    jet_loads=wp.types.matrix(shape=(components,jets),dtype=real)
    values_type=wp.types.vector(length=components,dtype=real)

    @wp.struct
    class Loads:
        interpolation:wp.array2d(dtype=real)
        gradient:wp.array3d(dtype=real)
        hessian:wp.array4d(dtype=real)
        laplacian:wp.array2d(dtype=real)
        divergence:wp.array(dtype=real)
        curl:wp.array(dtype=real)

    @wp.func
    def load(x:Loads,q:int,c:int,j:int):
        value=real(0.0)
        if j==0 and x.interpolation.shape[0]:value=value+x.interpolation[q,c]
        if j==1 or j==2:
            axis=j-1
            if x.gradient.shape[0]:value=value+x.gradient[q,c,axis]
            if wp.static(vector):
                if x.divergence.shape[0] and c==axis:value=value+x.divergence[q]
                if x.curl.shape[0]:
                    if axis==0 and c==1:value=value+x.curl[q]
                    if axis==1 and c==0:value=value-x.curl[q]
        if wp.static(jets==6):
            if j==3 or j==5:
                axis=(j-3)//2
                if x.hessian.shape[0]:value=value+x.hessian[q,c,axis,axis]
                if x.laplacian.shape[0]:value=value+x.laplacian[q,c]
            if j==4 and x.hessian.shape[0]:value=value+x.hessian[q,c,0,1]+x.hessian[q,c,1,0]
        return value

    # CPU element owners may sum thousands of interactions. Their correction
    # lives only during that element reduction (440 bytes at vector P9 FP32).
    # It is neither retained storage nor a coefficient-sized CUDA local array.
    reduction_state=wp.types.vector(length=components*(degree+1)*(degree+2)//2 if local_reduction else 1,dtype=real)

    @wp.kernel(module='unique',enable_backward=False)
    def guard(loads:Loads,volumes:wp.array(dtype=real),status:wp.array(dtype=int)):
        q=wp.tid();valid=wp.isfinite(volumes[q]) and volumes[q]>=real(0.0)
        # Validate entries individually: cancelling infinities/NaNs must not
        # become valid combined loads, including the off-diagonal Hessian.
        for c in range(wp.static(components)):
            if loads.interpolation.shape[0]:valid=valid and wp.isfinite(loads.interpolation[q,c])
            if loads.gradient.shape[0]:
                for a in range(2):valid=valid and wp.isfinite(loads.gradient[q,c,a])
            if loads.hessian.shape[0]:
                for a in range(2):
                    for b in range(2):valid=valid and wp.isfinite(loads.hessian[q,c,a,b])
            if loads.laplacian.shape[0]:valid=valid and wp.isfinite(loads.laplacian[q,c])
            for j in range(wp.static(jets)):valid=valid and wp.isfinite(load(loads,q,c,j))
        if loads.divergence.shape[0]:valid=valid and wp.isfinite(loads.divergence[q])
        if loads.curl.shape[0]:valid=valid and wp.isfinite(loads.curl[q])
        if not valid:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def transpose(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                  pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                  work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),
                  terms:wp.array2d(dtype=int),factors:wp.array(dtype=real),offsets:wp.array(dtype=int),
                  reverse:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),loads:Loads,volumes:wp.array(dtype=real),
                  out:wp.array3d(dtype=real),residual:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        worker=wp.tid()
        for e in range(worker,out.shape[0],work.shape[0]):
            reduction_error=reduction_state(real(0))
            for a in range(out.shape[1]):
                for c in range(wp.static(components)):
                    out[e,a,c]=real(0.0)
                    if wp.static(compensated):residual[e,a,c]=real(0.0)
            if status[0]==0:
                # One writer owns an element. Each interaction's union moments
                # and translated weights are computed once, shared by every
                # output component. No per-pair coefficient-load pack exists.
                for k in range(reverse_offsets[e],reverse_offsets[e+1]):
                    row=reverse[k];qi=pq[row]
                    interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,row,worker)
                    delta=queries[qi]-shifts[row]-origins[e]
                    # Reuse the material action's descending two-axis
                    # translation. Derivative moments already carry their
                    # physical h powers; translate in physical coordinates.
                    count=out.shape[1]
                    ell=jet_loads(real(0.0))
                    for c in range(wp.static(components)):
                        for j in range(wp.static(jets)):ell[c,j]=load(loads,qi,c,j)
                    if wp.static(folded):
                        # Translation is linear. Contract physical jet loads
                        # first, then translate only the live field components.
                        # All jets of one monomial are read before overwriting
                        # its slots; the existing moment row is the sole buffer.
                        for a in range(count):
                            values=values_type(real(0.0));corrections=values_type(real(0.0))
                            for j in range(wp.static(jets)):
                                moment=moments[worker,j*count+a]
                                for c in range(wp.static(components)):
                                    term=moment*ell[c,j];new=values[c]+term
                                    if wp.abs(values[c])>=wp.abs(term):corrections[c]=corrections[c]+((values[c]-new)+term)
                                    else:corrections[c]=corrections[c]+((term-new)+values[c])
                                    values[c]=new
                            for c in range(wp.static(components)):moments[worker,c*count+a]=values[c]+corrections[c]
                    for j in range(wp.static(channels)):
                        translate(moments,worker,j*count,count,delta)
                    for a in range(count):
                        for c in range(wp.static(components)):
                            term=real(0.0);correction=real(0.0)
                            if wp.static(folded):term=moments[worker,c*count+a]
                            else:
                                for j in range(wp.static(jets)):
                                    value=moments[worker,j*count+a]*ell[c,j]
                                    new=term+value
                                    if wp.abs(term)>=wp.abs(value):correction=correction+((term-new)+value)
                                    else:correction=correction+((value-new)+term)
                                    term=new
                            term=(term+correction)*volumes[qi]
                            total=out[e,a,c];new=total+term
                            if wp.static(local_reduction):
                                r=reduction_error[c*out.shape[1]+a]
                                if wp.abs(total)>=wp.abs(term):r=r+((total-new)+term)
                                else:r=r+((term-new)+total)
                                reduction_error[c*out.shape[1]+a]=r
                            elif wp.static(compensated):
                                r=residual[e,a,c]
                                if wp.abs(total)>=wp.abs(term):r=r+((total-new)+term)
                                else:r=r+((term-new)+total)
                                residual[e,a,c]=r
                            out[e,a,c]=new
            for a in range(out.shape[1]):
                for c in range(wp.static(components)):
                    if wp.static(local_reduction):out[e,a,c]=out[e,a,c]+reduction_error[c*out.shape[1]+a]
                    elif wp.static(compensated):out[e,a,c]=out[e,a,c]+residual[e,a,c]
                    if not wp.isfinite(out[e,a,c]):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a,c=wp.tid()
        if status[0]!=0:out[e,a,c]=real(wp.nan)
    return SimpleNamespace(Loads=Loads,load=load,guard=guard,transpose=transpose,gate=gate)


@lru_cache(None)
def joint_interaction_function(precision,components,jets,vector,degree,folded):
    """Shared analytic interaction; only moments/work live until assembly."""
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    interaction=api.interaction_row;translate=translation_function(precision,degree)
    transpose_api=transpose_kernels(precision,components,jets,vector,degree)
    Loads,load=transpose_api.Loads,transpose_api.load
    jet_values=wp.types.matrix(shape=(jets,components),dtype=real)
    component_values=wp.types.vector(length=components,dtype=real)

    @wp.func
    def prepare(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),coefficients:wp.array3d(dtype=real),
                loads:Loads,pairs:wp.array2d(dtype=real),row:int,worker:int):
        qi=pq[row];e=pe[row];count=coefficients.shape[1]
        interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,row,worker)
        delta=queries[qi]-shifts[row]-origins[e]
        # These are the live requested query outputs and loads,
        # not a coefficient-sized local or global intermediate.
        ell=jet_values(real(0.0))
        values=jet_values(real(0.0));corrections=jet_values(real(0.0))
        for j in range(wp.static(jets)):
            for c in range(wp.static(components)):ell[j,c]=load(loads,qi,c,j)
        if wp.static(folded):
            # Integration has finished with work. Reuse its dead
            # columns for the live load-contracted moments while
            # the original moments feed the forward contraction.
            # Nothing survives this interaction or grows with pairs.
            for a in range(count):
                total=component_values(real(0.0));residual=component_values(real(0.0))
                for j in range(wp.static(jets)):
                    moment=moments[worker,j*count+a]
                    for c in range(wp.static(components)):
                        term=moment*ell[j,c];new=total[c]+term
                        if wp.abs(total[c])>=wp.abs(term):residual[c]=residual[c]+((total[c]-new)+term)
                        else:residual[c]=residual[c]+((term-new)+total[c])
                        total[c]=new
                for c in range(wp.static(components)):work[worker,c*count+a]=total[c]+residual[c]
            for c in range(wp.static(components)):translate(work,worker,c*count,count,delta)
        for j in range(wp.static(jets)):translate(moments,worker,j*count,count,delta)

        for a in range(count):
            for j in range(wp.static(jets)):
                weight=moments[worker,j*count+a]
                for c in range(wp.static(components)):
                    term=coefficients[e,a,c]*weight;new=values[j,c]+term
                    if wp.abs(values[j,c])>=wp.abs(term):corrections[j,c]=corrections[j,c]+((values[j,c]-new)+term)
                    else:corrections[j,c]=corrections[j,c]+((term-new)+values[j,c])
                    values[j,c]=new
        for j in range(wp.static(jets)):
            for c in range(wp.static(components)):pairs[row,j*wp.static(components)+c]=values[j,c]+corrections[j,c]
    return prepare


@lru_cache(None)
def combined_kernels(precision,components,jets,vector,degree,folded=True,atomic=False,local_reduction=False):
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    prepare=joint_interaction_function(precision,components,jets,vector,degree,folded)
    transpose_api=transpose_kernels(precision,components,jets,vector,degree)
    Loads,load=transpose_api.Loads,transpose_api.load
    component_values=wp.types.vector(length=components,dtype=real)

    # Same temporary CPU reduction state as the standalone transpose. CUDA
    # strategies keep their existing storage and reduction selection.
    reduction_state=wp.types.vector(length=components*(degree+1)*(degree+2)//2 if local_reduction else 1,dtype=real)

    @wp.kernel(module='unique',enable_backward=False)
    def combined(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                 pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                 work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),coefficients:wp.array3d(dtype=real),
                 reverse:wp.array(dtype=int),reverse_offsets:wp.array(dtype=int),loads:Loads,volumes:wp.array(dtype=real),
                 pairs:wp.array2d(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        worker=wp.tid()
        end=out.shape[0]
        if wp.static(atomic):end=pairs.shape[0]
        for index in range(worker,end,work.shape[0]):
            e=index;count=out.shape[1]
            reduction_error=reduction_state(real(0))
            first=int(0);last=int(0)
            if wp.static(atomic):first=index;last=index+1
            else:
                first=reverse_offsets[e];last=reverse_offsets[e+1]
                for a in range(count):
                    for c in range(wp.static(components)):out[e,a,c]=real(0.0)
            if status[0]==0:
                for k in range(first,last):
                    row=k
                    if wp.static(atomic):
                        # Forward adjacency is already COO. The terminal reverse
                        # offset supplies its device-live length in this trial;
                        # no coefficient contribution pack is materialized.
                        if row>=reverse_offsets[out.shape[0]]:continue
                        e=pe[row]
                    else:row=reverse[k]
                    qi=pq[row]
                    prepare(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,origins,coefficients,loads,pairs,row,worker)
                    for a in range(count):
                        reaction=component_values(real(0.0));residual=component_values(real(0.0))
                        if wp.static(not folded):
                            for j in range(wp.static(jets)):
                                weight=moments[worker,j*count+a]
                                for c in range(wp.static(components)):
                                    term=load(loads,qi,c,j)*weight;new=reaction[c]+term
                                    if wp.abs(reaction[c])>=wp.abs(term):residual[c]=residual[c]+((reaction[c]-new)+term)
                                    else:residual[c]=residual[c]+((term-new)+reaction[c])
                                    reaction[c]=new
                        for c in range(wp.static(components)):
                            term=reaction[c]+residual[c]
                            if wp.static(folded):term=work[worker,c*count+a]
                            if wp.static(atomic):wp.atomic_add(out,e,a,c,volumes[qi]*term)
                            else:
                                term=volumes[qi]*term;total=out[e,a,c];new=total+term
                                if wp.static(local_reduction):
                                    r=reduction_error[c*count+a]
                                    if wp.abs(total)>=wp.abs(term):r=r+((total-new)+term)
                                    else:r=r+((term-new)+total)
                                    reduction_error[c*count+a]=r
                                out[e,a,c]=new

            if wp.static(not atomic):
                for a in range(count):
                    for c in range(wp.static(components)):
                        if wp.static(local_reduction):out[e,a,c]=out[e,a,c]+reduction_error[c*count+a]
                        if not wp.isfinite(out[e,a,c]):wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def finite(out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a,c=wp.tid()
        if not wp.isfinite(out[e,a,c]):wp.atomic_max(status,0,6)
    return SimpleNamespace(combined=combined,atomic=atomic,finite=finite)


@lru_cache(None)
def grouped_kernels(precision,components,jets,vector,block=256,degree=0):
    """Polynomial COO action with block-local, equal-element reductions.

    Tile collectives cover every lane, including padding and failed inputs.
    Only one coefficient component is live in the shared reduction buffers.
    CUDA vector joint actions select this through the canonical batch.
    """
    if block not in (32,128,256):raise ValueError('grouped block must be 32, 128 or 256')
    if (components,jets,vector)!=(2,6,True):
        raise NotImplementedError('grouped COO currently supports vector fields with all six jets')
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    prepare=joint_interaction_function(precision,components,jets,vector,degree,True)
    base=transpose_kernels(precision,components,jets,vector,degree)
    Loads,load=base.Loads,base.load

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
            keys=wp.tile(key);rows=wp.tile(row)
            wp.tile_sort(keys,rows)
            e=wp.tile_extract(keys,lane);row=wp.tile_extract(rows,lane)
            active=e!=2147483647
            count=out.shape[1]
            if active:
                prepare(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,moments,origins,coefficients,loads,pairs,row,worker)
            left=wp.tile_zeros(shape=wp.static(block),dtype=real,storage='shared')
            right=wp.tile_zeros(shape=wp.static(block),dtype=real,storage='shared')
            for item in range(count*wp.static(components)):
                a=item//wp.static(components);c=item%wp.static(components)
                total=real(0.0)
                if active:total=volumes[pq[row]]*work[worker,c*count+a]
                wp.tile_scatter_masked(left,lane,total,True)
                # Ping-pong shared storage avoids read/write races between
                # stages. Equal sorted endpoint keys imply equal intervening
                # keys, so the scan never combines different elements.
                for stage in range(wp.static(block.bit_length()-1)):
                    stage=wp.static(stage);offset=wp.static(1<<stage)
                    previous=wp.max(0,lane-offset)
                    other=real(0.0)
                    if wp.static(stage%2==0):other=wp.tile_extract(left,previous)
                    else:other=wp.tile_extract(right,previous)
                    previous_key=wp.tile_extract(keys,previous)
                    if lane>=offset and previous_key==e:total=total+other
                    if wp.static(stage%2==0):wp.tile_scatter_masked(right,lane,total,True)
                    else:wp.tile_scatter_masked(left,lane,total,True)
                next_key=wp.tile_extract(keys,wp.min(wp.static(block)-1,lane+1))
                if active and (lane==wp.static(block)-1 or next_key!=e):wp.atomic_add(out,e,a,c,total)
            # All key reads must finish before another workspace-stride round
            # reuses the shared key/permutation tiles.
            wp.tile_scatter_masked(left,lane,real(0.0),False)
    finite=combined_kernels(precision,components,jets,vector,degree,True,atomic=True).finite
    return SimpleNamespace(combined=combined,atomic=True,finite=finite,grouped=True,block=block)


def transpose_inputs(batch,loads,volumes,out):
    from .device_buffers import require_array
    if not batch.differential_transpose:
        raise ValueError('prepare differential batches with transpose=True before physical transpose')
    if not isinstance(loads,dict) or any(k not in batch.results for k in loads):
        raise ValueError('loads must be a dictionary of available differential result names')
    ev=batch.evaluator;o=batch.owner;n=batch.query_count;c=o.components;api=batch.transpose_api
    require_array(volumes,(n,),ev.api.real,ev.device,'volumes')
    require_array(out,o.coefficients.shape,ev.api.real,ev.device,'coefficient loads')
    values=api.Loads();shapes=dict(interpolation=(n,c),gradient=(n,c,2),hessian=(n,c,2,2),laplacian=(n,c),divergence=(n,),curl=(n,))
    for key,shape in shapes.items():
        if key in loads:
            value=loads[key];expected=batch.results[key]
            require_array(value,expected.shape,expected.dtype,ev.device,key+' loads')
            if key=='hessian':value=value.reshape((n,c)).view(ev.api.real)
            else:value=value.reshape(shape)
        else:value=batch.empty_loads.reshape((0,)+shape[1:])
        setattr(values,key,value)
    from .device_buffers import reject_output_overlap
    reject_output_overlap(out,(batch,ev,o,o.field,ev.plan,batch.neighbors,ev.geometry,ev.device_search),(volumes,*loads.values()))
    return values


def launch_combined(batch,loads,volumes,out):
    grouped=getattr(getattr(batch,'combined_api',None),'grouped',False)
    if grouped and not batch.evaluator.device.is_cuda:
        raise NotImplementedError('grouped COO supports CUDA only')
    values=transpose_inputs(batch,loads,volumes,out)
    # Forward outputs are written by this action. Reject overlap before any
    # work, rather than consuming loads that the action subsequently replaces.
    from .device_buffers import reject_output_overlap
    for value in batch.results.values():reject_output_overlap(value,(),(volumes,*loads.values(),out))
    ev=batch.evaluator;o=batch.owner;api=batch.transpose_api
    batch.refresh_status()
    if batch.query_count:wp.launch(api.guard,batch.query_count,inputs=[values,volumes,batch.status],device=ev.device)
    if batch.combined_api.atomic:out.zero_()
    if batch.work.shape[0]:
        block=getattr(batch.combined_api,'block',256);workers=batch.work.shape[0]
        if grouped:workers=max(block,(workers//block)*block)
        wp.launch(batch.combined_api.combined,workers,inputs=[batch.q,batch.h,ev.facets,ev.starts,batch.pq,batch.pe,batch.shifts,ev.plan,ev.scales,
            batch.work,batch.moments,o.origins,o.coefficients,batch.reverse,batch.reverse_offsets,values,volumes,batch.pairs,out,batch.status],device=ev.device,block_dim=block)
    else:out.zero_()
    if batch.combined_api.atomic and out.size:
        wp.launch(batch.combined_api.finite,out.shape,inputs=[out,batch.status],device=ev.device)
    if batch.query_count:
        wp.launch(batch.jet_api.assemble,batch.query_count,inputs=[batch.pairs,batch.offsets,batch.status,batch.values,batch.gradient,
            batch.hessian,batch.laplacian,batch.divergence,batch.curl],device=ev.device)
    batch.output_contract.run(batch.status)
    if out.size:wp.launch(api.gate,out.shape,inputs=[out,batch.status],device=ev.device)
    wp.copy(batch.transpose_status,batch.status)
    batch.launched=True;batch.transpose_launched=True
    return batch.results


def transpose_into(batch,loads,volumes,out):
    values=transpose_inputs(batch,loads,volumes,out)
    if not batch.launched:raise RuntimeError('launch the differential batch before its physical transpose')
    ev=batch.evaluator;o=batch.owner;n=batch.query_count;api=batch.transpose_api
    batch.refresh_status();wp.copy(batch.transpose_status,batch.status)
    from ._device_lifetime import validate
    wp.launch(validate,1,inputs=[batch.query_generation,batch.result_query_generation,batch.result_status,batch.transpose_status],device=ev.device)
    if n:wp.launch(api.guard,n,inputs=[values,volumes,batch.transpose_status],device=ev.device)
    if batch.work.shape[0]:
        wp.launch(api.transpose,batch.work.shape[0],inputs=[batch.q,batch.h,ev.facets,ev.starts,batch.pq,batch.pe,batch.shifts,ev.plan,ev.scales,
            batch.work,batch.moments,o.origins,o.terms,o.factors,o.term_offsets,batch.reverse,batch.reverse_offsets,values,volumes,out,batch.transpose_residual,batch.transpose_status],device=ev.device)
    else:out.zero_()
    if out.size:wp.launch(api.gate,out.shape,inputs=[out,batch.transpose_status],device=ev.device)
    batch.transpose_launched=True
    return out
