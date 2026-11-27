"""Bench-only storage controls; never imported by canonical execution.

Keep the current edge integration, normalizations, compensated load-first fold,
translation and grouped COO assembly. Reconstruct the finite output sums twice:
once for physical loads, once for one forward derivative family at a time.
The earlier stream/local/shared controls differ in that interaction helper and
remain joint-only. Channel mirrors the adopted three-method layout; retained
restores the original full-moment layout for matched controls.
"""
import hashlib
import importlib.util
import inspect
import sys
from functools import lru_cache
from pathlib import Path
import warp as wp


def local_translation(degree):
    """Compact local-vector version of the existing finite translation loops."""
    return '''    @wp.func
    def translate_local(v:local_values,delta:vec):
        for axis in range(2):
            order=int(wp.static(degree))
            while order>=0:
                b=order
                while b>=0:
                    a=order-b;target=order*(order+1)//2+b
                    n=a
                    if axis==1:n=b
                    total=real(0.0);correction=real(0.0)
                    k=int(0);choose=int(1)
                    while k<=n:
                        x=k;y=b
                        if axis==1:x=a;y=k
                        source=(x+y)*(x+y+1)//2+y
                        term=real(choose)*v[source]*power(delta[axis],n-k)
                        new=total+term
                        if wp.abs(total)>=wp.abs(term):correction=correction+((total-new)+term)
                        else:correction=correction+((term-new)+total)
                        total=new
                        choose=choose*(n-k)//(k+1);k=k+1
                    v[target]=total+correction
                    b=b-1
                order=order-1
        return v

'''


def helper_source(mode,degree):
    from warpSPHBoundaries.fluxbridge import _device_differential as current
    prelude='''@lru_cache(None)
def joint_interaction_function(precision,components,jets,vector,degree,folded):
    api=triangle_functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    element,output,power=api.element,api.output,api.power
    edge_interaction=api.edge_row
    translate=translation_function(precision,degree)
    transpose_api=transpose_kernels(precision,components,jets,vector,degree)
    Loads,load=transpose_api.Loads,transpose_api.load
    jet_values=wp.types.matrix(shape=(jets,components),dtype=real)
    component_values=wp.types.vector(length=components,dtype=real)
    local_values=wp.types.vector(length=(degree+1)*(degree+2)//2,dtype=real)

'''
    if mode=='local':prelude+=local_translation(degree)
    if mode=='shared':
        prelude+='''    scalar='float' if precision=='float32' else 'double'
    count=(degree+1)*(degree+2)//2;block=32 if degree==9 else 256
    shared_source=f"""
#if defined(__CUDA_ARCH__)
    __shared__ {scalar} values[{count}][{block}];
    wp::array_t<{scalar}> view(&values[0][threadIdx.x],1,{count});
    view.strides[0]={count}*{block}*sizeof({scalar});
    view.strides[1]={block}*sizeof({scalar});
    return view;
#else
    return wp::array_t<{scalar}>();
#endif
"""
    @wp.func_native(shared_source)
    def shared_values()->wp.array2d(dtype=real): ...

'''
    original=inspect.getsource(current.joint_interaction_function.__wrapped__)
    start=original.index('    @wp.func\n    def prepare(')
    signature=original[start:original.index('        qi=pq[row]',start)]
    code='''        qi=pq[row];e=pe[row];count=coefficients.shape[1]
        edge_interaction(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,worker)
        delta=queries[qi]-shifts[row]-origins[e]
        ell=jet_values(real(0.0))
        for j in range(wp.static(jets)):
            for c in range(wp.static(components)):ell[j,c]=load(loads,qi,c,j)
        for a in range(count):
            total=component_values(real(0.0));residual=component_values(real(0.0))
            for j in range(wp.static(jets)):
                col=j*count+a
                moment=output(plan,work,worker,col)*power(supports[qi],scales[col])
                for c in range(wp.static(components)):
                    term=moment*ell[j,c];new=total[c]+term
                    if wp.abs(total[c])>=wp.abs(term):residual[c]=residual[c]+((total[c]-new)+term)
                    else:residual[c]=residual[c]+((term-new)+total[c])
                    total[c]=new
            for c in range(wp.static(components)):moments[worker,c*count+a]=total[c]+residual[c]
        for j in range(wp.static(jets)):
'''
    if mode=='stream':
        code+='''            for a in range(count):
                col=j*count+a
                moments[worker,wp.static(components)*count+a]=output(plan,work,worker,col)*power(supports[qi],scales[col])
            translate(moments,worker,wp.static(components)*count,count,delta)
            values=component_values(real(0.0));corrections=component_values(real(0.0))
            for a in range(count):
                weight=moments[worker,wp.static(components)*count+a]
'''
    elif mode=='local':
        code+='''            v=local_values(real(0.0))
            for a in range(count):
                col=j*count+a
                v[a]=output(plan,work,worker,col)*power(supports[qi],scales[col])
            v=translate_local(v,delta)
            values=component_values(real(0.0));corrections=component_values(real(0.0))
            for a in range(count):
                weight=v[a]
'''
    elif mode=='shared':
        code+='''            v=shared_values()
            for a in range(count):
                col=j*count+a
                v[0,a]=output(plan,work,worker,col)*power(supports[qi],scales[col])
            translate(v,0,0,count,delta)
            values=component_values(real(0.0));corrections=component_values(real(0.0))
            for a in range(count):
                weight=v[0,a]
'''
    else:raise ValueError(mode)
    contraction='''                for c in range(wp.static(components)):
                    term=coefficients[e,a,c]*weight;new=values[c]+term
                    if wp.abs(values[c])>=wp.abs(term):corrections[c]=corrections[c]+((values[c]-new)+term)
                    else:corrections[c]=corrections[c]+((term-new)+values[c])
                    values[c]=new
'''
    code+=contraction
    code+='''            for c in range(wp.static(components)):pairs[row,j*wp.static(components)+c]=values[c]+corrections[c]
        # Edge accumulators are now dead. Transfer the two live load channels
        # into their old assembly locations; translate with the unchanged code.
        for c in range(wp.static(components)):
            for a in range(count):work[worker,c*count+a]=moments[worker,c*count+a]
            translate(work,worker,c*count,count,delta)
    return prepare


'''
    return prelude+signature+code


@lru_cache(None)
def control(mode,degree,directory):
    from warpSPHBoundaries.fluxbridge import _device_differential as current
    source=Path(current.__file__).read_text()
    start=source.index('@lru_cache(None)\ndef joint_interaction_function(')
    end=source.index('@lru_cache(None)\ndef combined_kernels(',start)
    source=source[:start]+helper_source(mode,degree)+source[end:]
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'_moment_{mode}_p{degree}.py';path.write_text(source)
    name=f'warpSPHBoundaries.fluxbridge._moment_{mode}_p{degree}'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module,dict(path=str(path.resolve()),sha256=hashlib.sha256(source.encode()).hexdigest())


def configure(batch,mode,directory,workers=None):
    """Prepare explicit controls outside measured actions; channel/retained support all methods.

    Fixed worker count isolates storage/layout effects from concurrency. An
    explicit worker multiplier is separately recorded by the benchmark.
    """
    o=batch.owner;ev=batch.evaluator
    if not (ev.device.is_cuda and o.components==2 and len(o.derivatives)==6):
        raise NotImplementedError('moment lifetime experiment supports CUDA vector six-quantity joint actions')
    if mode=='baseline':return dict(mode=mode,workers=batch.work.shape[0])
    if mode in ('channel','retained'):
        from warpSPHBoundaries.fluxbridge import _device_differential as old
        from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels
        if mode=='retained':
            size=wp.types.type_size_in_bytes(ev.api.real)
            rows=min(batch.count,max(1,old.workspace_budget(ev.device)//((ev.width+6*len(o.alphas))*size)),ev.device.sm_count*512) if workers is None else workers
            columns=6*len(o.alphas)
            ns=old.grouped_kernels(ev.precision,2,6,True,32 if o.field.degree==9 else 256,o.field.degree)
            batch.jet_api=old.kernels(ev.precision,2,6,True)
            batch.transpose_api=old.transpose_kernels(ev.precision,2,6,True,o.field.degree)
        else:
            rows=batch.work.shape[0] if workers is None else workers;columns=2*len(o.alphas)
            ns=kernels(ev.precision,o.field.degree,32 if o.field.degree==9 else 256)
            batch.jet_api=ns;batch.transpose_api=ns
        batch.work_storage=wp.empty((ev.width,rows),dtype=ev.api.real,device=ev.device);batch.work=batch.work_storage.transpose()
        batch.moments_storage=wp.empty((columns,rows),dtype=ev.api.real,device=ev.device);batch.moments=batch.moments_storage.transpose()
        batch.combined_api=ns
        source=Path(__import__(ns.combined.func.__module__,fromlist=['x']).__file__)
        return dict(mode=mode,workers=rows,work_columns=ev.width,moment_columns=columns,source=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    module,receipt=control(mode,o.field.degree,str(Path(directory).resolve()))
    rows=batch.work.shape[0] if workers is None else workers
    if rows!=batch.work.shape[0]:
        batch.work_storage=wp.empty((ev.width,rows),dtype=ev.api.real,device=ev.device)
        batch.work=batch.work_storage.transpose()
    columns=(3 if mode=='stream' else 2)*len(o.alphas)
    batch.moments_storage=wp.empty((columns,rows),dtype=ev.api.real,device=ev.device)
    batch.moments=batch.moments_storage.transpose()
    # Warp struct identities must match the generated factory's signatures.
    batch.transpose_api=module.transpose_kernels(ev.precision,2,6,True,o.field.degree)
    batch.combined_api=module.grouped_kernels(ev.precision,2,6,True,block=32 if o.field.degree==9 else 256,degree=o.field.degree)
    return dict(mode=mode,workers=rows,work_columns=ev.width,moment_columns=columns,source=receipt,
                note='Joint-only benchmark control; standalone forward/transpose must not use these resized buffers.')
