"""Physical reconstruction-transpose loads, with caller-owned output/status.

The caller supplies the very same linear reconstruction used for its velocity
gradient. This helper only composes its device transpose with the base force.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .device_buffers import require_array,array_span

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision):
    real=getattr(wp,precision)

    @wp.kernel(module='unique',enable_backward=False)
    def inputs(force:wp.array2d(dtype=real),load:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]!=0:return
        valid=bool(True)
        for j in range(force.shape[1]):
            valid=valid and wp.isfinite(force[i,j])
            for k in range(force.shape[1]):valid=valid and wp.isfinite(load[i,j,k])
        if not valid:wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def result(force:wp.array2d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        if status[0]==0:
            for j in range(force.shape[1]):
                if not wp.isfinite(out[i,j]) or not wp.isfinite(force[i,j]+out[i,j]):
                    wp.atomic_max(status,0,6)

    @wp.kernel(module='unique',enable_backward=False)
    def assemble(force:wp.array2d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        for j in range(force.shape[1]):
            if status[0]==0:out[i,j]=force[i,j]+out[i,j]
            else:out[i,j]=real(wp.nan)

    return SimpleNamespace(inputs=inputs,result=result,assemble=assemble)


def pullback_into(batch,transpose_action,out,status):
    if not hasattr(batch,'gradient_load'):
        raise ValueError('an affine material batch with a gradient load is required')
    ev=batch.batch.evaluator;n=batch.batch.query_count
    require_array(out,batch.force.shape,ev.api.real,ev.device,'particle force output')
    require_array(status,(1,),int,ev.device,'reconstruction status')
    if not callable(transpose_action):raise ValueError('a resident reconstruction transpose callable is required')
    if not batch.action_launched:raise RuntimeError('apply the affine material batch before its reconstruction transpose')
    # Preserve every retained batch result and workspace. Span checks use only
    # pointer/shape/stride metadata, including views; never inspect physical data.
    owners=(batch,batch.batch,batch.material,getattr(batch.material,'field',None),
            getattr(batch.batch,'owner',None),ev,ev.plan,ev.geometry,ev.device_search,
            getattr(batch.batch,'neighbors',None))
    protected=[]
    for owner in owners:
        if owner is not None:
            names=owner._cls.vars if hasattr(owner,'_cls') else vars(owner)
            protected.extend(getattr(owner,name) for name in names if isinstance(getattr(owner,name),wp.array))
    if hasattr(batch,'retained_arrays'):protected.extend(batch.retained_arrays())
    else:protected.extend(batch.energy_reduction.levels)
    def overlap(a,b):return a[0]<b[1] and b[0]<a[1]
    outputs=(array_span(out),array_span(status))
    if overlap(*outputs) or any(overlap(o,array_span(a)) for o in outputs for a in protected):
        raise ValueError('reconstruction output/status must not overlap retained batch arrays or each other')
    api=kernels(ev.precision)
    batch.refresh_action_status(status)
    if n:
        wp.launch(api.inputs,n,inputs=[batch.force,batch.gradient_load,status],device=ev.device)
        # Callback launches device work and must overwrite every output. It may
        # record its own failures in status, but must never clear upstream errors.
        transpose_action(batch.gradient_load,out,status)
        wp.launch(api.result,n,inputs=[batch.force,out,status],device=ev.device)
        wp.launch(api.assemble,n,inputs=[batch.force,out,status],device=ev.device)
    return out
