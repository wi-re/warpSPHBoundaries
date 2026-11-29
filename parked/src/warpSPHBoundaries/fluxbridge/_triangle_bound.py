"""Caller-owned raw actions on canonical shared adjacency."""
import warp as wp
from .evaluate import Batch
from .device_buffers import require_array,reject_output_overlap
from ._triangle_direct import first_moment_optimization_level,groups,kernels
from ._triangle_local import kernels as local_kernels


class BoundBatch(Batch):
    def __init__(self,evaluator,neighbors):
        if not neighbors._built:raise ValueError('bind current built device adjacency')
        super().__init__(evaluator,neighbors,value_columns=0)
        self.last_status=None
        self.local=local_kernels(evaluator.precision,{'w2':4,'w4':6,'w6':8}.get(evaluator.kernel,4))
    def _begin(self,inputs,outputs,status):
        ev=self.evaluator;real=ev.api.real
        require_array(status,(1,),int,ev.device,'status')
        for out in (*outputs,status):reject_output_overlap(out,(ev,ev.geometry,self.neighbors,ev.device_search),tuple(inputs)+tuple(a for a in (*outputs,status) if a is not out))
        self.refresh_status();wp.copy(status,self.status)
        from ._triangle_local import validate_batch
        validate_batch(self,status)
        for a in inputs:
            if a.dtype==real and a.size:wp.launch(self.local.finite,a.size,inputs=[a.flatten(),status,False,False],device=ev.device)
        self.last_status=status
    def _finish(self,outputs,status):
        ev=self.evaluator
        for out in outputs:
            if out.size:wp.launch(self.local.result_finite,out.size,inputs=[out.flatten(),status],device=ev.device)
        for out in outputs:
            if out.size:wp.launch(self.local.gate,out.size,inputs=[out.flatten(),status],device=ev.device)
    def launch(self,*,out,status):
        ev=self.evaluator
        require_array(out,(self.query_count,len(ev.requests)),ev.api.real,ev.device,'requested integrals')
        self._begin((),(out,),status)
        if ev.is_discs:
            from ._disc_evaluate import launch
            launch(self,out,status)
            self._finish((out,),status)
            return out
        if self.local_powered_raw:
            self._launch_local_powered(out,status)
            self._finish((out,),status)
            return out
        for kind,entries in groups(ev.requests,not ev.device.is_cuda):
            if self.query_count:
                optimization_level=first_moment_optimization_level(ev,kind)
                stage=kernels(ev.precision,ev.kernel,kind,entries,optimization_level).query
                wp.launch(stage,self.query_count,inputs=[ev.geometry.elements,self.q,self.h,self.offsets,self.pe,self.shifts,status,out],device=ev.device)
        self._finish((out,),status);return out
    def check(self):
        super().check()
        if self.last_status is not None:
            code=int(self.last_status.numpy()[0])
            if self.evaluator.is_discs and code:
                from ._disc_evaluate import disc_status_error
                message=disc_status_error(code)
                if message:raise ValueError(message)
            if code:raise ValueError('invalid direct action inputs or result')
        return self
