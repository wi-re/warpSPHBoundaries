"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Host preparation and thin batches around the shared analytic device function."""
import numpy as np
import warp as wp
from functools import lru_cache
from .geometry import adjacency, queries_and_supports
from .plan import AnalyticPlan
from .wp_func import functions
from .domain import DomainPolicy
from .contract import Request

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@lru_cache(None)
def update_function(precision):
    api=functions(precision)
    real,vec,power=api.real,api.vec,api.power
    tiny=1e-2 if precision=="float32" else 1e-4

    @wp.kernel
    def update(source: wp.array(dtype=vec),supports: wp.array(dtype=real),
               spans: wp.array(dtype=real),scales: wp.array(dtype=int),
               q: wp.array(dtype=vec),h: wp.array(dtype=real),status: wp.array(dtype=int)):
        i=wp.tid()
        radius=supports[i]
        x=source[i]
        valid=wp.isfinite(radius) and radius>real(0.0)
        for j in range(3):valid=valid and wp.isfinite(x[j])
        valid=valid and x[2]==real(0.0)
        if valid:
            for e in range(spans.shape[0]):valid=valid and spans[e]/radius>=real(tiny)
            for k in range(scales.shape[0]):
                scale=power(radius,scales[k])
                intermediate=power(radius,wp.abs(scales[k]))
                valid=valid and wp.isfinite(scale) and scale>real(0.0) and wp.isfinite(intermediate) and intermediate>real(0.0)
        q[i]=x
        h[i]=radius
        if not valid:
            h[i]=real(-1.0)
            wp.atomic_max(status,0,4)
    return update


class Evaluator(DomainPolicy):
    def __init__(self,geometry,requests,*,kernel="w2",precision="float64",device="cpu",compact=False,search="host"):
        if search not in ("host","device"):
            raise ValueError("search must be host or device")
        requests=tuple(requests)
        if any(isinstance(r,Request) and r.profile=="kernel_power5" for r in requests):
            raise NotImplementedError(
                "kernel_power5 runtime withdrawn: the iterative evaluator and "
                "expanded endpoint formulas failed the accuracy/performance contract")
        self.geometry=geometry
        self.device=wp.get_device(device)
        self.search=search
        self.device_search=None
        if search=="device":
            from .device_search import DeviceSearch
            self.device_search=DeviceSearch(geometry,device=self.device)
        self.precision=precision
        self.method="analytic"
        self.accuracy_status=("experimental: raw fp32 W4/W6 or higher weighted derivatives miss the 1e-5 fixture gate"
                              if precision=="float32" and (kernel in ("w4","w6") or any(sum(r.alpha)>2 for r in requests)) else
                              "finite baseline fixtures only; no universal error bound")
        self.coordinate_origin=(geometry.facets[0,0].copy() if len(geometry.facets) else np.zeros(3))
        self.api=functions(precision)
        self.host_plan=AnalyticPlan(geometry.dimension,requests,kernel,geometry.measure,compact=compact)
        self.triangles=(geometry.dimension==2 and geometry.measure=="volume" and
                        all(len(v)==3 for v in geometry.elements))
        if not self.triangles and any(r.profile!="kernel" for r in requests):
            raise ValueError("extra analytic profiles are currently implemented for triangle area meshes only")
        if self.triangles:
            self.accuracy_status="experimental: frozen triangle jets pass; thin/rotated FP32 P3 material conditioning remains unqualified"
        if self.triangles:
            from .triangle_plan import compile_plan
            from .triangle_func import functions as triangle_functions
            self.api=triangle_functions(precision)
            self.host_plan,arrays=compile_plan(requests,kernel,bool(compact))
        else:
            arrays=self.host_plan.arrays()
        api=self.api
        self.plan=api.Plan()
        names=arrays.keys() if self.triangles else ("f","dep","fr","b","br","v","vr","offsets")
        for name in names:
            value=arrays[name]
            setattr(self.plan,name,wp.array(value,dtype=int if value.dtype==np.int32 else api.real,device=self.device))
        if not self.triangles:
            terms=arrays["terms"]
            self.plan.term_kind=wp.array(terms[:,0].astype(np.int32),dtype=int,device=self.device)
            self.plan.term_index=wp.array(terms[:,1].astype(np.int32),dtype=int,device=self.device)
            coefficients=terms[:,2]
            self.plan.term_value=wp.array(coefficients,dtype=api.coefficient_dtype,device=self.device)
            self.plan.dimension=geometry.dimension
            self.plan.compact=int(compact)
            self.plan.surface=int(geometry.measure=="surface")
        self.element_origins=np.array([np.pad(v[0],(0,3-geometry.dimension)) for v in geometry.elements]).reshape(-1,3)
        local_facets=geometry.facets-self.coordinate_origin
        if api.local_geometry:
            owners=np.repeat(np.arange(len(geometry.elements)),np.diff(geometry.starts))
            local_facets=geometry.facets-self.element_origins[owners,None,:]
        if precision.startswith("float32"):
            with np.errstate(over="ignore",under="ignore"):
                representable=np.isfinite(local_facets.astype(np.float32)).all()
            if not representable:
                raise ValueError("geometry exceeds finite fp32 storage range")
        if self.triangles:
            selected=local_facets.astype(np.float32 if precision=="float32" else np.float64)
            for first,last in zip(geometry.starts[:-1],geometry.starts[1:]):
                a=selected[first,0];b=selected[first,1];c=selected[first+1,1]
                u=b-a;v=c-a
                if u[0]*v[1]-u[1]*v[0]<=0:
                    raise ValueError("triangle loses nondegeneracy in the selected precision frame")
        self.facets=wp.array(local_facets,dtype=api.vec,device=self.device)
        self.starts=wp.array(geometry.starts,dtype=int,device=self.device)
        # Surface uses a 3D-normalized kernel against a 2D measure.
        shift=-1 if geometry.measure=="surface" else 0
        self.scales=wp.array([r.scale+shift for r in self.host_plan.requests],dtype=int,device=self.device)
        self.width=3*self.host_plan.width+1 if self.triangles else len(arrays['f'])+len(arrays['b'])+len(arrays['v'])
        if api.output_cache:
            self.width+=getattr(api,"cache_columns",1)*len(self.host_plan.requests)
        plan_names=arrays.keys() if self.triangles else ("f","dep","fr","b","br","v","vr","offsets","term_kind","term_index","term_value")
        self.static_bytes=sum(getattr(self.plan,name).capacity for name in plan_names)+self.facets.capacity+self.starts.capacity+self.scales.capacity

    def _neighbors(self,q,h,*,exhaustive=False,periods=None):
        if self.device_search is not None and not exhaustive:
            return self.device_search.prepare(q,h,periods=periods)
        return adjacency(self.geometry,q,h,exhaustive=exhaustive,periods=periods)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        q,h=queries_and_supports(self.geometry,queries,supports)
        self._check_storage(q,h)
        if neighbors is None:
            neighbors=self._neighbors(q,h,exhaustive=exhaustive,periods=periods)
        neighbors.validate(self.geometry,q,h)
        if periods is not None and tuple(periods)!=neighbors.periodic:
            raise ValueError("adjacency periodicity does not match the request")
        self._check_domain(q,h,neighbors)
        return Batch(self,q,h,neighbors)

    def evaluate(self,queries,supports,**kwargs):
        batch=self.prepare(queries,supports,**kwargs)
        batch.launch()
        return batch.numpy()

    def _device_inputs(self,local_queries,supports,pair_capacity):
        if not self.triangles:
            raise ValueError("selected-dtype device preparation currently supports triangle area meshes only")
        if not isinstance(local_queries,wp.array) or local_queries.ndim!=1 or local_queries.dtype!=self.api.vec or local_queries.device!=self.device:
            raise ValueError("local queries must be selected-dtype three-component Warp vectors on the evaluator device")
        n=local_queries.shape[0]
        if not isinstance(pair_capacity,(int,np.integer)) or pair_capacity<0:
            raise ValueError("pair_capacity must be a nonnegative integer")
        required=n*len(self.geometry.elements)
        if required>pair_capacity:
            raise OverflowError(f"complete triangle candidates need {required} pairs; capacity is {pair_capacity}")
        # Static candidate envelope, independent of live device input. There is
        # no FP64 query conversion, BVH traversal or host input readback here.
        q=np.broadcast_to(self.coordinate_origin[:2],(n,2)).copy()
        h=np.ones(n)
        neighbors=adjacency(self.geometry,q,h,exhaustive=True)
        limit=1e4 if self.precision=="float32" else 1e8
        if np.any(self.geometry.condition>limit):
            raise ValueError("ill-conditioned geometry: use the arbitrary-precision reference")
        return q,h,neighbors

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        """Prepare bounded complete candidates directly from selected-dtype arrays.

        Local vectors use coordinate_origin and z=0. Pair capacity must cover
        query_count*element_count. Whole-element support classification happens
        in selected precision during each launch. check() is explicit; update
        and launch never read input arrays back to the host. This path trades
        bounded all-element storage for avoiding the existing wider BVH search.
        """
        q,h,neighbors=self._device_inputs(local_queries,supports,pair_capacity)
        return Batch(self,q,h,neighbors).update_device(local_queries,supports)

    def iter_evaluate(self,queries,supports,**options):
        """Explicit bounded chunks; yields independent NumPy EvaluationChunks."""
        from .streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from .streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)


class Batch:
    """Owns allocations. launch() reuses buffers and is graph-capture compatible.

    Geometry, adjacency, plan and material snapshots are frozen. Changes require
    a new batch. Kernels have no per-query host dispatch and no float atomics.
    """
    def __init__(self,evaluator,queries,supports,neighbors,columns=None):
        self.evaluator=evaluator
        self.neighbors=neighbors
        self.queries=queries.copy()
        self.supports=supports.copy()
        api=evaluator.api
        self.count=len(neighbors.query)
        self.columns=len(evaluator.host_plan.requests) if columns is None else columns
        self.is_field_batch=columns is not None
        pad=lambda a: np.pad(a,((0,0),(0,3-a.shape[1])))
        self.q=wp.array(pad(queries)-evaluator.coordinate_origin,dtype=api.vec,device=evaluator.device)
        self.evaluation_queries=self.q
        if api.local_geometry:
            relative=pad(queries[neighbors.query])-pad(neighbors.shift)-evaluator.element_origins[neighbors.element]
            self.evaluation_queries=wp.array(relative,dtype=api.vec,device=evaluator.device)
        self.h=wp.array(supports,dtype=api.real,device=evaluator.device)
        self.pq=wp.array(neighbors.query,dtype=int,device=evaluator.device)
        self.pe=wp.array(neighbors.element,dtype=int,device=evaluator.device)
        self.shifts=wp.array(pad(neighbors.shift),dtype=api.vec,device=evaluator.device)
        self.work=wp.empty((self.count,evaluator.width),dtype=api.work_dtype,device=evaluator.device)
        self.pairs=wp.empty((self.count,self.columns),dtype=api.real,device=evaluator.device)
        self.values=wp.zeros((len(queries),self.columns),dtype=api.real,device=evaluator.device)
        self.offsets=wp.array(neighbors.offsets,dtype=int,device=evaluator.device)
        self.status=wp.zeros(1,dtype=int,device=evaluator.device)
        spans=np.ptp(evaluator.geometry.bounds,axis=1).max(axis=1) if len(evaluator.geometry.elements) else []
        self.spans=wp.array(spans,dtype=api.real,device=evaluator.device)
        ne=len(evaluator.geometry.elements)
        self.complete_candidates=(evaluator.triangles and not any(neighbors.periodic) and
            self.count==len(queries)*ne and np.array_equal(neighbors.element,np.tile(np.arange(ne),len(queries))))
        real=api.real
        @wp.kernel
        def reduce(offsets: wp.array(dtype=int),pairs: wp.array2d(dtype=real),out: wp.array2d(dtype=real)):
            i,j=wp.tid()
            total=real(0.0)
            residual=real(0.0)
            for k in range(offsets[i],offsets[i+1]):
                term=pairs[k,j]-residual
                new=total+term
                residual=(new-total)-term
                total=new
            out[i,j]=total
        self.reduce=reduce
        self.integration_plan=evaluator.plan

    @property
    def bytes(self):
        arrays=(self.work,self.pairs,self.values,self.q,self.h,self.pq,self.pe,self.shifts,self.offsets,self.status,self.spans)
        return sum(a.capacity for a in arrays)+(self.evaluation_queries.capacity if self.evaluation_queries is not self.q else 0)

    def launch(self):
        ev=self.evaluator
        if self.count and self.columns:
            wp.launch(ev.api.batch,self.count,inputs=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,self.integration_plan,ev.scales,self.work,self.pairs],device=ev.device)
        if len(self.queries) and self.columns:
            wp.launch(self.reduce,self.values.shape,inputs=[self.offsets,self.pairs,self.values],device=ev.device)
        return self.values

    def update_device(self,local_queries,supports):
        """Allocation-free selected-dtype updates for complete nonperiodic triangles.

        Query vectors have three components (z=0), in the evaluator's immutable
        coordinate_origin frame. All elements must already be candidates for
        every query; use prepare(..., exhaustive=True) to establish that lifetime.
        This bounded all-element set needs no changing search or host dispatch.
        Geometry/coefficient layout changes require recompilation. Periodic and
        culled moving candidate sets are explicitly unsupported here.
        """
        if not self.complete_candidates:
            raise ValueError("device updates require complete nonperiodic triangle candidates; reprepare exhaustive=True")
        ev=self.evaluator
        for array,shape,dtype in ((local_queries,self.q.shape,ev.api.vec),(supports,self.h.shape,ev.api.real)):
            if not isinstance(array,wp.array) or array.shape!=shape or array.dtype!=dtype or array.device!=ev.device or not array.is_contiguous:
                raise ValueError("update arrays must match batch shape, precision and device")
        self.status.zero_()
        if len(self.queries):
            wp.launch(update_function(ev.precision),len(self.queries),inputs=[local_queries,supports,self.spans,ev.scales,self.q,self.h,self.status],device=ev.device)
        if hasattr(self,"launched"):self.launched=False
        return self

    def check(self):
        """Explicit synchronizing device-update diagnostic, outside hot actions."""
        if int(self.status.numpy()[0]):
            raise ValueError("invalid device query/support or tiny element/support scaling outside the precision domain")
        return self

    def numpy(self):
        return self.values.numpy()
