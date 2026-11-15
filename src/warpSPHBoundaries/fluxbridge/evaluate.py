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
from .device_buffers import require_array, dense_capacity, dense_pairs, dense_offsets

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@wp.kernel(enable_backward=False)
def _join_status(source: wp.array(dtype=int),status: wp.array(dtype=int)):
    if source[0]!=0:wp.atomic_max(status,0,source[0])


@lru_cache(None)
def update_function(precision):
    api=functions(precision)
    real,vec,power=api.real,api.vec,api.power
    tiny=1e-2 if precision=="float32" else 1e-4

    @wp.kernel
    def update(source: wp.array(dtype=vec),supports: wp.array(dtype=real),
               minimum_span: wp.array(dtype=real),scales: wp.array(dtype=int),
               geometry_status: wp.array(dtype=int),q: wp.array(dtype=vec),h: wp.array(dtype=real),status: wp.array(dtype=int)):
        i=wp.tid()
        radius=supports[i]
        x=source[i]
        valid=wp.isfinite(radius) and radius>real(0.0)
        for j in range(3):valid=valid and wp.isfinite(x[j])
        valid=valid and x[2]==real(0.0) and geometry_status[0]==0
        if valid:
            valid=minimum_span[0]/radius>=real(tiny)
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


@lru_cache(None)
def geometry_guard_function(precision):
    api=functions(precision)
    real,vec=api.real,api.vec
    limit=1e4 if precision=="float32" else 1e8

    @wp.kernel(enable_backward=False)
    def guard(facets: wp.array2d(dtype=vec),starts: wp.array(dtype=int),pivots: wp.array(dtype=int),
              spans: wp.array(dtype=real),minimum_span: wp.array(dtype=real),status: wp.array(dtype=int)):
        e=wp.tid()
        first=starts[e]
        a=facets[first,0]; b=facets[first,1]; c=facets[first+1,1]
        span=wp.max(wp.max(a[0],wp.max(b[0],c[0]))-wp.min(a[0],wp.min(b[0],c[0])),
                    wp.max(a[1],wp.max(b[1],c[1]))-wp.min(a[1],wp.min(b[1],c[1])))
        spans[e]=span
        wp.atomic_min(minimum_span,0,span)
        pivot=facets[first+pivots[e],0]
        u=facets[first+(pivots[e]+1)%3,0]-pivot
        v=facets[first+(pivots[e]+2)%3,0]-pivot
        scale=wp.max(wp.max(wp.abs(u[0]),wp.abs(u[1])),wp.max(wp.abs(v[0]),wp.abs(v[1])))
        valid=wp.isfinite(scale) and scale>real(0.0) and wp.isfinite(span)
        if valid:
            u=u/scale; v=v/scale
            aa=wp.dot(u,u); bb=wp.dot(u,v); cc=wp.dot(v,v)
            # sigma_max^2 / |det| equals the spectral condition number.
            # Normalization avoids overflow; use the determinant instead of
            # subtracting eigenvalues to obtain the smaller singular value.
            determinant=wp.abs(u[0]*v[1]-u[1]*v[0])
            largest=(aa+cc+wp.sqrt((aa-cc)*(aa-cc)+real(4.0)*bb*bb))/real(2.0)
            valid=determinant>real(0.0) and largest<=real(limit)*determinant
        if not valid:wp.atomic_max(status,0,4)
    return guard


class Evaluator(DomainPolicy):
    def __init__(self,geometry,requests,*,kernel="w2",precision="float64",device="cpu",compact=False,search="host"):
        resident_search=getattr(search,'resident',False)
        if not resident_search and search not in ("host","device"):
            raise ValueError("search must be host/device or a prepared device search")
        requests=tuple(requests)
        if any(isinstance(r,Request) and r.profile=="kernel_power5" for r in requests):
            raise NotImplementedError(
                "kernel_power5 runtime withdrawn: the iterative evaluator and "
                "expanded endpoint formulas failed the accuracy/performance contract")
        self.geometry=geometry
        self.device=wp.get_device(device)
        self.device_geometry=getattr(geometry,'device_resident',False)
        if self.device_geometry and (geometry.device!=self.device or geometry.precision!=precision):
            raise ValueError('evaluator dtype/device must match device geometry')
        if self.device_geometry:
            if not resident_search:
                raise ValueError('device geometry requires search=DeviceSearch(..., particle_grid=..., cell_width=..., support_bound=..., cell_capacity=...)')
            if search.geometry is not geometry or search.device!=self.device or search.precision!=precision:
                raise ValueError('prepared search must own the same geometry, dtype and device')
        elif resident_search:
            raise ValueError('prepared particle search requires typed device geometry')
        self.search=search
        self.device_search=None
        if resident_search:
            self.device_search=search
        elif search=="device":
            from .device_search import DeviceSearch
            self.device_search=DeviceSearch(geometry,device=self.device)
        self.precision=precision
        self.method="analytic"
        self.accuracy_status=("experimental: raw fp32 W4/W6 or higher weighted derivatives miss the 1e-5 fixture gate"
                              if precision=="float32" and (kernel in ("w4","w6") or any(sum(r.alpha)>2 for r in requests)) else
                              "finite baseline fixtures only; no universal error bound")
        self.coordinate_origin=((0.,0.,0.) if self.device_geometry else
                                geometry.facets[0,0].copy() if len(geometry.facets) else np.zeros(3))
        self.api=functions(precision)
        self.host_plan=AnalyticPlan(geometry.dimension,requests,kernel,geometry.measure,compact=compact)
        self.triangles=(geometry.dimension==2 and geometry.measure=="volume" and
                        (self.device_geometry or all(len(v)==3 for v in geometry.elements)))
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
            if self.triangles:
                real_names=('data','radii','unique_radii','factors','interior_limit')
                array=wp.array(value,dtype=api.real if name in real_names else int,device=self.device)
                columns={'meta':3,'groups':4,'radius_modes':2,'primitives':4,'terms':2}.get(name)
                if columns is not None:array=array.reshape((len(value),columns))
            else:
                array=wp.array(value,dtype=int if value.dtype==np.int32 else api.real,device=self.device)
            setattr(self.plan,name,array)
        if self.triangles:
            self.plan.compact=0
            self.plan.slots=wp.empty((0,3),dtype=int,device=self.device)
        if not self.triangles:
            terms=arrays["terms"]
            self.plan.term_kind=wp.array(terms[:,0].astype(np.int32),dtype=int,device=self.device)
            self.plan.term_index=wp.array(terms[:,1].astype(np.int32),dtype=int,device=self.device)
            coefficients=terms[:,2]
            self.plan.term_value=wp.array(coefficients,dtype=api.coefficient_dtype,device=self.device)
            self.plan.dimension=geometry.dimension
            self.plan.compact=int(compact)
            self.plan.surface=int(geometry.measure=="surface")
        if self.device_geometry:
            self.element_origins=geometry.origins
            self.facets=geometry.facets;self.starts=geometry.starts
            self.spans=geometry.spans;self.minimum_span=geometry.minimum_span
            self.geometry_status=geometry.status;self.guard_pivots=geometry.guard_pivots
        else:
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
            if self.triangles:
                self.spans=wp.empty(len(geometry.elements),dtype=api.real,device=self.device)
                self.minimum_span=wp.full(1,float('inf'),dtype=api.real,device=self.device)
                self.geometry_status=wp.zeros(1,dtype=int,device=self.device)
                self.guard_pivots=wp.array(geometry.triangle_pivots,dtype=int,device=self.device)
                if len(geometry.elements):
                    wp.launch(geometry_guard_function(precision),len(geometry.elements),
                              inputs=[self.facets,self.starts,self.guard_pivots,self.spans,self.minimum_span,self.geometry_status],device=self.device)
        self.status_source=getattr(self,"geometry_status",None)
        # Surface uses a 3D-normalized kernel against a 2D measure.
        shift=-1 if geometry.measure=="surface" else 0
        self.scales=wp.array([r.scale+shift for r in self.host_plan.requests],dtype=int,device=self.device)
        self.width=3*self.host_plan.width+1 if self.triangles else len(arrays['f'])+len(arrays['b'])+len(arrays['v'])
        if api.output_cache:
            self.width+=getattr(api,"cache_columns",1)*len(self.host_plan.requests)
        plan_names=arrays.keys() if self.triangles else ("f","dep","fr","b","br","v","vr","offsets","term_kind","term_index","term_value")
        self.static_bytes=sum(getattr(self.plan,name).capacity for name in plan_names)+self.facets.capacity+self.starts.capacity+self.scales.capacity
        if self.triangles:
            self.static_bytes+=self.spans.capacity+self.minimum_span.capacity+self.geometry_status.capacity+self.guard_pivots.capacity

    def _neighbors(self,q,h,*,exhaustive=False,periods=None):
        if self.device_search is not None and not exhaustive:
            return self.device_search.prepare(q,h,periods=periods)
        return adjacency(self.geometry,q,h,exhaustive=exhaustive,periods=periods)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        if self.device_geometry:
            raise ValueError('device Geometry requires prepare_device with typed inputs and explicit pair_capacity')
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

    def _device_inputs(self,local_queries,supports,pair_capacity,*,build_reverse=True):
        if not self.triangles:
            raise ValueError("selected-dtype device preparation currently supports triangle area meshes only")
        if not isinstance(local_queries,wp.array) or local_queries.ndim!=1:
            raise ValueError("local queries must be selected-dtype three-component Warp vectors on the evaluator device")
        n=local_queries.shape[0]
        require_array(local_queries,(n,),self.api.vec,self.device,"local queries")
        require_array(supports,(n,),self.api.real,self.device,"supports")
        if self.device_geometry:
            neighbors=self.device_search.workspace(n,pair_capacity,scales=self.scales,status_source=self.geometry_status,build_reverse=build_reverse)
            return local_queries,supports,neighbors
        dense_capacity(n,len(self.geometry.elements),pair_capacity)
        return local_queries,supports,None

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        """Prepare typed inputs with bounded reusable storage.

        Device geometry consumes its prepared particle hash and sparse CSR.
        Host geometry retains the older explicitly dense candidate lifetime.
        Vectors use coordinate_origin and z=0. check() is an explicit diagnostic;
        resident update/launch never read arrays back to the host.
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
    def __init__(self,evaluator,queries,supports,neighbors,columns=None,*,workspace_count=None,value_columns=None,transpose_workspace=False):
        self.evaluator=evaluator
        self.neighbors=neighbors
        api=evaluator.api
        self.sparse=getattr(neighbors,"resident",False)
        self.device_prepared=neighbors is None or self.sparse
        n=queries.shape[0] if self.device_prepared else len(queries)
        ne=len(evaluator.geometry.elements)
        self.query_count=n
        self.count=neighbors.pair_capacity if self.sparse else n*ne if self.device_prepared else len(neighbors.query)
        self.columns=len(evaluator.host_plan.requests) if columns is None else columns
        self.is_field_batch=columns is not None
        if self.sparse:
            self.q=neighbors.positions;self.h=neighbors.supports
            self.queries=self.q;self.supports=self.h
            self.pq=neighbors.query;self.pe=neighbors.element;self.shifts=neighbors.shift
            self.offsets=neighbors.offsets;self.complete_candidates=False
        elif self.device_prepared:
            # Owned snapshots. Never retain live caller arrays or fabricate host
            # query values just to initialize a device batch.
            self.q=wp.empty(n,dtype=api.vec,device=evaluator.device)
            self.h=wp.empty(n,dtype=api.real,device=evaluator.device)
            self.queries=self.q
            self.supports=self.h
            self.pq=wp.empty(self.count,dtype=int,device=evaluator.device)
            self.pe=wp.empty_like(self.pq)
            self.shifts=wp.zeros(self.count,dtype=api.vec,device=evaluator.device)
            self.offsets=wp.empty(n+1,dtype=int,device=evaluator.device)
            if self.count:
                wp.launch(dense_pairs,self.count,inputs=[ne,self.pq,self.pe],device=evaluator.device)
            wp.launch(dense_offsets,n+1,inputs=[ne,self.offsets],device=evaluator.device)
            self.complete_candidates=True
        else:
            self.queries=queries.copy()
            self.supports=supports.copy()
            pad=lambda a: np.pad(a,((0,0),(0,3-a.shape[1])))
            self.q=wp.array(pad(queries)-evaluator.coordinate_origin,dtype=api.vec,device=evaluator.device)
            self.h=wp.array(supports,dtype=api.real,device=evaluator.device)
            self.pq=wp.array(neighbors.query,dtype=int,device=evaluator.device)
            self.pe=wp.array(neighbors.element,dtype=int,device=evaluator.device)
            self.shifts=wp.array(pad(neighbors.shift),dtype=api.vec,device=evaluator.device)
            self.offsets=wp.array(neighbors.offsets,dtype=int,device=evaluator.device)
            self.complete_candidates=(evaluator.triangles and not any(neighbors.periodic) and
                self.count==n*ne and np.array_equal(neighbors.element,np.tile(np.arange(ne),n)))
        self.evaluation_queries=self.q
        if api.local_geometry:
            relative=pad(queries[neighbors.query])-pad(neighbors.shift)-evaluator.element_origins[neighbors.element]
            self.evaluation_queries=wp.array(relative,dtype=api.vec,device=evaluator.device)
        work_shape=(self.count if workspace_count is None else workspace_count,evaluator.width)
        self.work_storage=wp.empty(work_shape[::-1] if transpose_workspace else work_shape,dtype=api.work_dtype,device=evaluator.device)
        self.work=self.work_storage.transpose() if transpose_workspace else self.work_storage
        self.pairs=wp.empty((self.count,self.columns),dtype=api.real,device=evaluator.device)
        self.values=wp.zeros((n,self.columns if value_columns is None else value_columns),dtype=api.real,device=evaluator.device)
        # A material failure must not poison reusable search state. A subsequent
        # valid coefficient update can recover without rebuilding adjacency.
        self.status=(wp.empty(1,dtype=int,device=evaluator.device) if self.sparse and evaluator.status_source is not evaluator.geometry_status
                     else neighbors.status if self.sparse else wp.zeros(1,dtype=int,device=evaluator.device))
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
        if self.sparse:
            @wp.kernel(module='unique',enable_backward=False)
            def reduce_sparse(offsets: wp.array(dtype=int),pairs: wp.array2d(dtype=real),status: wp.array(dtype=int),out: wp.array2d(dtype=real)):
                i,j=wp.tid();total=real(0.0);residual=real(0.0)
                if status[0]==0:
                    for k in range(offsets[i],offsets[i+1]):
                        term=pairs[k,j]-residual;new=total+term
                        residual=(new-total)-term;total=new
                else:total=real(wp.nan)
                out[i,j]=total
            self.reduce_sparse=reduce_sparse
        self.integration_plan=evaluator.plan

    @property
    def bytes(self):
        arrays=(self.work_storage,self.pairs,self.values,self.q,self.h,self.pq,self.pe,self.shifts,self.offsets,self.status)
        if self.sparse:
            return self.neighbors.array_bytes+sum(a.capacity for a in (self.work_storage,self.pairs,self.values))+(self.status.capacity if self.status is not self.neighbors.status else 0)
        return sum(a.capacity for a in arrays)+(self.evaluation_queries.capacity if self.evaluation_queries is not self.q else 0)

    def integrate_into(self,out):
        ev=self.evaluator
        self.refresh_status()
        if self.count and out.shape[1]:
            arguments=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,
                       self.integration_plan,ev.scales,self.work,out]
            if self.sparse:
                wp.launch(ev.api.batch_resident,self.count,inputs=arguments+[self.neighbors.live_count,self.status],device=ev.device)
            else:wp.launch(ev.api.batch,self.count,inputs=arguments,device=ev.device)

    def reduce_into(self):
        ev=self.evaluator
        if self.query_count and self.columns:
            if self.sparse:wp.launch(self.reduce_sparse,self.values.shape,inputs=[self.offsets,self.pairs,self.status,self.values],device=ev.device)
            else:wp.launch(self.reduce,self.values.shape,inputs=[self.offsets,self.pairs,self.values],device=ev.device)

    def launch(self):
        self.integrate_into(self.pairs)
        self.reduce_into()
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
        if self.sparse:
            self.neighbors.update(local_queries,supports)
            if hasattr(self,"launched"):self.launched=False
            return self
        if not self.complete_candidates:
            raise ValueError("device updates require complete nonperiodic triangle candidates; reprepare exhaustive=True")
        ev=self.evaluator
        require_array(local_queries,self.q.shape,ev.api.vec,ev.device,"local queries")
        require_array(supports,self.h.shape,ev.api.real,ev.device,"supports")
        wp.copy(self.status,ev.geometry_status)
        if self.query_count:
            wp.launch(update_function(ev.precision),self.query_count,inputs=[local_queries,supports,ev.minimum_span,ev.scales,ev.geometry_status,self.q,self.h,self.status],device=ev.device)
        if hasattr(self,"launched"):self.launched=False
        return self

    def check(self):
        """Explicit synchronizing device-update diagnostic, outside hot actions."""
        self.refresh_status()
        if self.sparse:
            self.neighbors.check()
            if int(self.status.numpy()[0]):raise ValueError('invalid device field/material coefficients')
            return self
        if int(self.status.numpy()[0]):
            raise ValueError("invalid device query/support or tiny element/support scaling outside the precision domain")
        return self

    def refresh_status(self):
        if self.sparse and self.evaluator.status_source is not self.evaluator.geometry_status:
            wp.copy(self.status,self.neighbors.status)
            wp.launch(_join_status,1,inputs=[self.evaluator.status_source,self.status],device=self.evaluator.device)

    def numpy(self):
        return self.values.numpy()
