"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Typed device preparation and batches around the shared analytic device function."""
import warp as wp
from functools import lru_cache
from .geometry import require_geometry
from .wp_func import functions
from .contract import Request
from .device_buffers import require_array

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@wp.kernel(enable_backward=False)
def _join_status(source: wp.array(dtype=int),status: wp.array(dtype=int)):
    if source[0]!=0:wp.atomic_max(status,0,source[0])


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


def validate_construction(geometry,precision,device,search):
    require_geometry(geometry)
    if geometry.dimension!=2 or geometry.measure!='volume':
        raise NotImplementedError('analytic evaluation currently implements 2D triangle areas only; 3D preparation/search does not implement 3D integrals')
    if not isinstance(precision,str) or precision not in ('float32','float64'):raise ValueError('ordinary float32/float64 precision is required')
    if geometry.precision!=precision:raise ValueError('evaluator dtype/device must match device geometry')
    selected=wp.get_device(device)
    if geometry.device!=selected or geometry.precision!=precision:
        raise ValueError('evaluator dtype/device must match device geometry')
    from ._resident_search import PreparedSearch
    if not isinstance(search,PreparedSearch):raise ValueError('device geometry requires search=DeviceSearch with a current particle grid')
    if search.geometry is not geometry or search.device!=selected or search.precision!=precision:
        raise ValueError('prepared search must match the geometry snapshot, dtype and device')
    search.validate_bindings()
    return selected


class Evaluator:
    def __init__(self,geometry,requests,*,kernel="w2",precision="float64",device="cpu",compact=False,search=None):
        if not isinstance(requests,(list,tuple)):raise ValueError('requests must be a static Python list or tuple of Request objects')
        if type(compact) is not bool:raise ValueError('compact must be boolean metadata')
        from .contract import KERNELS
        if not isinstance(kernel,str) or kernel not in KERNELS:raise ValueError('unsupported kernel')
        requests=tuple(requests)
        if any(not isinstance(r,Request) for r in requests):raise ValueError('requests must contain Request objects')
        if any(isinstance(r,Request) and r.profile=="kernel_power5" for r in requests):
            raise NotImplementedError(
                "kernel_power5 runtime withdrawn: the iterative evaluator and "
                "expanded endpoint formulas failed the accuracy/performance contract")
        self.device=validate_construction(geometry,precision,device,search)
        self.geometry=geometry;self.device_geometry=True;self.device_search=search
        self.precision=precision
        self.method="analytic"
        self.accuracy_status=("experimental: raw fp32 W4/W6 or higher weighted derivatives miss the 1e-5 fixture gate"
                              if precision=="float32" and (kernel in ("w4","w6") or any(sum(r.alpha)>2 for r in requests)) else
                              "finite baseline fixtures only; no universal error bound")
        self.coordinate_origin=(0.,0.,0.)
        self.triangles=True
        from .triangle_plan import compile_plan
        from .triangle_func import functions as triangle_functions
        self.api=triangle_functions(precision)
        self.host_plan,arrays=compile_plan(requests,kernel,bool(compact))
        self.accuracy_status="experimental: frozen triangle jets pass; thin/rotated FP32 P3 material conditioning remains unqualified"
        api=self.api
        self.plan=api.Plan()
        for name,value in arrays.items():
            real_names=('data','radii','unique_radii','factors','interior_limit')
            array=wp.array(value,dtype=api.real if name in real_names else int,device=self.device)
            columns={'meta':3,'groups':4,'radius_modes':2,'primitives':4,'terms':2}.get(name)
            if columns is not None:array=array.reshape((len(value),columns))
            setattr(self.plan,name,array)
        self.plan.compact=0
        self.plan.slots=wp.empty((0,3),dtype=int,device=self.device)
        self.element_origins=geometry.origins
        self.facets=geometry.facets;self.starts=geometry.starts
        self.spans=geometry.spans;self.minimum_span=geometry.minimum_span
        self.geometry_status=geometry.status;self.guard_pivots=geometry.guard_pivots
        self.status_source=getattr(self,"geometry_status",None)
        # Surface uses a 3D-normalized kernel against a 2D measure.
        shift=-1 if geometry.measure=="surface" else 0
        self.scales=wp.array([r.scale+shift for r in self.host_plan.requests],dtype=int,device=self.device)
        self.width=3*self.host_plan.width+1
        if api.output_cache:
            self.width+=getattr(api,"cache_columns",1)*len(self.host_plan.requests)
        self.static_bytes=sum(getattr(self.plan,name).capacity for name in arrays)+self.facets.capacity+self.starts.capacity+self.scales.capacity
        if self.triangles:
            self.static_bytes+=self.spans.capacity+self.minimum_span.capacity+self.geometry_status.capacity+self.guard_pivots.capacity

    def prepare(self,*args,**kwargs):
        raise ValueError('host query preparation is removed; use prepare_device with typed queries/supports and pair_capacity')

    def evaluate(self,queries,supports,**kwargs):
        batch=self.prepare(queries,supports,**kwargs)
        batch.launch()
        return batch.numpy()

    def _device_inputs(self,local_queries,supports,pair_capacity,*,build_reverse=True):
        if not isinstance(local_queries,wp.array) or local_queries.ndim!=1:
            raise ValueError('queries must be selected-type three-component Warp vectors')
        n=local_queries.shape[0]
        require_array(local_queries,(n,),self.api.vec,self.device,'local queries')
        require_array(supports,(n,),self.api.real,self.device,'supports')
        neighbors=self.device_search.workspace(n,pair_capacity,scales=self.scales,status_source=self.geometry_status,build_reverse=build_reverse)
        return local_queries,supports,neighbors

    def prepare_device(self,local_queries,supports,*,pair_capacity):
        """Own query/support snapshots using the prepared sparse particle search.

        Vectors have z=0. check() is an explicit diagnostic; resident
        update/launch never read arrays back to the host.
        """
        q,h,neighbors=self._device_inputs(local_queries,supports,pair_capacity)
        return Batch(self,neighbors).update_device(local_queries,supports)

    def iter_evaluate(self,queries,supports,**options):
        """Explicit bounded chunks; yields independent NumPy EvaluationChunks."""
        from .streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from .streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)


class Batch:
    """Owns allocations. launch() reuses buffers and is graph-capture compatible.

    Plans and geometry layouts are frozen. Explicit query/coefficient updates
    invalidate retained results, including during graph replay. Kernels have no
    per-query host dispatch and no float atomics.
    """
    def __init__(self,evaluator,neighbors,columns=None,*,workspace_count=None,value_columns=None,transpose_workspace=False):
        from ._resident_search import ResidentAdjacency
        if not isinstance(neighbors,ResidentAdjacency) or neighbors.search is not evaluator.device_search:
            raise ValueError('batch requires adjacency from its evaluator device search')
        self.evaluator=evaluator;self.neighbors=neighbors;api=evaluator.api
        self.sparse=True;self.device_prepared=True
        n=neighbors.query_count
        self.query_count=n;self.count=neighbors.pair_capacity
        self.columns=len(evaluator.host_plan.requests) if columns is None else columns
        self.is_field_batch=columns is not None
        self.q=neighbors.positions;self.h=neighbors.supports
        self.queries=self.q;self.supports=self.h
        self.pq=neighbors.query;self.pe=neighbors.element;self.shifts=neighbors.shift
        self.offsets=neighbors.offsets;self.complete_candidates=False
        self.evaluation_queries=self.q
        work_shape=(self.count if workspace_count is None else workspace_count,evaluator.width)
        self.work_storage=wp.empty(work_shape[::-1] if transpose_workspace else work_shape,dtype=api.work_dtype,device=evaluator.device)
        self.work=self.work_storage.transpose() if transpose_workspace else self.work_storage
        self.pairs=wp.empty((self.count,self.columns),dtype=api.real,device=evaluator.device)
        self.values=wp.zeros((n,self.columns if value_columns is None else value_columns),dtype=api.real,device=evaluator.device)
        # A material failure must not poison reusable search state. A subsequent
        # valid coefficient update can recover without rebuilding adjacency.
        self.status=(wp.empty(1,dtype=int,device=evaluator.device) if evaluator.status_source is not evaluator.geometry_status else neighbors.status)
        self.query_generation=neighbors.generation
        real=api.real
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
        return self.neighbors.array_bytes+sum(a.capacity for a in (self.work_storage,self.pairs,self.values))+(self.status.capacity if self.status is not self.neighbors.status else 0)

    def integrate_into(self,out):
        ev=self.evaluator
        self.refresh_status()
        if self.count and out.shape[1]:
            arguments=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,
                       self.integration_plan,ev.scales,self.work,out]
            wp.launch(ev.api.batch_resident,self.count,inputs=arguments+[self.neighbors.live_count,self.status],device=ev.device)

    def reduce_into(self):
        ev=self.evaluator
        if self.query_count and self.columns:
            wp.launch(self.reduce_sparse,self.values.shape,inputs=[self.offsets,self.pairs,self.status,self.values],device=ev.device)

    def launch(self):
        self.integrate_into(self.pairs)
        self.reduce_into()
        return self.values

    def update_device(self,local_queries,supports):
        """Snapshot same-type queries/supports and rebuild the retained adjacency."""
        self.neighbors.update(local_queries,supports)
        if hasattr(self,'launched'):self.launched=False
        return self

    def check(self):
        """Explicit synchronizing device-update diagnostic, outside hot actions."""
        self.refresh_status()
        self.neighbors.check()
        if int(self.status.numpy()[0]):raise ValueError('invalid device field/material coefficients')
        return self

    def refresh_status(self):
        if self.sparse and self.evaluator.status_source is not self.evaluator.geometry_status:
            wp.copy(self.status,self.neighbors.status)
            wp.launch(_join_status,1,inputs=[self.evaluator.status_source,self.status],device=self.evaluator.device)
        self.refresh_geometry_status(self.status)

    def refresh_geometry_status(self,status):
        from ._device_lifetime import environment_status
        n=self.neighbors;s=n.search
        coefficient_geometry=getattr(getattr(self,'owner',None),'coefficient_geometry_generation',n.geometry_generation)
        wp.launch(environment_status,1,inputs=[s.geometry.generation,n.geometry_generation,s.generation,n.search_generation,
                  coefficient_geometry,status],device=self.evaluator.device)

    def numpy(self):
        return self.values.numpy()
