"""Warp backend implementation; direct consumer imports are legacy.

Use the FluxBridge package frontend with backend="warp" or the explicit
fluxbridge.backends.warp namespace. See docs/fluxbridge-frontend.md.

Typed device preparation and batches around the shared analytic device function."""
from copy import copy
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._static_array import static_array
from .geometry import require_geometry
from .wp_func import functions
from .contract import Request
from .device_buffers import require_array

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


@wp.kernel(enable_backward=False)
def _join_status(source: wp.array(dtype=int),status: wp.array(dtype=int)):
    if source[0]!=0:wp.atomic_max(status,0,source[0])


@wp.kernel(enable_backward=False)
def _disc_composite_status(actions: wp.array(dtype=int),generation: wp.array(dtype=wp.int64),
                           saved_generation: wp.array(dtype=wp.int64),current: int,
                           new_value: bool,status: wp.array(dtype=int)):
    if generation[0]!=saved_generation[0]:
        for i in range(3):
            if i!=current and (i!=0 or not new_value):
                actions[i]=0
        saved_generation[0]=generation[0]
    status[0]=wp.max(actions[0],wp.max(actions[1],actions[2]))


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
        raise NotImplementedError('analytic evaluation currently implements 2D triangle areas, polygon domains and discs; 3D integrals are unimplemented')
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


def _local_raw_ordinary_plan(requests, *, morris_scalar=False):
    return bool(requests) and all(
        (r.profile=='kernel' and sum(r.alpha)<=3)
        or (r.profile=='cone' and not any(r.alpha) and len(r.derivative)==1)
        or (r.profile=='support' and not any(r.alpha) and not r.derivative)
        or (morris_scalar and r.profile=='viscosity_morris' and not any(r.alpha) and not r.derivative)
        for r in requests)


class Evaluator:
    def __init__(self,geometry,requests,*,kernel="w2",precision="float64",device="cpu",compact=False,search=None,_polygon_field=False):
        if not isinstance(requests,(list,tuple)):raise ValueError('requests must be a static Python list or tuple of Request objects')
        if type(compact) is not bool:raise ValueError('compact must be boolean metadata')
        from .contract import KERNELS
        if not isinstance(kernel,str) or kernel not in KERNELS:raise ValueError('unsupported kernel')
        requests=tuple(requests)
        if any(not isinstance(r,Request) for r in requests):raise ValueError('requests must contain Request objects')
        if any(len(r.alpha)!=2 for r in requests):raise ValueError('2D analytic requests require two polynomial powers')
        self.is_discs=getattr(geometry,'is_discs',False)
        if self.is_discs:
            from ._disc_evaluate import CHANNELS, kernel as disc_kernel
            self.disc_exterior=geometry.solid=='outside'
            channels=tuple((r.profile,r.alpha,tuple(sorted(r.derivative))) for r in requests)
            permitted_channels=CHANNELS
            if kernel!='w2':
                permitted_channels=tuple(channel for channel in CHANNELS if channel[0] in ('support','cone') or
                    (kernel in ('w4','w6','cubic') and channel[0]=='kernel_power5') or
                    (kernel in ('w4','w6','cubic') and channel[0]=='viscosity_morris') or
                    (kernel in ('w4','w6','cubic') and channel[0]=='viscosity_alpha') or
                    (kernel in ('w4','w6','cubic') and channel[0]=='kernel' and sum(channel[1])==2 and len(channel[2])<=2) or
                    (channel[0]=='kernel' and sum(channel[1])==3 and len(channel[2])<=2) or
                    (channel[0]=='kernel' and 4<=sum(channel[1])<=6 and not channel[2]) or
                    (kernel in ('w4','w6','cubic') and channel[0]=='kernel' and
                     (channel[1]==(0,0) or (channel[1] in ((1,0),(0,1)) and len(channel[2])<=2))))
            if _polygon_field or not requests or any(channel not in permitted_channels for channel in channels):
                raise NotImplementedError('unsupported disc kernel/request combination')
            self.device=validate_construction(geometry,precision,device,search)
            self.geometry=geometry;self.device_geometry=True;self.device_search=search
            self.boundary_edges=False;self.triangles=False;self._polygon_field=False
            self.precision=precision;self.requests=requests;self.kernel=kernel;self.compact=compact
            self.method='analytic';self.direct=True;self.plan=None;self.width=0
            self.disc_channels=channels
            self.disc_action=disc_kernel(precision,channels,kernel,search.periodic_images,outside=self.disc_exterior)
            self.accuracy_status='published finite disc request domains with profile-specific arc guards'
            self.coordinate_origin=(0.,0.,0.)
            self.api=functions(precision)
            self.host_plan=SimpleNamespace(requests=requests,kernel=kernel,dimension=2,width=0)
            self.geometry_status=geometry.status;self.status_source=geometry.status
            self.scales=wp.empty(0,dtype=int,device=self.device)
            self.static_bytes=geometry.array_bytes
            return
        from ._triangle_power5_terms import local_kind
        from ._triangle_direct import supported
        polygon=getattr(geometry,'boundary_edges',False)
        pure_powered=bool(requests) and all(r.profile=='kernel_power5' for r in requests)
        ordinary=tuple(r for r in requests if r.profile!='kernel_power5')
        local_weighted_mix=(not polygon and 0<len(ordinary)<len(requests)
                            and (supported(ordinary,kernel,precision) or _local_raw_ordinary_plan(ordinary)))
        raw_weight_degree=9

        def accepts_weight(request):
            if local_kind(request,kernel,precision) is not None:
                return True
            if not (pure_powered or local_weighted_mix):
                return False
            degree=sum(request.alpha)
            if request.derivative:
                return 1<=degree<=raw_weight_degree
            return 2<=degree<=raw_weight_degree

        powers = tuple(r for r in requests if r.profile=='kernel_power5')
        scalar_power5=bool(powers)
        weighted_polygon=polygon and any(any(r.alpha) for r in powers)
        periodic_polygon=polygon and getattr(search,'periodic_images',False)
        periodic_first_bundle=(weighted_polygon and periodic_polygon
                               and all(sum(r.alpha)<=1 and len(r.derivative)<=2 for r in powers))
        polygon_xy=weighted_polygon and all(r.profile=='kernel_power5' and r.alpha==(1,1)
                                            and not r.derivative for r in requests)
        polygon_linear_hessian=(weighted_polygon and pure_powered
                                and all(sum(r.alpha)==1 and len(r.derivative)==2 for r in powers))
        polygon_first_bundle=all(not any(r.alpha) or sum(r.alpha)==1 and len(r.derivative)<=2 for r in powers)
        polygon_weights_supported=(periodic_first_bundle or polygon_xy or not periodic_polygon and (
            polygon_linear_hessian or polygon_first_bundle))
        viscosity_shift = (polygon and bool(powers)
                           and all(not any(r.alpha) and len(r.derivative)==1 for r in powers))
        polygon_powered=(polygon and scalar_power5
                         and (kernel in ('cubic','w6') or weighted_polygon or periodic_polygon)
                         and (not weighted_polygon or polygon_weights_supported)
                         and all(
            (r.profile=='kernel' and (not any(r.alpha) or sum(r.alpha)==1 and len(r.derivative)<=1))
            or (r.profile=='cone' and not any(r.alpha) and len(r.derivative)==1)
            or (r.profile=='support' and not any(r.alpha) and not r.derivative)
            or (viscosity_shift and r.profile in ('viscosity_alpha','viscosity_morris'))
            for r in ordinary))
        if weighted_polygon and not polygon_powered:
            raise NotImplementedError('weighted W^5 polygon requests support first-moment values, gradients and Hessians '
                                      'and pure XY scalars. Mixed first-weight bundles require qualified ordinary columns')
        if not polygon and any(any(r.alpha) and not accepts_weight(r) for r in powers):
            raise NotImplementedError(f'weighted W^5 supports triangle raw weights and kernel derivatives through degree {raw_weight_degree} in qualified bundles')
        if scalar_power5 and polygon and not polygon_powered and (periodic_polygon or kernel not in ('w2','w4')):
            raise NotImplementedError('polygon W^5 mixtures require the published ordinary jet, cone-gradient and support-area columns')
        self.device=validate_construction(geometry,precision,device,search)
        self.geometry=geometry;self.device_geometry=True;self.device_search=search
        self.boundary_edges=getattr(geometry,'boundary_edges',False)
        self.precision=precision
        self.method="analytic"
        self.accuracy_status="published finite triangle acceptance domain; no universal error bound"
        if self.boundary_edges:self.accuracy_status="published finite polygon request domain, with separate interior field and material contracts"
        if scalar_power5:
            self.accuracy_status=("W^5 polygon unweighted moments on the published finite domain"
                                  if polygon else
                                  "W^5 triangle unweighted and scalar first moments on the published finite domain")
            if periodic_first_bundle:
                self.accuracy_status="W^5 polygon first moments and kernel derivatives with periodic images"
            elif polygon_xy:
                self.accuracy_status="pure polygon W^5 Cartesian cross moment"
            elif polygon_linear_hessian:
                self.accuracy_status="pure nonperiodic polygon linear-weight W^5 Hessians"
            elif weighted_polygon:
                self.accuracy_status="W^5 polygon first moments and their kernel gradients and Hessians on the published nonperiodic domain"
                if ordinary or any(not any(r.alpha) or len(r.derivative)==2 for r in powers):
                    self.accuracy_status="fixed polygon mixed unweighted, first-moment and ordinary W^5 bundle"
            elif not polygon and (pure_powered or local_weighted_mix):
                self.accuracy_status="W^5 triangle raw weighted bundles on the published finite domain"
        self.coordinate_origin=(0.,0.,0.)
        self.triangles=True
        self.requests=requests;self.kernel=kernel;self.compact=compact
        self._polygon_field=_polygon_field
        self.polygon_powered_actions=()
        self.polygon_ordinary_action=None
        if polygon_powered:
            from ._polygon_power5 import actions
            # The scalar chart's measured register and throughput gains were
            # specific to automatic CUDA PTX compilation.
            tune_cuda=(self.device.is_cuda and wp.config.optimization_level is None
                       and self.device.get_cuda_output_format()=='ptx')
            self.polygon_powered_actions=actions(precision,kernel,requests,geometry.solid,tune_cuda,
                                                 self.device_search.spanning_polygon,periodic=periodic_polygon)
        self.direct=False;self.plan=None
        from ._triangle_direct import supported, metadata
        if not self.boundary_edges and supported(requests,kernel,precision):
            # Raw results have no downstream per-pair consumer. Evaluate and
            # reduce inside one query action, with no numeric integration plan.
            self.direct=True
            self.api=metadata(precision)
            self.host_plan=SimpleNamespace(requests=requests,kernel=kernel,dimension=2,width=0)
            self.width=0
            self.element_origins=geometry.origins
            self.facets=geometry.facets;self.starts=geometry.starts
            self.spans=geometry.spans;self.minimum_span=geometry.minimum_span
            self.geometry_status=geometry.status;self.guard_pivots=geometry.guard_pivots
            self.status_source=self.geometry_status
            self.scales=static_array([r.scale for r in requests],dtype=int,device=self.device)
            self.static_bytes=sum(a.capacity for a in (self.facets,self.starts,self.spans,self.minimum_span,
                self.geometry_status,self.guard_pivots,self.scales))
        else:self._require_staged()

    def _require_staged(self):
        """Initialize the collected plan for explicit moment/weight consumers.

        Raw direct batches never call this. Field/material operations retain
        their separately qualified implementation and explicit cache lifetimes.
        """
        if self.is_discs:raise NotImplementedError('disc requests use bounded query actions')
        if self.plan is not None:return
        self.direct=False
        geometry=self.geometry;precision=self.precision;kernel=self.kernel
        requests=self.requests;compact=self.compact
        scalar_power5=any(r.profile=='kernel_power5' for r in requests)
        from .triangle_plan import compile_plan
        from .triangle_func import bind_plan, functions as triangle_functions, power5_optimization_level
        from ._triangle_direct import groups, kernels, supported
        ordinary_columns=tuple(i for i,r in enumerate(requests) if r.profile!='kernel_power5')
        ordinary=tuple(requests[i] for i in ordinary_columns)
        local_ordinary=bool(scalar_power5 and ordinary and not self.boundary_edges and supported(ordinary,kernel,precision))
        self._ordinary_pair_kernels=()
        self._ordinary_query_kernels=()
        if local_ordinary:
            producers=tuple(
                kernels(precision,kernel,kind,tuple((ordinary_columns[i],axis) for i,axis in entries))
                for kind,entries in groups(ordinary,not self.device.is_cuda))
            self._ordinary_pair_kernels=tuple(producer.pairs for producer in producers)
            self._ordinary_query_kernels=tuple(producer.query for producer in producers)
        # Accumulate the Morris scalar and its analytic rational remainder
        # with the ordinary columns of an unweighted shifting request.
        local_morris = any(r.profile == 'viscosity_morris' for r in ordinary) and all(
            not any(r.alpha) and len(r.derivative) == 1
            for r in requests if r.profile == 'kernel_power5')
        planned_ordinary=((scalar_power5 or local_morris) and not self.boundary_edges and not local_ordinary
                          and _local_raw_ordinary_plan(ordinary, morris_scalar=local_morris))
        self.polygon_hessian_trace = (self._polygon_field and precision=='float32' and kernel in ('w6','cubic')
            and all(sum(r.alpha)<=1 for r in requests) and any(len(r.derivative)==2 for r in requests))
        self.polygon_polynomial_trace = (self._polygon_field and precision=='float32' and kernel=='w6'
            and (any(len(r.derivative)==1 for r in requests)
                 or any(sum(r.alpha)>1 and r.derivative for r in requests)
                 or self.device_search.periodic_images and len(requests) == 3
                 and all(sum(r.alpha) <= 1 and not r.derivative for r in requests)))
        if (self._polygon_field and precision == 'float32' and kernel == 'w2'
                and self.device_search.periodic_images):
            self.polygon_polynomial_trace = any(sum(r.alpha) == 3 and r.derivative for r in requests)
        polygon_mixed=bool(self.polygon_powered_actions and ordinary)
        trace_slots=()
        ordinary_slots=()
        mass_slot=-1
        local_profile_requests=()
        plan_requests=requests
        if polygon_mixed:
            trace_slots=tuple(i for i,r in enumerate(ordinary) if r.profile=='kernel' and (
                not r.derivative and sum(r.alpha)==1
                or precision=='float32' and kernel in ('cubic','w6') and
                (len(r.derivative)==2 or kernel=='w6' and r.derivative)))
            ordinary_slots=tuple(i for i in range(len(ordinary)) if i not in trace_slots)
            local_profile_requests=ordinary
            if any(len(ordinary[i].derivative)==1 and ordinary[i].alpha[ordinary[i].derivative[0]]
                   for i in trace_slots):
                mass=Request((0,0))
                if mass not in ordinary:
                    ordinary_slots+= (len(ordinary),)
                    local_profile_requests+= (mass,)
                mass_slot=local_profile_requests.index(mass)
            plan_requests=tuple(local_profile_requests[i] for i in ordinary_slots)
        periodic_viscosity = (self.boundary_edges and self.device_search.periodic_images
                              and not self._polygon_field and not scalar_power5
                              and any(r.profile in ('viscosity_alpha','viscosity_morris') for r in requests))
        polygon_ordinary = (self.boundary_edges and kernel=='w2' and not self._polygon_field
                            and not scalar_power5 and bool(ordinary) and all(
            (r.profile=='kernel' and (not any(r.alpha) or sum(r.alpha)==1 and len(r.derivative)<=1))
            or (r.profile=='cone' and not any(r.alpha) and len(r.derivative)==1)
            or (r.profile=='support' and not any(r.alpha) and not r.derivative)
            for r in ordinary))
        if periodic_viscosity or polygon_ordinary:
            ordinary_slots=tuple(range(len(ordinary)))
        if self.polygon_hessian_trace and all(len(r.derivative)==2 for r in requests):
            plan_requests = ()
        if self.polygon_polynomial_trace:
            plan_requests = tuple(dict.fromkeys(Request(r.alpha) for r in requests))
        self.host_plan,arrays=compile_plan(plan_requests,kernel,bool(compact),self.boundary_edges,local_ordinary)
        if polygon_mixed:
            self.host_plan=copy(self.host_plan)
            self.host_plan.requests=requests
        # C2 P0 polygon gradients use the same local contractions as
        # viscosity bundles. A two-component ACSPH divergence request needs no
        # staged moment workspace merely because no viscosity was requested.
        direct_local=(polygon_mixed or polygon_ordinary or self._polygon_field or
                      any(r.profile in ('viscosity_alpha','viscosity_morris') for r in requests))
        routes=()
        if direct_local:
            columns=tuple(i for i,r in enumerate(plan_requests) if r.profile!='kernel_power5')
            output_slots=ordinary_slots if polygon_mixed else columns
            routes=tuple((arrays['terms'][k][0],output_slots[col%len(columns)],arrays['terms'][k][1],k,col//len(columns))
                for col in range(len(arrays['offsets'])-1) for k in range(arrays['offsets'][col],arrays['offsets'][col+1]))
        local_count = len(plan_requests) if self.polygon_polynomial_trace else len(requests)
        if polygon_mixed:
            local_count=len(local_profile_requests)
        else:
            local_profile_requests=requests if direct_local else ()
        local_plan_columns=()
        if planned_ordinary:
            # Repeated requests share the same local coefficient and result.
            local_profile_requests=tuple(dict.fromkeys(ordinary))
            local_count=len(local_profile_requests)
            ordinary_slots=tuple(local_profile_requests.index(request) for request in ordinary)
            first_outputs=tuple(ordinary_slots.index(slot) for slot in range(local_count))
            local_plan_columns=tuple(zip(ordinary_columns,ordinary_slots))
            routes=tuple((arrays['terms'][k][0],ordinary_slots[col%len(ordinary)],arrays['terms'][k][1],k,col//len(ordinary))
                for col in range(len(arrays['offsets'])-1) if col%len(ordinary) in first_outputs
                for k in range(arrays['offsets'][col],arrays['offsets'][col+1]))
        # C6 P0's measured register budget is specific to driver-JIT PTX.
        # Respect the selected output format and any explicit optimization level.
        power5_ptx_tuning=(scalar_power5 and not self.boundary_edges and self.device.is_cuda
                           and wp.config.optimization_level is None
                           and all(power5_optimization_level(precision,kernel,r) is not None for r in requests)
                           and self.device.get_cuda_output_format()=='ptx')
        self.api=triangle_functions(precision,power5_requests=requests if scalar_power5 and not self.polygon_powered_actions else (),kernel=kernel,
                                    boundary_edges=self.boundary_edges,power5_ptx_tuning=power5_ptx_tuning,
                                   local_ordinary=local_ordinary,local_outputs=local_count if direct_local or planned_ordinary else 0,
                                   local_routes=routes,local_requests=local_profile_requests,
                                   local_plan_columns=local_plan_columns)
        api=self.api
        if polygon_mixed or periodic_viscosity or polygon_ordinary:
            from ._polygon_power5 import ordinary_action
            self.polygon_ordinary_action=ordinary_action(precision,kernel,requests,ordinary_columns,geometry.solid,api,ordinary_slots,trace_slots,mass_slot,
                                                         self.device_search.spanning_polygon)
        self.indexed_viscosity_actions = None
        if periodic_viscosity and self.device.is_cuda and all(
                r.profile in ('viscosity_morris','viscosity_alpha') for r in requests):
            self.indexed_viscosity_actions = ordinary_action(
                precision,kernel,requests,ordinary_columns,geometry.solid,api,ordinary_slots,trace_slots,
                mass_slot,self.device_search.spanning_polygon,indexed=True)
        self.plan=bind_plan(api,arrays,self.device)
        self.element_origins=geometry.origins
        self.facets=geometry.facets;self.starts=geometry.starts
        self.spans=geometry.spans;self.minimum_span=geometry.minimum_span
        self.geometry_status=geometry.status;self.guard_pivots=geometry.guard_pivots
        self.status_source=getattr(self,"geometry_status",None)
        # Surface uses a 3D-normalized kernel against a 2D measure.
        shift=-1 if geometry.measure=="surface" else 0
        scale_requests = requests if self._polygon_field else self.host_plan.requests
        self.scales=static_array([r.scale+shift for r in scale_requests],dtype=int,device=self.device)
        self.width=0 if direct_local or planned_ordinary or local_ordinary or (requests and all(r.profile=="kernel_power5" for r in requests)) else 3*self.host_plan.width+1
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

    def _device_inputs(self,local_queries,supports,pair_capacity,*,build_reverse=None):
        if not isinstance(local_queries,wp.array) or local_queries.ndim!=1:
            raise ValueError('queries must be selected-type three-component Warp vectors')
        n=local_queries.shape[0]
        require_array(local_queries,(n,),self.api.vec,self.device,'local queries')
        require_array(supports,(n,),self.api.real,self.device,'supports')
        if build_reverse is None:build_reverse=not self.direct and not getattr(self.api,'raw_stages',())
        neighbors=self.device_search.workspace(n,pair_capacity,scales=self.scales,status_source=self.geometry_status,
                                              build_reverse=build_reverse and not self.boundary_edges)
        return local_queries,supports,neighbors

    def prepare_device(self,local_queries,supports,*,pair_capacity,transpose=False):
        """Own query/support snapshots using the prepared sparse particle search.

        Vectors have z=0. check() is an explicit diagnostic; resident
        update/launch never read arrays back to the host.
        """
        if type(transpose) is not bool:raise ValueError('transpose must be boolean preparation metadata')
        if self.is_discs and transpose:raise NotImplementedError('disc coefficient transpose uses the field or bound action')
        q,h,neighbors=self._device_inputs(local_queries,supports,pair_capacity,build_reverse=True if transpose else None)
        cache_raw_pairs=transpose and not self.boundary_edges and (
            all(r.profile=='kernel_power5' and (not any(r.alpha) or sum(r.alpha)==1 and not r.derivative)
                for r in self.requests)
            or getattr(self.api,'raw_local_plan',None) is not None
            and any(r.profile=='viscosity_morris' for r in self.requests))
        return Batch(self,neighbors,cache_raw_pairs=cache_raw_pairs).update_device(local_queries,supports)

    def prepare_streamed_device(self,queries,supports,*,query_capacity,pair_capacity,transpose=False):
        """Prepare bounded reusable windows; all numerical work stays on device."""
        if self.is_discs and transpose is True:raise NotImplementedError('disc coefficient transpose uses the field or bound action')
        from .streaming import ResidentStream
        return ResidentStream(self,queries,supports,query_capacity=query_capacity,pair_capacity=pair_capacity,transpose=transpose)

    def bind_device(self,neighbors):
        """Borrow current shared adjacency; all final outputs are caller-owned."""
        if not self.direct and not getattr(self.api,'raw_field_weights',()):
            raise NotImplementedError('caller-owned local bindings currently require direct triangle requests')
        from ._triangle_bound import BoundBatch
        return BoundBatch(self,neighbors)

    def iter_evaluate(self,queries,supports,**options):
        """Removed host iterator; use prepare_streamed_device."""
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
    def __init__(self,evaluator,neighbors,columns=None,*,workspace_count=None,value_columns=None,
                 transpose_workspace=False,retain_pairs=True,cache_raw_pairs=False,_shared_values=None):
        from ._resident_search import ResidentAdjacency
        if not isinstance(neighbors,ResidentAdjacency) or neighbors.search is not evaluator.device_search:
            raise ValueError('batch requires adjacency from its evaluator device search')
        self.evaluator=evaluator;self.neighbors=neighbors;api=evaluator.api
        self.sparse=True;self.device_prepared=True
        n=neighbors.query_count
        self.query_count=n;self.count=neighbors.pair_capacity
        self.columns=len(evaluator.host_plan.requests) if columns is None else columns
        self.is_field_batch=columns is not None
        self.direct=evaluator.direct and not self.is_field_batch
        self.q=neighbors.positions;self.h=neighbors.supports
        self.queries=self.q;self.supports=self.h
        self.pq=neighbors.query;self.pe=neighbors.element;self.shifts=neighbors.shift
        self.offsets=neighbors.offsets;self.complete_candidates=False
        self.evaluation_queries=self.q
        polygon_powered=bool(getattr(evaluator,'polygon_powered_actions',()))
        if self.direct or polygon_powered:workspace_count=0
        if workspace_count is None:
            from ._device_differential import workspace_budget
            per_worker=max(1,evaluator.width*wp.types.type_size_in_bytes(api.work_dtype))
            workspace_count=min(self.count,max(1,workspace_budget(evaluator.device)//per_worker))
            workspace_count=min(workspace_count,evaluator.device.sm_count*512 if evaluator.device.is_cuda else 1024)
            transpose_workspace=evaluator.device.is_cuda
        work_shape=(workspace_count,evaluator.width)
        self.work_storage=wp.empty(work_shape[::-1] if transpose_workspace else work_shape,dtype=api.work_dtype,device=evaluator.device)
        self.work=self.work_storage.transpose() if transpose_workspace else self.work_storage
        self.local_powered_raw = not self.is_field_batch and not cache_raw_pairs and (
            bool(getattr(api,'raw_stages',())) or polygon_powered
            or getattr(evaluator,'polygon_ordinary_action',None) is not None)
        # Select from capacities without reading a device count. At most
        # one eighth of these queries can own an edge contribution.
        self.indexed_viscosity_actions = (getattr(evaluator,'indexed_viscosity_actions',None)
                                          if self.query_count >= 8*self.count else None)
        self.retains_pair_results = retain_pairs and not self.direct and not self.local_powered_raw
        self.pairs=wp.empty((self.count if self.retains_pair_results else 0,self.columns),dtype=api.real,device=evaluator.device)
        shape=(n,self.columns if value_columns is None else value_columns)
        if _shared_values is None:
            self.values=wp.zeros(shape,dtype=api.real,device=evaluator.device)
        else:
            require_array(_shared_values,shape,api.real,evaluator.device,'shared query values')
            self.values=_shared_values
        # A material failure must not poison reusable search state. A subsequent
        # valid coefficient update can recover without rebuilding adjacency.
        self.status=(wp.empty(1,dtype=int,device=evaluator.device) if evaluator.status_source is not evaluator.geometry_status else neighbors.status)
        if evaluator.is_discs:
            self.status=wp.zeros(1,dtype=int,device=evaluator.device)
            self._disc_action_status=wp.zeros(4,dtype=int,device=evaluator.device)
            self._disc_status_generation=wp.full(1,-1,dtype=wp.int64,device=evaluator.device)
            self._disc_value_status=self._disc_action_status[0:1]
            self._disc_contact_status=self._disc_action_status[1:2]
            self._disc_sector_status=self._disc_action_status[2:3]
            self._disc_rigid_status=self._disc_action_status[3:4]
            self._disc_new_value_status=False
            self._disc_has_auxiliary=False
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
        if evaluator.boundary_edges and not evaluator._polygon_field:
            from ._device_polygon import reduction
            self.reduce_polygon=reduction(evaluator.precision,evaluator.host_plan.requests,
                                          evaluator.host_plan.kernel,evaluator.geometry.solid,evaluator.device_search.spanning_polygon)
        self.integration_plan=evaluator.plan
        from ._device_results import DeviceResults
        self.output_contract=DeviceResults((self.values,),evaluator.precision,evaluator.device)

    @property
    def bytes(self):
        disc_bytes=(self._disc_action_status.capacity+self._disc_status_generation.capacity
                    if self.evaluator.is_discs else 0)
        return self.neighbors.array_bytes+sum(a.capacity for a in (self.work_storage,self.pairs,self.values))+(self.status.capacity if self.status is not self.neighbors.status else 0)+disc_bytes

    def integrate_into(self,out):
        ev=self.evaluator
        if ev.is_discs:raise NotImplementedError('disc requests expose a complete query reduction')
        if not self.is_field_batch and ev.polygon_powered_actions:
            raise NotImplementedError('powered polygon requests expose a complete query reduction')
        self.refresh_status()
        if self.direct:
            from ._triangle_direct import integrate_pairs
            integrate_pairs(self,out)
            return
        if self.count and out.shape[1]:
            for stage in getattr(ev,'_ordinary_pair_kernels',()):
                wp.launch(stage,self.count,inputs=[ev.geometry.elements,self.evaluation_queries,self.h,self.pq,self.pe,
                    self.shifts,self.neighbors.live_count,self.status,out],device=ev.device)
            arguments=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,
                       self.integration_plan,ev.scales,self.work,out]
            for stage in ev.api.integration_stages:
                wp.launch(stage,self.work.shape[0],inputs=arguments+[self.neighbors.live_count,self.status],device=ev.device)

    def reduce_into(self):
        if not self.retains_pair_results:
            raise RuntimeError('these batches retain no pair results; use launch() for complete evaluation')
        ev=self.evaluator
        if self.query_count and self.columns:
            if ev.boundary_edges:
                wp.launch(self.reduce_polygon,self.query_count,inputs=[self.q,self.h,ev.facets,getattr(ev.geometry,'cut_chart',None),self.offsets,
                          self.pairs,self.status,self.values],device=ev.device)
            else:
                wp.launch(self.reduce_sparse,self.values.shape,inputs=[self.offsets,self.pairs,self.status,self.values],device=ev.device)

    def _launch_local_powered(self,out,status):
        ev=self.evaluator
        if self.query_count:
            polygon_actions=ev.polygon_powered_actions
            args=[self.q,self.h,ev.facets,ev.starts,self.offsets,self.pe,self.shifts]
            if not polygon_actions and ev.polygon_ordinary_action is None:args.append(ev.scales)
            args.extend((status,out))
            for action in polygon_actions or ev.api.raw_stages:
                inputs=[*args,getattr(ev.geometry,'cut_chart',None)] if polygon_actions else args
                wp.launch(action,self.query_count,inputs=inputs,device=ev.device)
            if ev.polygon_ordinary_action is not None:
                cut = getattr(ev.geometry,'cut_chart',None)
                if self.indexed_viscosity_actions is None:
                    wp.launch(ev.polygon_ordinary_action,self.query_count,inputs=[*args,ev.plan,cut,None],device=ev.device)
                else:
                    fill_empty,accumulate = self.indexed_viscosity_actions
                    wp.launch(fill_empty,self.query_count,inputs=[self.q,self.h,ev.facets,self.offsets,status,out,cut],device=ev.device)
                    if self.count:
                        wp.launch(accumulate,self.count,inputs=[*args,ev.plan,cut,self.pq],device=ev.device)
            if ev.api.raw_local_plan is not None:
                wp.launch(ev.api.raw_local_plan,self.query_count,inputs=[*args,ev.plan],device=ev.device)
            for action in ev._ordinary_query_kernels:
                wp.launch(action,self.query_count,inputs=[ev.geometry.elements,self.q,self.h,self.offsets,self.pe,
                          self.shifts,status,out],device=ev.device)

    def launch(self):
        if self.evaluator.is_discs:
            from ._disc_evaluate import launch
            self.refresh_status()
            launch(self,self.values,self.status)
        elif self.direct:
            from ._triangle_direct import launch
            self.refresh_status()
            launch(self)
        elif self.local_powered_raw:
            self.refresh_status()
            self._launch_local_powered(self.values,self.status)
        else:
            self.integrate_into(self.pairs)
            self.reduce_into()
        self.output_contract.run(self.status)
        if self.evaluator.is_discs:
            self._record_disc_value_status()
        return self.values

    def update_device(self,local_queries,supports,*,query_first=0):
        """Snapshot same-type queries/supports and rebuild the retained adjacency."""
        self.neighbors.update(local_queries,supports,query_first=query_first)
        if self.evaluator.is_discs:
            self.status.zero_()
            self._disc_has_auxiliary=False
            self._disc_new_value_status=False
        if hasattr(self,'launched'):self.launched=False
        return self

    def _contact_sides(self):
        ev=self.evaluator
        if ev.is_discs:
            if ev.device_search.periodic_images:
                raise NotImplementedError('periodic disc contact requires rigid_contact_device with world positions')
            return None
        sides = getattr(ev.geometry, 'boundary_sides', None)
        if ev.boundary_edges and ev.device_search.periodic_images and not ev.device_search.spanning_polygon:
            raise NotImplementedError('compact periodic polygon contact requires rigid_contact_device with world positions')
        if not ev.boundary_edges:
            if sides is None:
                raise NotImplementedError('triangle mesh contact requires explicitly authored exterior boundary_sides')
            if ev.device_search.periodic_images:
                raise NotImplementedError('periodic triangle mesh contact requires image-aware exterior sides')
        return sides

    def contact_device(self,distance,normal,feature,*,solid_support=None):
        """Write closest-contact results in geometry coordinates to caller-owned arrays.

        Distance is positive in fluid. Normal points into fluid. Feature is the
        disc row, polygon edge index or triangle boundary_sides row. The lowest
        row wins ties. The action scans the boundary independently of support
        adjacency. Triangles require explicit exterior sides and nonperiodic search.
        Spanning polygons use the authored physical sides across the periodic cut.
        Optional bool solid_support is true for positive-measure solid overlap
        (signed distance < support), including queries inside solid. A fluid
        tangent is false. For discs the sign and flag refer to the selected circle.
        """
        ev = self.evaluator
        sides = self._contact_sides()
        from .device_buffers import reject_output_overlap
        from ._device_polygon import contact_kernel
        n=self.query_count
        require_array(distance,(n,),ev.api.real,ev.device,'contact distance')
        require_array(normal,(n,),ev.api.vec,ev.device,'contact normal')
        require_array(feature,(n,),wp.int32,ev.device,'contact edge')
        if solid_support is not None:
            require_array(solid_support,(n,),wp.bool,ev.device,'solid support')
        outputs=(distance,normal,feature)+((solid_support,) if solid_support is not None else ())
        for i,out in enumerate(outputs):
            reject_output_overlap(out,(self,ev,self.neighbors,ev.geometry,ev.device_search),outputs[:i])
        if ev.is_discs:
            from ._disc_contact import kernels
            status=self._disc_contact_status
            new_value=self._prepare_disc_auxiliary(status)
            contact = kernels(ev.precision,outside=ev.disc_exterior)
            if n:
                wp.launch(contact.local,n,inputs=[self.q,self.h,ev.geometry.centers,ev.geometry.radii,
                          status,distance,normal,feature,solid_support],device=ev.device)
                wp.launch(contact.gate_local,n,inputs=[status,distance,normal,feature,solid_support],
                          device=ev.device)
            self._compose_disc_status(1,new_value)
        elif ev.device_search.spanning_polygon:
            from ._device_periodic_contact import local_contact_kernel
            self.refresh_status()
            if n:
                wp.launch(local_contact_kernel(ev.precision), n, inputs=[self.q,self.h,ev.facets,
                          ev.geometry.cut_chart,ev.geometry.seam_marks,ev.geometry.solid=='outside',
                          self.status,distance,normal,feature,solid_support],device=ev.device)
        else:
            self.refresh_status()
            if n:
                wp.launch(contact_kernel(ev.precision,sides is not None),n,inputs=[self.q,self.h,ev.facets,
                          sides,ev.geometry.guard_pivots,getattr(ev.geometry,'solid','inside')=='outside',
                          self.status,distance,normal,feature,solid_support],device=ev.device)
        return distance,normal,feature

    def rigid_contact_device(self,distance,world_normal,feature,*,world_point=None,wall_velocity=None,
                             linear_velocity,angular_velocity,body_id,status,body_ids=None,solid_support=None,
                             additional_bodies=(),world_positions=None,source_translation=None,body_frame=None):
        """World hit, unit normal and physical velocity at the nearest rigid surface.

        linear_velocity is the world velocity of the search frame's origin (2,).
        angular_velocity (1,) is positive counterclockwise. body_id is the
        caller's body label. Optional world_point, wall_velocity, body_ids and
        solid_support receive one entry per query. All outputs are caller-owned. Invalid inputs or stale
        geometry set status and invalidate every output. Compact discs and
        explicitly sided finite triangle meshes allow periodic axes when
        the rotated body lies strictly within a half-period of the frame origin. Supply (N,2) world_positions for periodic
        contact; world_point is returned in each particle's original image.

        To consider more finite bodies, pass (batch, body_id, linear_velocity,
        angular_velocity) tuples in additional_bodies and their common (N,2)
        world_positions. Each batch uses the same
        world particle grid and query window with its own frame. Smallest absolute
        distance wins, then lowest body_id, then the original feature tie rule.
        Signed distance and solid_support refer to the selected body.

        For contact without a separate body search, supply a body_frame tuple
        (Geometry, centre, rotation) for the first body, or use such tuples in
        place of batches in additional_bodies. The common batch supplies the
        world grid, query window, domain and supports. The world positions must
        match that window. Frame arrays are typed (2,) and (2,2) device inputs.
        Optional source_translation (N, vec3/vec3d)
        returns the chosen compact image's world translation relative to its
        frame origin, in the original query coordinates. It is zero without
        periodicity. Spanning tiles do not have this compact image output.
        """
        from ._device_rigid_contact import launch
        return launch(self,distance,world_normal,feature,world_point,wall_velocity,linear_velocity,
                      angular_velocity,body_id,status,body_ids,solid_support,additional_bodies,world_positions,
                      source_translation,body_frame)

    def rigid_body_gradient_device(self,values,out,*,element_body_ids,centres,packing,status,mode='forward'):
        """Contract integrated kernel gradients with planar rigid controls.

        Each body's row contains (Gx, Gy, T), where G is the integrated query
        gradient (L^-1) and T is its moment about the source-image body centre
        (dimensionless). Pair contributions are reduced into this row before
        contraction. ``forward`` takes (B,3) controls, ``transpose`` takes
        (N,) query weights, and ``quadratic`` takes a (B,3) diagonal metric.
        Outputs are (N,), (B,3), and (N,), respectively. Packing is a typed
        device scalar multiplying each row. Element body IDs are nondecreasing.
        Currently implemented for Wendland triangle areas in world coordinates,
        including compact periodic images.
        """
        from ._device_rigid_gradient import launch
        return launch(self,values,out,element_body_ids,centres,packing,status,mode)

    def rigid_body_gradient_moments_device(self,direction,out,*,element_body_ids,centres,packing,status,
                                           body,query_first=0):
        """Write one body's gradient and affine gradient in a query window.

        Each caller-owned row is (Gx, Gy, T_G, Ax, Ay, T_A). A integrates
        (direction · (solid_point - query)) times the kernel gradient.
        Both moments use the source-image centre and are summed over the
        body's images. G has units L^-1 and A has the units of direction.
        The corresponding moments gain one power of L. Inputs are typed
        device arrays as for rigid_body_gradient_device. The body ID and
        first query row are static integers. The output shape (count,6)
        selects the window size. No moments are retained by the batch.
        """
        from ._device_rigid_gradient import launch_moments
        return launch_moments(self,direction,out,element_body_ids,centres,packing,status,body,query_first)

    def rigid_morris_moments_device(self,out,*,element_body_ids,body_ids,normals,original_positions,
                                    source_translation,packing,contact_status,status,query_first=0):
        """Write a window of Morris moments for selected rigid contacts.

        Each row holds packed total occupancy, selected image occupancy,
        the two first moments of the Morris profile, and its second moment
        along the supplied normal. Occupancies are dimensionless. The first
        moments have units L^-1 and the second moment is dimensionless.
        Contact body IDs, normals and source translations follow the world
        contact action. The window holds only caller-owned (count,5) results.
        Currently implemented for Wendland triangle areas in world coordinates.
        """
        from ._device_rigid_morris import launch
        return launch(self,out,element_body_ids,body_ids,normals,original_positions,source_translation,
                      packing,contact_status,status,query_first)

    def sector_area_device(self,axes,half_angles,out,*,_action_status=None):
        """Solid area in each support sector, units L^2.

        The sector is centred on a supplied planar axis, with half-angle in
        [0,pi]. Zero/full sectors permit a zero axis. Outputs are caller-owned;
        no clipped polygons, angular intervals or contact cache are retained.
        """
        ev=self.evaluator
        from .device_buffers import reject_output_overlap
        n=self.query_count
        require_array(axes,(n,),ev.api.vec,ev.device,'sector axes')
        require_array(half_angles,(n,),ev.api.real,ev.device,'sector half angles')
        require_array(out,(n,),ev.api.real,ev.device,'sector area')
        reject_output_overlap(out,(self,ev,self.neighbors,ev.geometry),(axes,half_angles))
        status=self.status
        if _action_status is not None:
            status=_action_status
            require_array(status,(1,),wp.int32,ev.device,'sector status')
            reject_output_overlap(status,(self,ev,self.neighbors,ev.geometry),(axes,half_angles,out))
            wp.copy(status,self.neighbors.status)
            self.refresh_status(status)
        elif ev.is_discs:
            status=self._disc_sector_status
            new_value=self._prepare_disc_auxiliary(status)
        else:
            self.refresh_status()
        if ev.is_discs:
            from ._disc_sector import kernels
            api=kernels(ev.precision,ev.device_search.periodic_images,outside=ev.disc_exterior)
            if n:wp.launch(api.sector,n,inputs=[self.q,self.h,ev.geometry.centers,ev.geometry.radii,
                            self.offsets,self.pe,self.shifts,axes,half_angles,status,out],device=ev.device)
            if n:wp.launch(api.gate,n,inputs=[out,status],device=ev.device)
            if _action_status is None:self._compose_disc_status(2,new_value)
        elif ev.boundary_edges:
            from ._device_polygon import kernels
            search=ev.device_search
            mode='spanning' if search.spanning_polygon else ('compact' if search.periodic_polygon else 'none')
            if n:wp.launch(kernels(ev.precision,mode).sector,n,inputs=[self.q,self.h,ev.facets,
                            getattr(ev.geometry,'cut_chart',None),search.frame_rotation,search.periodic,search.qmin,search.qmax,axes,half_angles,
                            ev.geometry.solid=='outside',status,out],device=ev.device)
            if n:wp.launch(kernels(ev.precision).gate_sector,n,inputs=[out,status],device=ev.device)
        else:
            from ._triangle_direct import sector_kernels
            api=sector_kernels(ev.precision)
            if n:wp.launch(api.sector,n,inputs=[ev.geometry.elements,self.q,self.h,self.offsets,self.pe,self.shifts,
                            axes,half_angles,status,out],device=ev.device)
            if n:wp.launch(api.gate,n,inputs=[out,status],device=ev.device)
        return out

    def merge_directional_speed_device(self, axes, out, *, distance=None):
        """Max with the solid's directional supremum in each query support.

        Each axis is a velocity in the search frame. The solid speed is the
        supremum of its absolute projection on unit rays from the query into
        the solid. Polygon calls also borrow current signed contact distances
        (positive in fluid) to distinguish queries already inside the solid.
        """
        ev = self.evaluator
        if ev.geometry.dimension != 2:
            raise NotImplementedError('directional speed requires 2D geometry')
        from .device_buffers import reject_output_overlap
        n = self.query_count
        require_array(axes, (n,), ev.api.vec, ev.device, 'velocity axes')
        require_array(out, (n,), ev.api.real, ev.device, 'directional speed')
        inputs = (axes,)
        if ev.boundary_edges:
            require_array(distance, (n,), ev.api.real, ev.device, 'polygon contact distance')
            inputs += (distance,)
        reject_output_overlap(out, (self, ev, self.neighbors, ev.geometry, ev.device_search), inputs)
        if not n:
            return out

        # Preserve a failed analytic value action, including the disc's
        # request-specific guards. Search or geometry changes still invalidate it.
        self.refresh_geometry_status(self.status)
        common = [self.offsets, self.pe, self.shifts, axes]
        if ev.is_discs:
            from ._disc_sector import kernels
            action = kernels(ev.precision, ev.device_search.periodic_images,outside=ev.disc_exterior).directional
            args = [self.q, self.h, ev.geometry.centers, ev.geometry.radii, *common]
        elif ev.boundary_edges:
            from ._device_polygon import kernels
            image_mode = 'spanning' if ev.device_search.spanning_polygon else 'none'
            action = kernels(ev.precision, image_mode).directional
            args = [self.q, self.h, ev.facets, getattr(ev.geometry, 'cut_chart', None),
                    *common, distance, ev.geometry.solid == 'outside']
        else:
            from ._triangle_direct import sector_kernels
            action = sector_kernels(ev.precision).directional
            args = [ev.geometry.elements, self.q, self.h, *common]
        wp.launch(action, n, inputs=[*args, self.status, out], device=ev.device)
        return out

    def check(self):
        """Explicit synchronizing device-update diagnostic, outside hot actions."""
        if not self.evaluator.is_discs:self.refresh_status()
        self.neighbors.check()
        code=int(self.status.numpy()[0])
        if self.evaluator.is_discs and code:
            from ._disc_evaluate import disc_status_error
            raise ValueError(disc_status_error(code) or 'invalid disc action inputs or result')
        if code:raise ValueError('invalid device field/material coefficients')
        return self

    def _record_disc_value_status(self):
        if self._disc_has_auxiliary:
            wp.copy(self._disc_value_status,self.status)
            self._compose_disc_status(0,True)
        else:
            self._disc_new_value_status=True

    def _prepare_disc_auxiliary(self,status):
        new_value=self._disc_new_value_status
        if new_value:
            wp.copy(self._disc_value_status,self.status)
            self._disc_new_value_status=False
        self._disc_has_auxiliary=True
        self.refresh_status(status)
        return new_value

    def _compose_disc_status(self,current,new_value):
        wp.launch(_disc_composite_status,1,inputs=[self._disc_action_status,self.query_generation,
                  self._disc_status_generation,current,new_value,self.status],
                  device=self.evaluator.device)

    def refresh_status(self,status=None):
        if status is None:status=self.status
        if self.evaluator.is_discs:wp.copy(status,self.neighbors.status)
        if self.sparse and self.evaluator.status_source is not self.evaluator.geometry_status:
            wp.copy(status,self.neighbors.status)
            wp.launch(_join_status,1,inputs=[self.evaluator.status_source,status],device=self.evaluator.device)
        self.refresh_geometry_status(status)

    def refresh_geometry_status(self,status):
        from ._device_lifetime import environment_status
        n=self.neighbors;s=n.search
        coefficient_geometry=getattr(getattr(self,'owner',None),'coefficient_geometry_generation',n.geometry_generation)
        wp.launch(environment_status,1,inputs=[s.geometry.generation,n.geometry_generation,s.generation,n.search_generation,
                  coefficient_geometry,status],device=self.evaluator.device)

    def numpy(self):
        return self.values.numpy()
