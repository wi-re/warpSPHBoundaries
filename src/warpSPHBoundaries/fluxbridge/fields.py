"""Element-local polynomial fields and device contractions for the FluxBridge frontend.

Straight simplices support exact rational P0–P3 basis construction. Products
are algebraic through total degree nine. Coefficients are physical monomials
in position - geometry.origins (the 2D triangle centroid); device consumers
translate weights once relative to that origin for each query.
"""
from functools import lru_cache
from itertools import product
from math import comb, factorial, prod
import warp as wp
from ._static_array import static_array
from .contract import Request,monomials
from .evaluate import Evaluator,Batch
from .geometry import queries_and_supports,adjacency
from .wp_func import functions
from .field_plan import PolynomialField
from .device_buffers import require_array,reject_output_overlap
from ._device_actions import kernels as action_kernels

wp.set_module_options({"enable_backward":False,"fuse_fp":False})
CACHED_TRANSPOSE_BLOCK = 256


@lru_cache(None)
def field_functions(precision):
    """Ordinary scalar weights shared by every output and physical transpose."""
    api=functions(precision)
    real,vec=api.real,api.vec
    power=api.power

    @wp.func
    def weight_row(queries: wp.array(dtype=vec),supports: wp.array(dtype=real),
                pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),
                origins: wp.array(dtype=vec),moments: wp.array2d(dtype=real),
                terms: wp.array2d(dtype=int),factors: wp.array(dtype=real),
                offsets: wp.array(dtype=int),relative: wp.array(dtype=vec),out: wp.array2d(dtype=real),row: int,a: int):
        qi=pq[row]
        delta=queries[qi]-shifts[row]-origins[pe[row]]
        if a==0:relative[row]=delta
        total=real(0.0)
        residual=real(0.0)
        for t in range(offsets[a],offsets[a+1]):
            value=factors[t]*moments[row,terms[t,1]]
            for j in range(3):
                value=value*power(delta[j],terms[t,2+j])
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[row,a]=total+residual

    @wp.func
    def contract_row(weights: wp.array2d(dtype=real),pe: wp.array(dtype=int),
                 coefficients: wp.array3d(dtype=real),out: wp.array2d(dtype=real),row: int,col: int):
        total=real(0.0)
        residual=real(0.0)
        for a in range(weights.shape[1]):
            value=coefficients[pe[row],a,col]*weights[row,a]
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[row,col]=total+residual

    @wp.func
    def transpose_sum(weights: wp.array2d(dtype=real),pq: wp.array(dtype=int),
                  reverse: wp.array(dtype=int),begin: int,end: int,stride: int,
                  loads: wp.array2d(dtype=real),volumes: wp.array(dtype=real),a: int,c: int):
        total=real(0.0)
        residual=real(0.0)
        for k in range(begin,end,stride):
            row=reverse[k]
            qi=pq[row]
            value=volumes[qi]*loads[qi,c]*weights[row,a]
            new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        return total+residual
    @wp.kernel
    def weights_resident(queries: wp.array(dtype=vec),supports: wp.array(dtype=real),
                pq: wp.array(dtype=int),pe: wp.array(dtype=int),shifts: wp.array(dtype=vec),
                origins: wp.array(dtype=vec),moments: wp.array2d(dtype=real),
                terms: wp.array2d(dtype=int),factors: wp.array(dtype=real),
                offsets: wp.array(dtype=int),relative: wp.array(dtype=vec),out: wp.array2d(dtype=real),status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
        row,a=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:weight_row(queries,supports,pq,pe,shifts,origins,moments,terms,factors,offsets,relative,out,row,a)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[row,a]=value
            if a==0:relative[row]=vec(real(0.0))

    @wp.kernel
    def contract_resident(weights: wp.array2d(dtype=real),pe: wp.array(dtype=int),
                 coefficients: wp.array3d(dtype=real),out: wp.array2d(dtype=real),status: wp.array(dtype=int),live: wp.array(dtype=wp.int64)):
        row,col=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:contract_row(weights,pe,coefficients,out,row,col)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[row,col]=value

    @wp.kernel
    def transpose_resident(weights: wp.array2d(dtype=real),pq: wp.array(dtype=int),
                  reverse: wp.array(dtype=int),offsets: wp.array(dtype=int),
                  loads: wp.array2d(dtype=real),volumes: wp.array(dtype=real),out: wp.array3d(dtype=real),status: wp.array(dtype=int)):
        ei,a,c=wp.tid()
        if status[0]==0:
            out[ei,a,c]=transpose_sum(weights,pq,reverse,offsets[ei],offsets[ei+1],1,loads,volumes,a,c)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            out[ei,a,c]=value

    @wp.kernel(module="unique", enable_backward=False)
    def transpose_block(weights: wp.array2d(dtype=real), pq: wp.array(dtype=int),
                        reverse: wp.array(dtype=int), offsets: wp.array(dtype=int),
                        loads: wp.array2d(dtype=real), volumes: wp.array(dtype=real),
                        out: wp.array3d(dtype=real), status: wp.array(dtype=int)):
        element, coefficient, component, lane = wp.tid()
        partial = real(wp.nan)
        if status[0] == 0:
            partial = transpose_sum(weights, pq, reverse, offsets[element] + lane,
                                    offsets[element + 1], wp.block_dim(), loads, volumes,
                                    coefficient, component)
        total = wp.tile_sum(wp.tile(partial))
        value = total[0]
        if lane == 0:
            out[element, coefficient, component] = value

    return weights_resident,contract_resident,transpose_resident,transpose_block


@lru_cache(None)
def reference_offsets(precision):
    """Bernstein weights already match the pack; retain physical affine offsets."""
    api=functions(precision);real,vec=api.real,api.vec
    @wp.kernel(module='unique',enable_backward=False)
    def offsets(queries:wp.array(dtype=vec),pq:wp.array(dtype=int),pe:wp.array(dtype=int),
                shifts:wp.array(dtype=vec),origins:wp.array(dtype=vec),relative:wp.array(dtype=vec),
                status:wp.array(dtype=int),live:wp.array(dtype=wp.int64)):
        row=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:relative[row]=queries[pq[row]]-shifts[row]-origins[pe[row]]
        else:relative[row]=vec(real(0))
    return offsets


@lru_cache(None)
def inplace_weights(precision,degree):
    from ._device_differential import translation_function
    translate=translation_function(precision,degree);api=functions(precision);real,vec=api.real,api.vec
    @wp.kernel(module='unique',enable_backward=False)
    def weights(q:wp.array(dtype=vec),pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                origins:wp.array(dtype=vec),moments:wp.array2d(dtype=real),status:wp.array(dtype=int),live:wp.array(dtype=wp.int64),
                before:wp.array(dtype=wp.int64),after:wp.array(dtype=wp.int64)):
        row=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:
            if before[0]!=after[0]:translate(moments,row,0,moments.shape[1],q[pq[row]]-shifts[row]-origins[pe[row]])
        else:
            value=real(0)
            if status[0]!=0:value=real(wp.nan)
            for a in range(moments.shape[1]):moments[row,a]=value
    return weights


class FieldEvaluator:
    def __init__(self,field,*,derivative=(),kernel="w2",precision="float64",device="cpu",compact=True,search=None,differential=False,hessian=False):
        if not isinstance(derivative,(tuple,list)):raise ValueError('derivative axes must be static Python tuples or lists')
        if type(differential) is not bool or type(hessian) is not bool:raise ValueError('differential/hessian flags must be boolean metadata')
        if hessian and not differential:raise ValueError('hessian requires differential=True')
        if differential and (derivative or not getattr(field.geometry,'device_resident',False)):
            raise NotImplementedError('differential batches require typed device triangles and no separate derivative')
        self.reference=getattr(field,'coordinates','physical') in ('barycentric','bernstein')
        if self.reference and (derivative or differential):
            raise NotImplementedError('material-reference fields currently support values and coefficient loads; physical derivative requests require a coordinate transform')
        self.differential=bool(differential);self.hessian=bool(hessian)
        self.derivatives=((),(0,),(1,))+(((0,0),(0,1),(1,1)) if hessian else ()) if differential else (tuple(derivative),)
        if not isinstance(field,PolynomialField):raise ValueError('requires a typed PolynomialField')
        self.field=field
        if getattr(field,'device_resident',False) and (field.geometry.precision!=precision or field.geometry.device!=wp.get_device(device)):
            raise ValueError('field evaluator dtype/device must match device geometry/coefficients')
        self.alphas=monomials(field.geometry.dimension,field.degree)
        self.polygon = getattr(field.geometry,'boundary_edges',False)
        self.disc_field = getattr(field.geometry,'is_discs',False)
        if self.polygon and field.degree and getattr(search, 'periodic_images', False):
            if search.spanning_polygon or field.geometry.solid != 'inside':
                raise NotImplementedError('this periodic polygon field requires an authored image-field convention')
            if field.degree >= 2 and kernel != 'w2':
                raise NotImplementedError('compact periodic quadratic and cubic polygon fields require Wendland C2')
            if field.degree > 3:
                raise NotImplementedError('compact periodic polygon fields support degrees zero through three')
        if self.polygon and field.degree > 3 and (derivative or differential):
            raise NotImplementedError('polygon derivatives above cubic degree are unqualified')
        require_array(field.coefficients,(1 if self.polygon else field.geometry.element_count,len(self.alphas),prod(field.shape)),
                      (field.geometry.radii.dtype if self.disc_field else field.geometry.elements.dtype),field.geometry.device,'field snapshot coefficients')
        require_array(field.status,(1,),wp.int32,field.geometry.device,'field snapshot status')
        self.evaluator=Evaluator(field.geometry,[Request(a,ds) for ds in self.derivatives for a in self.alphas],kernel=kernel,precision=precision,device=device,compact=compact,search=search,_polygon_field=self.polygon)
        ev=self.evaluator
        self.local_constant = (ev.direct and field.degree == 0 and not self.reference
                               and not differential and not search.framed)
        if not self.local_constant and not (self.polygon or self.disc_field):
            ev._require_staged()
        if self.reference:
            from ._device_differential import compact_plan
            from ._device_material_integration import kernels as material_integration
            compact_plan(ev)
            ev.scales.zero_()
            self.integration=material_integration(precision,field.degree,kernel,bernstein=True,homogeneous=True)
            self.cap_series=self.integration.prepare_series(ev.device)
            if self.integration.workspace_columns is not None:ev.width=self.integration.workspace_columns
        self.coefficient_generation=wp.zeros(1,dtype=wp.int64,device=ev.device)
        self.coefficient_geometry_generation=wp.clone(field.geometry_generation,requires_grad=False)
        self.components=prod(field.shape)
        self.origins=wp.clone(field.origins,requires_grad=False) if self.polygon else field.origins
        self.coefficients=wp.clone(field.coefficients,requires_grad=False)
        self.normalize_reference_coefficients()
        self.coefficient_status=wp.clone(field.status,requires_grad=False)
        ev.status_source=self.coefficient_status
        if self.polygon or self.disc_field:
            self.static_bytes=ev.static_bytes+sum(a.capacity for a in (
                self.origins,self.coefficients,self.coefficient_status,self.coefficient_generation,
                self.coefficient_geometry_generation))
            return
        if not self.local_constant and (self.differential or not self.reference):
            from ._device_differential import compact_plan
            compact_plan(ev)
        terms=[]; factors=[]
        ids={a:i for i,a in enumerate(self.alphas)}
        for i,a in enumerate(() if self.reference else self.alphas):
            for beta in product(*(range(t+1) for t in a)):
                terms.append([i,ids[beta]]+[x-y for x,y in zip(a,beta)]+[0]*(3-len(a)))
                factors.append(prod(comb(x,y) for x,y in zip(a,beta)))
        self.terms=static_array(terms,dtype=int,device=ev.device).reshape((len(terms),5))
        self.factors=static_array(factors,dtype=ev.api.real,device=ev.device)
        offsets=[] if self.reference else [0]
        for alpha in (() if self.reference else self.alphas):offsets.append(offsets[-1]+prod(a+1 for a in alpha))
        self.term_offsets=static_array(offsets,dtype=int,device=ev.device)
        (self.resident_weight_kernel,self.resident_contract_kernel,self.resident_transpose_kernel,
         self.block_transpose_kernel)=field_functions(precision)
        if self.reference:self.resident_weight_kernel=reference_offsets(precision)
        self.static_bytes=ev.static_bytes+sum(a.capacity for a in (self.terms,self.factors,self.origins,self.coefficients,self.term_offsets,self.coefficient_generation,self.coefficient_geometry_generation))
        if self.reference:self.static_bytes+=self.cap_series.capacity

    def normalize_reference_coefficients(self):
        if getattr(self.field,'coordinates','physical')=='barycentric' and self.coefficients.size:
            from ._device_fields import reference_pack_kernel
            wp.launch(reference_pack_kernel(self.evaluator.precision,self.field.degree,self.field.degree),
                      self.coefficients.shape,inputs=[self.coefficients,self.coefficients,0],device=self.evaluator.device)

    def update_coefficients_device(self,coefficients):
        """Copy a same-layout selected-dtype coefficient snapshot without allocation.

        Degree, geometry and field shape are immutable; recompile to change them.
        Completed weights remain independent of coefficients. The caller validates
        physical coefficients; material models require their own recompilation.
        """
        ev=self.evaluator
        require_array(coefficients,self.coefficients.shape,ev.api.real,ev.device,"coefficients")
        from ._device_lifetime import advance
        wp.launch(advance,1,inputs=[self.coefficient_generation],device=ev.device)
        wp.copy(self.coefficient_geometry_generation,ev.geometry.generation)
        wp.copy(self.coefficients,coefficients)
        self.normalize_reference_coefficients()
        if hasattr(self,'coefficient_status'):
            from ._device_geometry import coefficient_guard
            wp.copy(self.coefficient_status,ev.geometry_status)
            if self.polygon:
                wp.launch(coefficient_guard(ev.precision),(1,1,2),inputs=[self.origins.reshape((1,1,2)),self.coefficient_status],device=ev.device)
            if coefficients.size:wp.launch(coefficient_guard(ev.precision),coefficients.shape,inputs=[coefficients,self.coefficient_status],device=ev.device)

    def prepare(self,queries,supports,*,neighbors=None,exhaustive=False,periods=None):
        raise ValueError('host query preparation is removed; use prepare_device with typed queries/supports and pair_capacity')

    def evaluate(self,queries,supports,**kwargs):
        batch=self.prepare(queries,supports,**kwargs)
        batch.launch()
        return batch.numpy().reshape((len(batch.queries),)+self.field.shape)

    def prepare_device(self,local_queries,supports,*,pair_capacity,transpose=False):
        if type(transpose) is not bool:raise ValueError('transpose must be boolean preparation metadata')
        if self.disc_field:
            from ._disc_field import DiscFieldBatch
            q,h,neighbors=self.evaluator._device_inputs(local_queries,supports,pair_capacity,
                                                        build_reverse=transpose and not self.evaluator.disc_exterior)
            return DiscFieldBatch(self,neighbors,transpose=transpose).update_device(q,h)
        if self.polygon:
            from ._polygon_field import PolygonFieldBatch
            q,h,neighbors=self.evaluator._device_inputs(local_queries,supports,pair_capacity,build_reverse=False)
            return PolygonFieldBatch(self,neighbors,transpose=transpose).update_device(q,h)
        q,h,neighbors=self.evaluator._device_inputs(local_queries,supports,pair_capacity,build_reverse=not self.differential or transpose)
        return FieldBatch(self,neighbors,transpose=transpose).update_device(local_queries,supports)

    def prepare_streamed_device(self,queries,supports,*,query_capacity,pair_capacity,transpose=False):
        """Prepare bounded reusable windows; all numerical work stays on device."""
        if type(transpose) is not bool:raise ValueError('transpose must be boolean metadata')
        from .streaming import ResidentStream
        return ResidentStream(self,queries,supports,query_capacity=query_capacity,pair_capacity=pair_capacity,transpose=transpose)

    def iter_evaluate(self,queries,supports,**options):
        from .streaming import iter_evaluate
        return iter_evaluate(self,queries,supports,**options)

    def evaluate_streamed(self,queries,supports,**options):
        from .streaming import evaluate_streamed
        return evaluate_streamed(self,queries,supports,**options)


class FieldBatch(Batch):
    def __init__(self,owner,neighbors,*,transpose=False):
        if (not owner.differential or transpose) and not getattr(neighbors,'build_reverse',True):
            raise ValueError('transpose-capable field batches require reverse CSR')
        self.cache_weights=bool(transpose or owner.reference)
        self.local_values=not owner.differential and not self.cache_weights
        workspace_count=neighbors.pair_capacity if owner.reference else None
        moment_columns=len(owner.alphas)*len(owner.derivatives)+int(owner.reference)
        if owner.local_constant:
            workspace_count = 0
        elif owner.differential or self.local_values:
            from ._device_differential import workspace_budget,uses_channels
            ev=owner.evaluator
            channels=owner.differential and uses_channels(owner)
            if channels:moment_columns=2*len(owner.alphas)
            per_worker=(ev.width+moment_columns)*wp.types.type_size_in_bytes(ev.api.real)
            workspace_count=min(neighbors.pair_capacity,max(1,workspace_budget(ev.device)//per_worker))
            if ev.device.is_cuda:
                workspace_count=min(workspace_count,ev.device.sm_count*512)
                if channels:
                    block=32 if owner.field.degree==9 else 256
                    # Grouped launches already drop incomplete worker blocks.
                    # Omit those unused rows and keep columns block-aligned.
                    if workspace_count>=block:workspace_count=workspace_count//block*block
        super().__init__(owner.evaluator,neighbors,columns=owner.components*len(owner.derivatives),
                         retain_pairs=not (owner.local_constant and self.local_values),
                         workspace_count=workspace_count,value_columns=owner.components,
                         transpose_workspace=(owner.differential or self.local_values) and owner.evaluator.device.is_cuda)
        self.owner=owner
        self.differential_transpose=bool(owner.differential and transpose)
        self.launched=False
        moment_shape=(self.count if workspace_count is None else workspace_count,moment_columns)
        if owner.local_constant and self.cache_weights:
            moment_shape = (self.count, 1)
        transposed=(owner.differential or self.local_values) and self.evaluator.device.is_cuda
        self.moments_storage=wp.empty(moment_shape[::-1] if transposed else moment_shape,dtype=self.evaluator.api.real,device=self.evaluator.device)
        self.moments=self.moments_storage.transpose() if transposed else self.moments_storage
        if owner.reference:
            self.moment_values=wp.array(ptr=self.moments.ptr,shape=(self.count,len(owner.alphas)),strides=self.moments.strides,dtype=self.evaluator.api.real,device=self.evaluator.device)
            self.field_weights=self.moment_values
        elif self.cache_weights:
            self.field_weights=self.moments
        else:
            self.field_weights=wp.empty((0,0),dtype=self.evaluator.api.real,device=self.evaluator.device)
        self.field_relative=wp.empty(self.count if owner.reference else 0,dtype=self.evaluator.api.vec,device=self.evaluator.device)
        if owner.local_constant:
            from ._triangle_direct import groups, kernels
            from ._triangle_bound import field_kernel

            ev = self.evaluator
            ((kind, entries),) = groups(ev.requests)
            self.constant_pairs = kernels(ev.precision, ev.kernel, kind, entries).pairs
            if self.local_values:
                self.constant_forward, _, self.component_tile = field_kernel(
                    ev.precision, ev.kernel, kind, entries, owner.components, False)
                self.transpose_lanes = 32 if ev.device.is_cuda else 1
                _, self.constant_transpose, _ = field_kernel(
                    ev.precision, ev.kernel, kind, entries, owner.components, True, self.transpose_lanes)
        elif self.local_values:
            from ._device_differential import kernels as value_kernels,transpose_kernels
            self.value_api=value_kernels(self.evaluator.precision,owner.components,1,False)
            self.value_transpose_api=transpose_kernels(self.evaluator.precision,owner.components,1,False,owner.field.degree,local_reduction=not self.evaluator.device.is_cuda)
            self.empty_loads=wp.empty(0,dtype=self.evaluator.api.real,device=self.evaluator.device)
            self.transpose_residual=wp.empty((0,0,0),dtype=self.evaluator.api.real,device=self.evaluator.device)
        self.transpose_status=wp.zeros(1,dtype=int,device=self.evaluator.device)
        self.transpose_launched=False
        self.moments_generation=wp.full(0 if owner.differential else 1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.weights_generation=wp.full(0 if owner.differential else 1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.result_query_generation=wp.full(1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.result_coefficient_generation=wp.full(1,-1,dtype=wp.int64,device=self.evaluator.device)
        self.moments_status=wp.zeros(0 if owner.differential else 1,dtype=int,device=self.evaluator.device)
        self.weights_status=wp.zeros(0 if owner.differential else 1,dtype=int,device=self.evaluator.device)
        self.result_status=wp.zeros(1,dtype=int,device=self.evaluator.device)
        self.contracted=False
        self.transpose_guard=action_kernels(self.evaluator.precision).transpose
        self.reverse=neighbors.reverse;self.reverse_offsets=neighbors.reverse_offsets
        if owner.differential:
            from ._device_differential import initialize
            initialize(self)

    @property
    def bytes(self):
        extra=sum(getattr(self,name).capacity for name in ('gradient','hessian','laplacian','divergence','curl')) if self.owner.differential else 0
        return super().bytes+(0 if self.sparse else self.reverse.capacity+self.reverse_offsets.capacity)+self.moments_storage.capacity+(0 if self.owner.reference or self.cache_weights else self.field_weights.capacity)+self.field_relative.capacity+self.transpose_status.capacity+self.moments_generation.capacity+self.weights_generation.capacity+self.result_query_generation.capacity+self.result_coefficient_generation.capacity+self.moments_status.capacity+self.weights_status.capacity+self.result_status.capacity+extra+(self.transpose_residual.capacity if self.differential_transpose else 0)

    def integrate_into(self,out):
        if self.local_values:raise ValueError('retained field stages require prepare_device(..., transpose=True); use launch() for bounded values')
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        if self.owner.local_constant:
            ev = self.evaluator
            require_array(out, (self.count, 1), ev.api.real, ev.device, 'constant field weights')
            if out is not self.moments:
                reject_output_overlap(out, (self, ev, ev.geometry, self.neighbors))
            self.refresh_status()
            if self.count:
                wp.launch(self.constant_pairs, self.count, device=ev.device, inputs=[
                    ev.geometry.elements, self.q, self.h, self.pq, self.pe, self.shifts,
                    self.neighbors.live_count, self.status, out])
            return
        if self.owner.reference:
            if out is not self.moments:raise ValueError('material-reference integration requires its tagged moment buffer')
            ev=self.evaluator;api=self.owner.integration;self.refresh_status()
            if self.count:
                args=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts]
                wp.launch(api.integrate,self.count,inputs=args+[ev.plan,ev.scales,self.work,self.moments,self.moment_values,ev.geometry.elements,self.neighbors.live_count,self.status,0],device=ev.device,block_dim=api.block_dim)
                for name,block in (('finite_integrate',api.finite_block_dim),('reference_integrate',api.reference_block_dim),('exterior_integrate',api.reference_block_dim)):
                    kernel=getattr(api,name)
                    if kernel is not None:
                        inputs=args+[ev.geometry.elements,self.work,self.moments,self.neighbors.live_count,self.status,0]
                        if name!='finite_integrate':inputs.append(self.owner.cap_series)
                        wp.launch(kernel,self.count,inputs=inputs,device=ev.device,block_dim=block)
            return
        return super().integrate_into(out)

    def integrate(self):
        if self.local_values:raise ValueError('retained field stages require prepare_device(..., transpose=True); use launch() for bounded values')
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        self.transpose_launched=False
        self.weights_generation.fill_(-1)
        self.integrate_into(self.moments)
        wp.copy(self.moments_generation,self.query_generation)
        wp.copy(self.moments_status,self.status)

    def translate(self):
        if self.local_values:raise ValueError('retained field stages require prepare_device(..., transpose=True); use launch() for bounded values')
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        ev=self.evaluator; o=self.owner
        from ._device_lifetime import stage_status
        wp.launch(stage_status,1,inputs=[self.moments_status,self.query_generation,self.moments_generation,self.status],device=ev.device)
        self.refresh_geometry_status(self.status)
        if self.count and not o.local_constant:
            if o.reference:
                args=[self.q,self.pq,self.pe,self.shifts,o.origins,self.field_relative]
                wp.launch(o.resident_weight_kernel,self.count,inputs=args+[self.status,self.neighbors.live_count],device=ev.device)
            else:
                args=[self.q,self.pq,self.pe,self.shifts,o.origins,self.moments,self.status,self.neighbors.live_count,self.moments_generation,self.weights_generation]
                wp.launch(inplace_weights(ev.precision,o.field.degree),self.count,inputs=args,device=ev.device)
        wp.copy(self.weights_generation,self.moments_generation)
        wp.copy(self.weights_status,self.status)

    def contract(self):
        if self.local_values:raise ValueError('retained field stages require prepare_device(..., transpose=True); use launch() for bounded values')
        if self.owner.differential:raise NotImplementedError('use launch() for a fused differential action')
        ev=self.evaluator; o=self.owner
        from ._device_lifetime import stage_status
        wp.launch(stage_status,1,inputs=[self.weights_status,self.query_generation,self.weights_generation,self.status],device=ev.device)
        self.refresh_geometry_status(self.status)
        if ev.status_source is not None:
            from .evaluate import _join_status
            wp.launch(_join_status,1,inputs=[ev.status_source,self.status],device=ev.device)
        if self.count:
            args=[self.field_weights,self.pe,o.coefficients,self.pairs]
            wp.launch(o.resident_contract_kernel,self.pairs.shape,inputs=args+[self.status,self.neighbors.live_count],device=ev.device)
        self.reduce_into()
        self.output_contract.run(self.status)
        self.record_result(self.weights_generation)

    def record_result(self,query_generation):
        wp.copy(self.result_query_generation,query_generation)
        wp.copy(self.result_coefficient_generation,self.owner.coefficient_generation)
        wp.copy(self.result_status,self.status)
        self.contracted=True

    def launch(self,*,loads=None,volumes=None,coefficient_loads=None):
        """Evaluate fields, optionally sharing analytic work with physical transpose.

        Supply all three keyword arguments for a joint differential action.
        Both forward results and caller-owned coefficient loads are refreshed.
        """
        joint=loads is not None or volumes is not None or coefficient_loads is not None
        if joint and (not self.owner.differential or loads is None or volumes is None or coefficient_loads is None):
            raise ValueError('joint differential launch requires loads, volumes and coefficient_loads')
        if self.owner.differential:
            from ._device_differential import launch,launch_combined
            result=launch_combined(self,loads,volumes,coefficient_loads) if joint else launch(self)
            self.record_result(self.query_generation)
            return result
        if self.local_values:
            self.refresh_status();ev=self.evaluator;o=self.owner
            if o.local_constant and self.query_count:
                fields = o.coefficients.reshape((ev.geometry.element_count, o.components))
                result = self.values.reshape((self.query_count, 1, o.components))
                tiles = (o.components + self.component_tile - 1) // self.component_tile
                wp.launch(self.constant_forward, self.query_count * tiles, device=ev.device, inputs=[
                    ev.geometry.elements, ev.facets, ev.starts, self.q, self.h, self.offsets, self.pe, self.shifts,
                    fields, result, self.status])
            elif self.work.shape[0]:
                args=[self.evaluation_queries,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,ev.plan,ev.scales,self.work,self.moments,o.origins,o.terms,o.factors,o.term_offsets,o.coefficients,self.pairs,self.neighbors.live_count,self.status]
                wp.launch(self.value_api.contract,self.work.shape[0],inputs=args,device=ev.device)
            if not o.local_constant:
                self.reduce_into()
            self.output_contract.run(self.status)
            wp.copy(self.weights_generation,self.query_generation);wp.copy(self.weights_status,self.status)
            self.record_result(self.query_generation);self.launched=True;self.transpose_launched=False
            return self.values
        self.integrate()
        self.translate()
        self.contract()
        self.launched=True
        return self.values

    def transpose_device(self,loads,volumes,out):
        """Allocation-free physical coefficient transpose into caller-owned storage.

        Uses query state from the last launch. Default batches recompute weights;
        explicit cached batches reuse them. Call launch after changing inputs.
        This is physical assembly, not a VJP of geometry or integration.
        """
        if self.owner.differential:
            from ._device_differential import transpose_into
            return transpose_into(self,loads,volumes,out)
        ev=self.evaluator
        for name,array,shape in (("loads",loads,(self.query_count,self.owner.components)),
                                 ("volumes",volumes,(self.query_count,)),("coefficient loads",out,self.owner.coefficients.shape)):
            require_array(array,shape,ev.api.real,ev.device,name)
        reject_output_overlap(out,(self,self.owner,self.owner.field,ev,ev.plan,self.neighbors,ev.geometry,ev.device_search),(loads,volumes))
        # Device generations diagnose unavailable/stale weights even when
        # Python flags have not observed an independently replayed update graph.
        if not self.launched and not self.device_prepared:raise RuntimeError("launch the field batch before its physical transpose")
        self.refresh_status()
        wp.copy(self.transpose_status,self.status)
        from ._device_lifetime import validate
        wp.launch(validate,1,inputs=[self.query_generation,self.weights_generation,self.weights_status,self.transpose_status],device=ev.device)
        if self.query_count:
            wp.launch(self.transpose_guard,self.query_count,inputs=[loads,volumes,self.transpose_status],device=ev.device)
        if all(out.shape) and self.local_values and self.owner.local_constant:
            # Each element/component owns one reduction group, preserving a fixed sum order.
            components = self.owner.components
            elements = ev.geometry.element_count
            out.zero_()
            wp.launch(self.constant_transpose, elements * components * self.transpose_lanes,
                      device=ev.device, inputs=[ev.geometry.elements, ev.facets, ev.starts, self.q, self.h, self.pq, self.pe,
                      self.shifts, self.reverse, self.reverse_offsets,
                      loads.reshape((self.query_count, 1, components)), volumes, 1,
                      out.reshape((elements, components)), self.transpose_status])
            from ._triangle_local import kernels as local_kernels
            local = local_kernels(ev.precision, {'w2': 4, 'w4': 6, 'w6': 8}[ev.kernel])
            wp.launch(local.result_finite, out.size, inputs=[out.flatten(), self.transpose_status], device=ev.device)
            wp.launch(local.gate, out.size, inputs=[out.flatten(), self.transpose_status], device=ev.device)
        elif all(out.shape) and self.local_values:
            api=self.value_transpose_api;o=self.owner;values=api.Loads()
            values.interpolation=loads
            values.gradient=self.empty_loads.reshape((0,o.components,2))
            values.hessian=self.empty_loads.reshape((0,o.components,2,2))
            values.laplacian=self.empty_loads.reshape((0,o.components))
            values.divergence=self.empty_loads;values.curl=self.empty_loads
            if self.work.shape[0]:
                args=[self.q,self.h,ev.facets,ev.starts,self.pq,self.pe,self.shifts,ev.plan,ev.scales,self.work,self.moments,o.origins,o.terms,o.factors,o.term_offsets,self.reverse,self.reverse_offsets,values,volumes,out,self.transpose_residual,self.transpose_status]
                wp.launch(api.transpose,self.work.shape[0],inputs=args,device=ev.device)
            else:out.zero_()
            wp.launch(api.gate,out.shape,inputs=[out,self.transpose_status],device=ev.device)
        elif all(out.shape):
            args=[self.field_weights,self.pq,self.reverse,self.reverse_offsets,loads,volumes,out]
            # The capacity is known without reading device row lengths. Long
            # rows get one whole block per output, with a single final writer.
            block = CACHED_TRANSPOSE_BLOCK
            if self.owner.local_constant and ev.device.is_cuda and self.count >= block * out.shape[0]:
                wp.launch(self.owner.block_transpose_kernel, (*out.shape, block), block_dim=block,
                          inputs=args+[self.transpose_status], device=ev.device)
            else:
                wp.launch(self.owner.resident_transpose_kernel,out.shape,
                          inputs=args+[self.transpose_status],device=ev.device)
            if getattr(self.owner.field,'coordinates','physical')=='barycentric':
                from ._device_fields import reference_pack_kernel
                wp.launch(reference_pack_kernel(ev.precision,self.owner.field.degree,self.owner.field.degree),
                          out.shape,inputs=[out,out,0],device=ev.device)
        self.transpose_launched=True
        return out

    def check(self):
        super().check()
        if self.contracted:
            from ._device_lifetime import result_status
            wp.launch(result_status,1,inputs=[self.result_status,self.query_generation,self.result_query_generation,
                self.owner.coefficient_generation,self.result_coefficient_generation,self.status],device=self.evaluator.device)
            code=int(self.status.numpy()[0])
            if code==7:raise ValueError('stale field result: relaunch after query or coefficient updates')
            if code:raise ValueError('invalid retained field result: rerun the producing stages after valid updates')
        if self.transpose_launched and int(self.transpose_status.numpy()[0]):
            raise ValueError('stale field weights or invalid physical transpose inputs: relaunch after query updates; finite loads and nonnegative finite volumes required')
        return self

    def transpose(self,loads,volumes):
        raise ValueError('host field transpose is removed; use transpose_device with typed loads, volumes and caller-owned output')


def differential(field,queries,supports,*,hessian=False,**options):
    """Batched interpolation and kernel-derivative contractions.

    Gradient index order is [query, field components..., derivative axis].
    Vector divergence/curl differentiate W in the query coordinate. Typed device
    triangles use a shared union jet. The older host branch uses separate batches.
    """
    if getattr(field.geometry,'device_resident',False):
        pair_capacity=options.pop('pair_capacity',None)
        if pair_capacity is None:raise ValueError('device differential requires explicit pair_capacity')
        owner=FieldEvaluator(field,differential=True,hessian=hessian,**options)
        batch=owner.prepare_device(queries,supports,pair_capacity=pair_capacity)
        result=batch.launch()
        # Returned tensors own the asynchronous preparation/workspace lifetime.
        for array in result.values():array._fluxbridge_batch=batch
        return result
    raise ValueError('differential requires a typed device PolynomialField')
