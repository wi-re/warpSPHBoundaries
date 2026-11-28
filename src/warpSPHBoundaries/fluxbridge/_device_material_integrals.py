"""Requested A=int(D W), b=int(D us W), without expanded element products."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .contract import Request,monomials
from ._scratch import ScratchEvaluator
from ._device_material_direct import basis_function,DirectIntegrationBatch,translate_moments
from ._device_differential import compact_plan
from ._device_results import DeviceResults
from ._device_lifetime import result_status

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision,rd,p,prepared=False):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    mapping=wp.types.matrix(shape=(3,3),dtype=real)
    da=monomials(2,rd);ua=monomials(2,p);alphas=monomials(2,rd+p)
    dpoly=wp.types.vector(length=len(da),dtype=real);upoly=wp.types.vector(length=len(ua),dtype=real)
    resistance_basis=basis_function(precision,rd,True);velocity_basis=basis_function(precision,p,False)
    translate=translate_moments(precision,rd+p)
    indices=tuple(tuple(alphas.index((a[0]+b[0],a[1]+b[1])) for b in ua) for a in da)

    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual

    @wp.kernel(module='unique',enable_backward=False)
    def contract(q:wp.array(dtype=vec),h:wp.array(dtype=real),pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                 vertices:wp.array3d(dtype=real),D:wp.array4d(dtype=real),us:wp.array3d(dtype=real),Du:wp.array3d(dtype=real),moments:wp.array2d(dtype=real),
                 pairs:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int):
        slot=wp.tid();row=first+slot
        if row<pairs.shape[0]:
            for c in range(6):pairs[row,c]=real(0)
            if status[0]!=0:
                for c in range(6):pairs[row,c]=real(wp.nan)
            elif wp.int64(row)<live[0]:
                e=pe[row];qi=pq[row];support=h[qi]
                ux=(vertices[e,1,0]-vertices[e,0,0])/support;uy=(vertices[e,1,1]-vertices[e,0,1])/support
                vx=(vertices[e,2,0]-vertices[e,0,0])/support;vy=(vertices[e,2,1]-vertices[e,0,1])/support
                scale=wp.max(wp.max(wp.abs(ux),wp.abs(uy)),wp.max(wp.abs(vx),wp.abs(vy)))
                ux=ux/scale;uy=uy/scale;vx=vx/scale;vy=vy/scale;det=ux*vy-uy*vx
                gx=(vy/det)/scale;gy=(-vx/det)/scale;kx=(-uy/det)/scale;ky=(ux/det)/scale
                px=(q[qi][0]-shifts[row][0]-vertices[e,0,0])/support
                py=(q[qi][1]-shifts[row][1]-vertices[e,0,1])/support
                l1=gx*px+gy*py;l2=kx*px+ky*py
                lam=mapping(real(1)-l1-l2,-gx-kx,-gy-ky,l1,gx,gy,l2,kx,ky)
                if moments[slot,wp.static(len(alphas))]==real(1):
                    lam=mapping(real(1)-l1-l2,real(-1),real(-1),l1,real(1),real(0),l2,real(0),real(1))
                if moments[slot,wp.static(len(alphas))]==real(3):
                    lam=mapping(real(1),real(-1),real(-1),real(0),real(1),real(0),real(0),real(0),real(1))
                if wp.static(prepared):
                    translation=vec(l1-real(1)/real(3),l2-real(1)/real(3),real(0))
                    if moments[slot,wp.static(len(alphas))]==real(3):translation=vec(-real(1)/real(3),-real(1)/real(3),real(0))
                    translate(moments,slot,translation)
                    lam=mapping(real(1)/real(3),real(-1),real(-1),real(1)/real(3),real(1),real(0),real(1)/real(3),real(0),real(1))
                # One tensor component and one velocity component are live at a
                # time; recompute cheap basis values instead of retaining 40/20
                # component coefficients and their residuals simultaneously.
                for i in range(2):
                    forcing=real(0);forcing_error=real(0)
                    for j in range(2):
                        dc=dpoly();dr=dpoly();uc=upoly();ur=upoly()
                        for node in range(wp.static(len(da))):
                            node=wp.static(node)
                            dbasis=resistance_basis(node,lam)
                            for a in range(wp.static(len(da))):
                                a=wp.static(a)
                                value,error=add(dc[a],dr[a],dbasis[a]*D[e,node,i,j]);dc[a]=value;dr[a]=error
                        if wp.static(not prepared):
                            for node in range(wp.static(len(ua))):
                                node=wp.static(node)
                                ubasis=velocity_basis(node,lam)
                                for a in range(wp.static(len(ua))):
                                    a=wp.static(a)
                                    value,error=add(uc[a],ur[a],ubasis[a]*us[e,node,j]);uc[a]=value;ur[a]=error
                        total=real(0);error=real(0)
                        for a in range(wp.static(len(da))):
                            a=wp.static(a);d=dc[a]+dr[a]
                            total,error=add(total,error,d*moments[slot,a])
                            if wp.static(not prepared):
                                for c in range(wp.static(len(ua))):
                                    c=wp.static(c)
                                    forcing,forcing_error=add(forcing,forcing_error,d*(uc[c]+ur[c])*moments[slot,wp.static(indices[a][c])])
                        pairs[row,i*2+j]=total+error
                    if wp.static(prepared):
                        for a in range(wp.static(len(alphas))):
                            forcing,forcing_error=add(forcing,forcing_error,Du[e,a,i]*moments[slot,a])
                    pairs[row,4+i]=forcing+forcing_error

    @wp.kernel(module='unique',enable_backward=False)
    def reduce(pairs:wp.array2d(dtype=real),offsets:wp.array(dtype=int),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        qi,c=wp.tid();total=real(0);error=real(0)
        if status[0]==0:
            for row in range(offsets[qi],offsets[qi+1]):total,error=add(total,error,pairs[row,c])
            total=total+error
        else:total=real(wp.nan)
        out[qi,c]=total
    return SimpleNamespace(contract=contract,reduce=reduce)


class MaterialIntegrals:
    """Prepared A/b consumer of the canonical compiled material snapshot."""
    def __new__(cls,material,controller,queries,supports,pair_capacity,neighbors=None):
        if getattr(controller,'local_constant',False):
            from ._triangle_constant_action import ConstantIntegrals
            return ConstantIntegrals(material,controller,queries,supports,pair_capacity,neighbors)
        return super().__new__(cls)
    def __init__(self,material,controller,queries,supports,pair_capacity,neighbors=None):
        from ._device_material_integration import kernels as integration_kernels
        evaluator=controller.evaluator
        rd=material.provenance['resistance_degree'];p=material.provenance['velocity_degree']
        self.material=material
        degree=rd+p;alphas=monomials(2,degree)
        ev=ScratchEvaluator(material.geometry,[Request(a) for a in alphas],kernel=evaluator.host_plan.kernel,precision=evaluator.precision,
                     device=evaluator.device,compact=True,search=evaluator.device_search)
        ev._require_staged()
        compact_plan(ev);ev.scales.zero_()
        ev.status_source=evaluator.status_source
        generation=controller.coefficient_generation
        integration=integration_kernels(ev.precision,degree,ev.host_plan.kernel,(ev.host_plan.kernel,rd,p)==('w2',3,0) and not material.precompute,
                                        point_cap=p==0 and rd>=2)
        self.owner=SimpleNamespace(evaluator=ev,alphas=alphas,material=material,
            api=SimpleNamespace(columns=6,**vars(integration)),
            coefficient_generation=generation,coefficient_geometry_generation=controller.coefficient_geometry_generation)
        borrowed=neighbors is not None
        if not borrowed:_,_,neighbors=ev._device_inputs(queries,supports,pair_capacity,build_reverse=False)
        self.batch=DirectIntegrationBatch(self.owner,neighbors)
        if not borrowed:self.batch.update_device(queries,supports)
        self.cap_series=integration.prepare_series(ev.device)
        self.prepared=controller.prepared
        self.api=kernels(ev.precision,rd,p,self.prepared)
        self.values=wp.empty((self.batch.query_count,6),dtype=ev.api.real,device=ev.device)
        self.status=wp.zeros(1,dtype=int,device=ev.device)
        self.saved_query=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        self.saved_coefficients=wp.full(1,-1,dtype=wp.int64,device=ev.device)
        item=wp.types.type_size_in_bytes(ev.api.real);n=self.batch.query_count
        self.resistance=wp.array(ptr=self.values.ptr,shape=(n,2,2),strides=(6*item,2*item,item),dtype=ev.api.real,device=ev.device)
        self.forcing=wp.array(ptr=self.values.ptr+4*item if n else self.values.ptr,shape=(n,2),strides=(6*item,item),dtype=ev.api.real,device=ev.device)
        self.output_contract=DeviceResults((self.values,),ev.precision,ev.device)
        self.launched=False

    def launch(self):
        b=self.batch;ev=b.evaluator;m=self.material
        b.refresh_status();wp.copy(self.status,b.status)
        if b.work.shape[0]:
            for first in range(0,b.count,b.work.shape[0]):
                wp.launch(self.owner.api.integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,ev.plan,ev.scales,
                    b.work,b.moments,b.moment_values,m.geometry.elements,b.neighbors.live_count,self.status,first],device=ev.device,block_dim=self.owner.api.block_dim)
                if self.owner.api.finite_integrate is not None:
                    wp.launch(self.owner.api.finite_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.status,first],device=ev.device,block_dim=self.owner.api.finite_block_dim)
                if self.owner.api.reference_integrate is not None:
                    wp.launch(self.owner.api.reference_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.status,first,self.cap_series],device=ev.device,block_dim=self.owner.api.reference_block_dim)
                if self.owner.api.exterior_integrate is not None:
                    wp.launch(self.owner.api.exterior_integrate,b.work.shape[0],inputs=[b.q,b.h,ev.facets,ev.starts,b.pq,b.pe,b.shifts,m.geometry.elements,b.work,b.moments,b.neighbors.live_count,self.status,first,self.cap_series],device=ev.device,block_dim=self.owner.api.reference_block_dim)
                wp.launch(self.api.contract,b.work.shape[0],inputs=[b.q,b.h,b.pq,b.pe,b.shifts,m.geometry.elements,m.resistance_controls,m.controls,m.forcing_coefficients if self.prepared else m.controls,
                    b.moments,b.pairs,b.neighbors.live_count,self.status,first],device=ev.device)
        if self.batch.query_count:
            wp.launch(self.api.reduce,self.values.shape,inputs=[b.pairs,b.offsets,self.values,self.status],device=ev.device)
        self.output_contract.run(self.status)
        wp.copy(self.saved_query,b.query_generation);wp.copy(self.saved_coefficients,self.owner.coefficient_generation)
        self.launched=True
        return self.resistance,self.forcing

    def update_device(self,queries,supports):
        self.batch.update_device(queries,supports)
        return self

    def check(self):
        b=self.batch;b.check()
        if self.launched:
            wp.launch(result_status,1,inputs=[self.status,b.query_generation,self.saved_query,self.owner.coefficient_generation,self.saved_coefficients,self.status],device=b.evaluator.device)
            b.refresh_geometry_status(self.status)
            code=int(self.status.numpy()[0])
            if code==7:raise ValueError('stale material integrals: launch after query or control updates')
            if code:raise ValueError('invalid material integrals')
        return self

    @property
    def bytes(self):
        return self.batch.bytes+self.values.capacity+self.status.capacity+self.saved_query.capacity+self.saved_coefficients.capacity+self.cap_series.capacity
