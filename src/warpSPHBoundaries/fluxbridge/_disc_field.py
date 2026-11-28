"""Disc field contraction and physical coefficient loads."""
from functools import lru_cache
from math import comb
from types import SimpleNamespace

import warp as wp

from ._device_actions import kernels as action_kernels
from ._device_lifetime import result_status,validate
from ._device_differential import initialize_results,transpose_inputs,transpose_kernels
from ._disc_circle import circle_functions
from ._disc_evaluate import terms
from .contract import monomials
from .device_buffers import reject_output_overlap,require_array
from .evaluate import Batch,_join_status
from .wp_func import functions


@lru_cache(None)
def kernels(precision,derivatives,components,vector_field=False,bound_channels=None,kernel_name='w2',degree=0,periodic=False,outside=False):
    api=functions(precision)
    real,vec=api.real,api.vec
    bound=bound_channels is not None
    alphas=monomials(2,degree)
    coefficients=len(alphas)
    channels=bound_channels if bound else tuple(('kernel',a,d) for d in derivatives for a in alphas)
    pair=terms(precision,channels,kernel_name,outside=outside)
    weight,columns=pair.contribution,pair.columns
    jets=len(columns) if bound else len(derivatives)
    moments=len(set(columns)) if bound else jets
    differential=jets>1 and not bound
    with_hessian=differential and jets==6
    width=2 if vector_field else max(1,min(max(1,12//jets) if jets>1 else (2 if degree==3 else 4 if degree==2 else 8),components))
    packed=wp.types.vector(length=width*moments,dtype=real)
    transpose_state=wp.types.vector(length=width*coefficients,dtype=real)
    transpose_api=transpose_kernels(precision,components,jets,vector_field,degree) if differential else None
    Loads=transpose_api.Loads if differential else wp.array2d(dtype=real)
    if differential:
        physical_load=transpose_api.load
    fma=circle_functions(precision).fma
    if degree==3:
        powers=wp.types.vector(length=4,dtype=real)
        shift=tuple(tuple((i,comb(a,u)*comb(b,v),a-u,b-v)
                          for i,(u,v) in enumerate(alphas) if u<=a and v<=b and (u,v)!=(a,b))
                    for a,b in alphas)

    @wp.func
    def translated(q:vec,center:vec,r:real,h:real,status:wp.array(dtype=int)):
        w=weight(q,center,r,h,status)
        if wp.static(degree==3):
            d=q-center
            xx,yy=d[0]*d[0],d[1]*d[1]
            x=powers(real(1.),d[0],xx,xx*d[0])
            y=powers(real(1.),d[1],yy,yy*d[1])
            # Descend by total degree so all source weights are untranslated.
            for channel in range(wp.static(jets)):
                for j in range(wp.static(coefficients-1)):
                    target=wp.static(coefficients-1-j)
                    column=wp.static(columns[channel*coefficients+target])
                    value=w[column]
                    for i in range(wp.static(len(shift[target]))):
                        source=wp.static(columns[channel*coefficients+shift[target][i][0]])
                        factor=real(wp.static(shift[target][i][1]))
                        dx=x[wp.static(shift[target][i][2])]
                        dy=y[wp.static(shift[target][i][3])]
                        value=fma(factor*dx*dy,w[source],value)
                    w[column]=value
        elif wp.static(degree>0):
            delta=q-center
            for j in range(wp.static(jets)):
                a0=wp.static(columns[j*coefficients])
                ax=wp.static(columns[j*coefficients+1])
                ay=wp.static(columns[j*coefficients+2])
                x=fma(delta[0],w[a0],w[ax])
                y=fma(delta[1],w[a0],w[ay])
                if wp.static(degree==2):
                    xx=wp.static(columns[j*coefficients+3])
                    xy=wp.static(columns[j*coefficients+4])
                    yy=wp.static(columns[j*coefficients+5])
                    w[xx]=fma(delta[0],x+w[ax],w[xx])
                    w[xy]=fma(delta[0],w[ay],fma(delta[1],x,w[xy]))
                    w[yy]=fma(delta[1],y+w[ay],w[yy])
                w[ax]=x
                w[ay]=y
        return w

    @wp.kernel(module='unique',enable_backward=False)
    def forward(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),images:wp.array(dtype=vec),values:wp.array3d(dtype=real),
                out:wp.array2d(dtype=real),status:wp.array(dtype=int),gradient:wp.array3d(dtype=real),
                hessian:wp.array4d(dtype=real),laplacian:wp.array2d(dtype=real),
                divergence:wp.array(dtype=real),curl:wp.array(dtype=real)):
        i,block=wp.tid()
        first=block*wp.static(width)
        total,residual=packed(real(0.)),packed(real(0.))
        if status[0]==0:
            lo,hi = int(0),int(1)
            if wp.static(not outside):
                lo,hi = int(offsets[i]),int(offsets[i+1])
            for k in range(lo,hi):
                e = int(0)
                if wp.static(not outside):
                    e = int(elements[k])
                center=centers[e]
                if wp.static(periodic):
                    center+=images[k]
                w=translated(q[i],center,radii[e],h[i],status)
                for j in range(wp.static(width)):
                    if first+j<wp.static(components):
                        coefficient=values[e,0,first+j]
                        for t in range(wp.static(moments)):
                            slot=j*wp.static(moments)+t
                            source=wp.static(t if bound else columns[t*coefficients])
                            value=w[source]*coefficient
                            for a in range(1,wp.static(coefficients)):
                                value=fma(w[wp.static(columns[t*coefficients+a])],values[e,a,first+j],value)
                            term=value-residual[slot]
                            updated=total[slot]+term
                            residual[slot]=(updated-total[slot])-term
                            total[slot]=updated
        for j in range(wp.static(width)):
            if first+j<wp.static(components):
                slot=j*wp.static(moments)
                if wp.static(bound):
                    for t in range(wp.static(jets)):
                        out[i,t*wp.static(components)+first+j]=total[slot+wp.static(columns[t])]
                else:
                    out[i,first+j]=total[slot]
                if wp.static(differential):
                    gradient[i,first+j,0]=total[slot+1]
                    gradient[i,first+j,1]=total[slot+2]
                if wp.static(with_hessian):
                    xx,xy,yy=total[slot+3],total[slot+4],total[slot+5]
                    hessian[i,first+j,0,0]=xx
                    hessian[i,first+j,0,1]=xy
                    hessian[i,first+j,1,0]=xy
                    hessian[i,first+j,1,1]=yy
                    laplacian[i,first+j]=xx+yy
        if wp.static(vector_field):
            divergence[i]=total[1]+total[wp.static(jets+2)]
            curl[i]=total[wp.static(jets+1)]-total[2]

    @wp.kernel(module='unique',enable_backward=False)
    def transpose(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
                  queries:wp.array(dtype=int),reverse:wp.array(dtype=int),offsets:wp.array(dtype=int),
                  images:wp.array(dtype=vec),loads:Loads,volumes:wp.array(dtype=real),
                  out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,block=wp.tid()
        first=block*wp.static(width)
        total,residual=transpose_state(real(0.)),transpose_state(real(0.))
        if status[0]==0:
            lo,hi = int(0),q.shape[0]
            if wp.static(not outside):
                lo,hi = int(offsets[e]),int(offsets[e+1])
            for k in range(lo,hi):
                row,i = int(0),k
                if wp.static(not outside):
                    row = int(reverse[k])
                    i = int(queries[row])
                center=centers[e]
                if wp.static(periodic):
                    center+=images[row]
                w=translated(q[i],center,radii[e],h[i],status)
                for j in range(wp.static(width)):
                    if first+j<wp.static(components):
                        for a in range(wp.static(coefficients)):
                            current=real(0.)
                            if wp.static(differential):
                                for t in range(wp.static(jets)):
                                    current+=w[wp.static(columns[t*coefficients+a])]*physical_load(loads,i,first+j,t)
                            elif wp.static(bound):
                                for t in range(wp.static(jets)):
                                    current+=w[wp.static(columns[t])]*loads[i,t*wp.static(components)+first+j]
                            else:
                                current=w[wp.static(columns[a])]*loads[i,first+j]
                            slot=j*wp.static(coefficients)+a
                            term=current*volumes[i]-residual[slot]
                            updated=total[slot]+term
                            residual[slot]=(updated-total[slot])-term
                            total[slot]=updated
        for j in range(wp.static(width)):
            if first+j<wp.static(components):
                for a in range(wp.static(coefficients)):
                    value=total[j*wp.static(coefficients)+a]
                    if not wp.isfinite(value):
                        wp.atomic_max(status,0,6)
                    out[e,a,first+j]=value

    @wp.kernel(module='unique',enable_backward=False)
    def gate(out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a,j=wp.tid()
        if status[0]!=0:
            out[e,a,j]=real(wp.nan)

    for k in (forward,transpose):
        wp.set_module_options({'fuse_fp':False},module=k.module)
    return SimpleNamespace(forward=forward,transpose=transpose,gate=gate,blocks=(components+width-1)//width,
                           transpose_api=transpose_api)


class DiscFieldBatch(Batch):
    def __init__(self,owner,neighbors,*,transpose=False):
        ev=owner.evaluator
        super().__init__(ev,neighbors,value_columns=owner.components)
        self.owner=owner
        self.transpose_prepared=transpose
        derivatives=tuple(tuple(sorted(d)) for d in owner.derivatives)
        self.field_api=kernels(ev.precision,derivatives,owner.components,owner.differential and owner.field.shape==(2,),
                               kernel_name=ev.kernel,degree=owner.field.degree,periodic=ev.device_search.periodic_images,
                               outside=ev.disc_exterior)
        self.differential_transpose=owner.differential and transpose
        if owner.differential:
            initialize_results(self)
        if self.differential_transpose:
            self.transpose_api=self.field_api.transpose_api
            self.empty_loads=wp.empty(0,dtype=ev.api.real,device=ev.device)
        self.saved_query=wp.empty(1,dtype=wp.int64,device=ev.device)
        self.saved_coefficients=wp.empty(1,dtype=wp.int64,device=ev.device)
        self.saved_status=wp.empty(1,dtype=int,device=ev.device)
        self.transpose_status=wp.zeros(int(transpose),dtype=int,device=ev.device)
        self.transpose_query=wp.empty(int(transpose),dtype=wp.int64,device=ev.device)
        self.launched=False
        self.transpose_launched=False

    @property
    def bytes(self):
        arrays=(self.saved_query,self.saved_coefficients,self.saved_status,self.transpose_status,self.transpose_query)
        if self.owner.differential:
            arrays=(*arrays,self.gradient,self.hessian,self.laplacian,self.divergence,self.curl)
        return super().bytes+sum(x.capacity for x in arrays)

    def launch(self,*,loads=None,volumes=None,coefficient_loads=None):
        ev=self.evaluator
        g=ev.geometry
        joint=loads is not None or volumes is not None or coefficient_loads is not None
        if joint:
            if not self.owner.differential or loads is None or volumes is None or coefficient_loads is None:
                raise ValueError('joint differential launch requires loads, volumes and coefficient_loads')
            arguments=transpose_inputs(self,loads,volumes,coefficient_loads)
            for value in self.results.values():
                reject_output_overlap(value,(),(volumes,*loads.values(),coefficient_loads))
            self._transpose(arguments,volumes,coefficient_loads)
        self.refresh_status()
        if joint:
            wp.launch(_join_status,1,inputs=[self.transpose_status,self.status],device=ev.device)
        if self.query_count and self.field_api.blocks:
            wp.launch(self.field_api.forward,(self.query_count,self.field_api.blocks),inputs=[
                self.q,self.h,g.centers,g.radii,self.offsets,self.pe,self.shifts,self.owner.coefficients,self.values,self.status,
                *[getattr(self,name,None) for name in ('gradient','hessian','laplacian','divergence','curl')]],
                device=ev.device)
        self.output_contract.run(self.status)
        wp.copy(self.saved_query,self.query_generation)
        wp.copy(self.saved_coefficients,self.owner.coefficient_generation)
        wp.copy(self.saved_status,self.status)
        self._record_disc_value_status()
        self.launched=True
        self.transpose_launched=joint
        return self.results if self.owner.differential else self.values

    def transpose_device(self,loads,volumes,out):
        if not self.transpose_prepared:
            raise ValueError('prepare disc fields with transpose=True before coefficient assembly')
        if self.owner.differential:
            return self._transpose(transpose_inputs(self,loads,volumes,out),volumes,out)
        ev,owner=self.evaluator,self.owner
        require_array(loads,self.values.shape,ev.api.real,ev.device,'loads')
        require_array(volumes,(self.query_count,),ev.api.real,ev.device,'volumes')
        require_array(out,owner.coefficients.shape,ev.api.real,ev.device,'coefficient loads')
        reject_output_overlap(out,(self,owner,owner.field,ev,self.neighbors,ev.geometry,ev.device_search),(loads,volumes))
        return self._transpose(loads,volumes,out)

    def _transpose(self,loads,volumes,out):
        ev=self.evaluator
        g=ev.geometry
        self.refresh_status()
        wp.copy(self.transpose_status,self.status)
        if self.query_count:
            guard=self.transpose_api.guard if self.owner.differential else action_kernels(ev.precision).transpose
            wp.launch(guard,self.query_count,inputs=[
                loads,volumes,self.transpose_status],device=ev.device)
        if out.size:
            wp.launch(self.field_api.transpose,(g.element_count,self.field_api.blocks),inputs=[
                self.q,self.h,g.centers,g.radii,self.pq,self.neighbors.reverse,self.neighbors.reverse_offsets,
                self.shifts,loads,volumes,out,self.transpose_status],device=ev.device)
            wp.launch(self.field_api.gate,out.shape,inputs=[out,self.transpose_status],device=ev.device)
        wp.copy(self.transpose_query,self.query_generation)
        self.transpose_launched=True
        return out

    def check(self):
        super().check()
        if self.launched:
            wp.launch(result_status,1,inputs=[self.saved_status,self.query_generation,self.saved_query,
                self.owner.coefficient_generation,self.saved_coefficients,self.status],device=self.evaluator.device)
            if int(self.status.numpy()[0]):
                raise ValueError('stale or invalid disc field result')
        if self.transpose_launched:
            wp.launch(validate,1,inputs=[self.query_generation,self.transpose_query,self.transpose_status,self.transpose_status],
                      device=self.evaluator.device)
            if int(self.transpose_status.numpy()[0]):
                raise ValueError('stale or invalid disc coefficient loads')
        return self
