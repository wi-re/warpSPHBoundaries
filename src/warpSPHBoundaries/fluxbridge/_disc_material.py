"""Physical point resistance with disc-centred skeleton polynomials."""
from functools import lru_cache
from math import comb
from types import SimpleNamespace

import warp as wp

from ._device_actions import validate_aliases
from ._device_lifetime import result_status
from ._disc_circle import circle_functions
from ._disc_evaluate import terms
from .contract import Request,monomials
from .device_buffers import require_array
from .evaluate import Batch
from ._scratch import ScratchEvaluator
from .material import MaterialBatch
from .material_plan import AffineMaterialData
from .wp_func import functions


@lru_cache(None)
def kernels(precision,degree=0,kernel='w2',affine=False,periodic=False,outside=False):
    linear=degree==1
    polynomial=degree>1
    api=functions(precision)
    real,vec=api.real,api.vec
    fma=circle_functions(precision).fma
    pair=wp.vec2 if precision=='float32' else wp.vec2d
    six=wp.types.vector(length=6,dtype=real)
    force_state=wp.types.vector(length=9,dtype=real) if affine else vec
    weight=terms(precision,(('kernel',(0,0),()),),kernel,outside=outside).contribution
    if linear or polynomial:
        first=tuple(('kernel',a,()) for a in ((0,0),(1,0),(0,1)))
        second=first+tuple(('kernel',a,()) for a in ((2,0),(1,1),(0,2)))
        linear_weights=terms(precision,first,kernel,outside=outside).contribution
        affine_weights=terms(precision,second,kernel,outside=outside).contribution
    basis=monomials(2,max(degree,2))
    products=monomials(2,2*max(degree,2))
    size=len(basis)
    moment_type=wp.types.vector(length=len(products),dtype=real)
    polynomial_type=wp.types.vector(length=2*size,dtype=real)
    if polynomial:
        channels=tuple(('kernel',a,()) for a in products)
        polynomial_rule=terms(precision,channels,kernel,outside=outside).contribution
        compact_channels=tuple(('kernel',a,()) for a in basis)
        compact_rule=terms(precision,compact_channels,kernel,outside=outside).contribution
        pairs=tuple(tuple(products.index((i+k,j+l)) for k,l in basis) for i,j in basis)
    if degree==3:
        powers_type=wp.vec4 if precision=='float32' else wp.vec4d
        to_query=tuple(tuple((k,comb(a,i)*comb(b,j),a-i,b-j) for k,(a,b) in enumerate(basis) if a>=i and b>=j)
                       for i,j in basis)
        to_disc=tuple(tuple((k,comb(i,a)*comb(j,b),i-a,j-b) for k,(a,b) in enumerate(basis) if a<=i and b<=j)
                      for i,j in basis)
    load_state=polynomial_type if polynomial else six if linear else pair

    @wp.func
    def slip(velocity:wp.array2d(dtype=real),skeleton:wp.array3d(dtype=real),i:int,e:int):
        return pair(velocity[i,0]-skeleton[e,0,0],velocity[i,1]-skeleton[e,0,1])

    @wp.func
    def response(resistance:wp.array4d(dtype=real),delta:pair,e:int):
        return pair(fma(resistance[e,0,0,0],delta[0],resistance[e,0,0,1]*delta[1]),
                    fma(resistance[e,0,1,0],delta[0],resistance[e,0,1,1]*delta[1]))

    @wp.func
    def affine_at_query(velocity:wp.array2d(dtype=real),skeleton:wp.array3d(dtype=real),
                        i:int,e:int,offset:vec):
        x=pair(skeleton[e,1,0],skeleton[e,1,1])
        y=pair(skeleton[e,2,0],skeleton[e,2,1])
        zero=slip(velocity,skeleton,i,e)
        delta=pair(fma(-offset[0],x[0],fma(-offset[1],y[0],zero[0])),
                   fma(-offset[0],x[1],fma(-offset[1],y[1],zero[1])))
        return delta,x,y

    @wp.func
    def centroid_slip(delta:pair,x:pair,y:pair,cx:real,cy:real):
        return pair(fma(-cx,x[0],fma(-cy,y[0],delta[0])),
                    fma(-cx,x[1],fma(-cy,y[1],delta[1])))

    @wp.func
    def slopes(x:pair,y:pair,gradient:wp.array3d(dtype=real),i:int):
        return x-pair(gradient[i,0,0],gradient[i,1,0]),y-pair(gradient[i,0,1],gradient[i,1,1])

    @wp.func
    def skeleton_at_query(skeleton:wp.array3d(dtype=real),e:int,offset:vec):
        value=polynomial_type(real(0.))
        x,y=offset[0],offset[1]
        if wp.static(degree==3):
            px,py=powers_type(real(1.),x,x*x,(x*x)*x),powers_type(real(1.),y,y*y,(y*y)*y)
            for a in range(wp.static(size)):
                vx,vy=real(0.),real(0.)
                for j in range(wp.static(len(to_query[a]))):
                    k,m=wp.static(to_query[a][j][0]),wp.static(to_query[a][j][1])
                    shift=real(wp.static(m))*px[wp.static(to_query[a][j][2])]*py[wp.static(to_query[a][j][3])]
                    vx=fma(shift,skeleton[e,k,0],vx)
                    vy=fma(shift,skeleton[e,k,1],vy)
                value[2*a]=vx
                value[2*a+1]=vy
        else:
            for c in range(2):
                a=real(skeleton[e,0,c])
                dx=real(skeleton[e,1,c])
                dy=real(skeleton[e,2,c])
                xx=real(skeleton[e,3,c])
                xy=real(skeleton[e,4,c])
                yy=real(skeleton[e,5,c])
                value[c]=fma(x,fma(x,xx,fma(y,xy,dx)),fma(y,fma(y,yy,dy),a))
                value[2+c]=fma(real(2.)*x,xx,fma(y,xy,dx))
                value[4+c]=fma(real(2.)*y,yy,fma(x,xy,dy))
                value[6+c]=xx
                value[8+c]=xy
                value[10+c]=yy
        return value

    @wp.func
    def polynomial_slip(velocity:wp.array2d(dtype=real),gradient:wp.array3d(dtype=real),
                       skeleton:wp.array3d(dtype=real),i:int,e:int,offset:vec):
        delta=-skeleton_at_query(skeleton,e,offset)
        for c in range(2):
            delta[c]+=velocity[i,c]
            if wp.static(affine):
                delta[2+c]+=gradient[i,c,0]
                delta[4+c]+=gradient[i,c,1]
        return delta

    @wp.func
    def polynomial_contractions(D:wp.array4d(dtype=real),delta:polynomial_type,w:moment_type,e:int):
        stress=polynomial_type(real(0.))
        for j in range(wp.static(size)):
            value=response(D,pair(delta[2*j],delta[2*j+1]),e)
            stress[2*j]=value[0]
            stress[2*j+1]=value[1]
        result=polynomial_type(real(0.))
        for a in range(wp.static(size)):
            first_x,first_y=real(0.),real(0.)
            for b in range(wp.static(size)):
                weight=w[wp.static(pairs[a][b])]
                first_x=fma(weight,stress[2*b],first_x)
                first_y=fma(weight,stress[2*b+1],first_y)
            result[2*a]=first_x
            result[2*a+1]=first_y
        return result

    @wp.func
    def translated_tractions(local:polynomial_type,offset:vec,mass:real):
        value=polynomial_type(real(0.))
        x,y=offset[0],offset[1]
        if wp.static(degree==3):
            px,py=powers_type(real(1.),x,x*x,(x*x)*x),powers_type(real(1.),y,y*y,(y*y)*y)
            for a in range(wp.static(size)):
                vx,vy=real(0.),real(0.)
                for j in range(wp.static(len(to_disc[a]))):
                    k,m=wp.static(to_disc[a][j][0]),wp.static(to_disc[a][j][1])
                    shift=real(wp.static(m))*px[wp.static(to_disc[a][j][2])]*py[wp.static(to_disc[a][j][3])]
                    vx=fma(shift,local[2*k],vx)
                    vy=fma(shift,local[2*k+1],vy)
                value[2*a]=mass*vx
                value[2*a+1]=mass*vy
        else:
            for c in range(2):
                f=local[c]
                tx,ty=local[c+2],local[c+4]
                cx,cy=fma(x,f,tx),fma(y,f,ty)
                value[c]=mass*f
                value[c+2]=mass*cx
                value[c+4]=mass*cy
                value[c+6]=mass*fma(x,cx+tx,local[c+6])
                value[c+8]=mass*fma(y,cx,fma(x,ty,local[c+8]))
                value[c+10]=mass*fma(y,cy+ty,local[c+10])
        return value

    @wp.kernel(module='unique',enable_backward=False)
    def forward(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
                offsets:wp.array(dtype=int),elements:wp.array(dtype=int),images:wp.array(dtype=vec),
                resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
                velocity:wp.array2d(dtype=real),masses:wp.array(dtype=real),gradient:wp.array3d(dtype=real),
                force:wp.array2d(dtype=real),power:wp.array(dtype=real),gradient_load:wp.array3d(dtype=real),
                rhs:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        total,residual=force_state(real(0.)),force_state(real(0.))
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
                stress=pair(real(0.))
                energy=real(0.)
                term=force_state(real(0.))
                if wp.static(polynomial):
                    w=polynomial_rule(q[i],center,radii[e],h[i],status)
                    if w[0]>real(0.):
                        delta=polynomial_slip(velocity,gradient,skeleton,i,e,q[i]-center)
                        dual=polynomial_contractions(resistance,delta,w,e)
                        stress=masses[i]*pair(dual[0],dual[1])
                        energy=masses[i]*wp.dot(delta,dual)
                        if wp.static(affine):
                            term[3]=-masses[i]*dual[2]
                            term[4]=-masses[i]*dual[4]
                            term[5]=-masses[i]*dual[3]
                            term[6]=-masses[i]*dual[5]
                            forcing_value=w[0]*response(resistance,pair(velocity[i,0],velocity[i,1]),e)-pair(dual[0],dual[1])
                            term[7]=forcing_value[0]
                            term[8]=forcing_value[1]
                elif wp.static(linear):
                    moments=affine_weights(q[i],center,radii[e],h[i],status)
                    mass=moments[0]
                    if mass>real(0.):
                        delta,x,y=affine_at_query(velocity,skeleton,i,e,q[i]-center)
                        if wp.static(affine):
                            x,y=slopes(x,y,gradient,i)
                        cx,cy=moments[1]/mass,moments[2]/mass
                        mean=centroid_slip(delta,x,y,cx,cy)
                        stress=(masses[i]*mass)*response(resistance,mean,e)
                        dx,dy=response(resistance,x,e),response(resistance,y,e)
                        xx=fma(-cx,moments[1],moments[3])
                        xy=fma(-cx,moments[2],moments[4])
                        yy=fma(-cy,moments[2],moments[5])
                        variance=fma(wp.dot(x,dx),xx,
                                      fma(real(2.)*wp.dot(x,dy),xy,wp.dot(y,dy)*yy))
                        energy=fma(masses[i],variance,wp.dot(stress,mean))
                        if wp.static(affine):
                            tx=masses[i]*(xx*dx+xy*dy)-cx*stress
                            ty=masses[i]*(xy*dx+yy*dy)-cy*stress
                            forcing=mass*response(resistance,pair(velocity[i,0],velocity[i,1])-mean,e)
                            term[3]=tx[0]
                            term[4]=ty[0]
                            term[5]=tx[1]
                            term[6]=ty[1]
                            term[7]=forcing[0]
                            term[8]=forcing[1]
                else:
                    w=weight(q[i],center,radii[e],h[i],status)[0]
                    delta=slip(velocity,skeleton,i,e)
                    stress=(masses[i]*w)*response(resistance,delta,e)
                    energy=wp.dot(stress,delta)
                term[0]=-stress[0]
                term[1]=-stress[1]
                term[2]=energy
                correction=term-residual
                updated=total+correction
                residual=(updated-total)-correction
                total=updated
        force[i,0]=total[0]
        force[i,1]=total[1]
        power[i]=total[2]
        if wp.static(affine):
            gradient_load[i,0,0]=total[3]
            gradient_load[i,0,1]=total[4]
            gradient_load[i,1,0]=total[5]
            gradient_load[i,1,1]=total[6]
            rhs[i,0]=total[7]
            rhs[i,1]=total[8]

    @wp.kernel(module='unique',enable_backward=False)
    def loads(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
              queries:wp.array(dtype=int),reverse:wp.array(dtype=int),offsets:wp.array(dtype=int),
              images:wp.array(dtype=vec),resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
              velocity:wp.array2d(dtype=real),masses:wp.array(dtype=real),gradient:wp.array3d(dtype=real),out:wp.array3d(dtype=real),
              status:wp.array(dtype=int)):
        e=wp.tid()
        total,residual=load_state(real(0.)),load_state(real(0.))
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
                value=load_state(real(0.))
                if wp.static(polynomial):
                    w=polynomial_rule(q[i],center,radii[e],h[i],status)
                    if w[0]>real(0.):
                        offset=q[i]-center
                        delta=polynomial_slip(velocity,gradient,skeleton,i,e,offset)
                        dual=polynomial_contractions(resistance,delta,w,e)
                        value=translated_tractions(dual,offset,masses[i])
                elif wp.static(linear):
                    w=affine_weights(q[i],center,radii[e],h[i],status)
                    if w[0]>real(0.):
                        offset=q[i]-center
                        delta,x,y=affine_at_query(velocity,skeleton,i,e,offset)
                        if wp.static(affine):
                            x,y=slopes(x,y,gradient,i)
                        mean=centroid_slip(delta,x,y,w[1]/w[0],w[2]/w[0])
                        load=(masses[i]*w[0])*response(resistance,mean,e)
                        d0,dx,dy=response(resistance,delta,e),response(resistance,x,e),response(resistance,y,e)
                        rx=masses[i]*(w[1]*d0-w[3]*dx-w[4]*dy)+offset[0]*load
                        ry=masses[i]*(w[2]*d0-w[4]*dx-w[5]*dy)+offset[1]*load
                        value=load_state(load[0],load[1],rx[0],rx[1],ry[0],ry[1])
                else:
                    w=weight(q[i],center,radii[e],h[i],status)[0]
                    value=(masses[i]*w)*response(resistance,slip(velocity,skeleton,i,e),e)
                term=value-residual
                updated=total+term
                residual=(updated-total)-term
                total=updated
        out[e,0,0]=total[0]
        out[e,0,1]=total[1]
        if wp.static(polynomial):
            for a in range(1,wp.static(size)):
                out[e,a,0]=total[2*a]
                out[e,a,1]=total[2*a+1]
        elif wp.static(linear):
            out[e,1,0]=total[2]
            out[e,1,1]=total[3]
            out[e,2,0]=total[4]
            out[e,2,1]=total[5]

    @wp.kernel(module='unique',enable_backward=False)
    def integrals(q:wp.array(dtype=vec),h:wp.array(dtype=real),centers:wp.array(dtype=vec),radii:wp.array(dtype=real),
                  offsets:wp.array(dtype=int),elements:wp.array(dtype=int),images:wp.array(dtype=vec),
                  resistance:wp.array4d(dtype=real),skeleton:wp.array3d(dtype=real),
                  out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        i=wp.tid()
        total,residual=six(real(0.)),six(real(0.))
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
                w=real(0.)
                du=pair(real(0.))
                if wp.static(polynomial):
                    moments=compact_rule(q[i],center,radii[e],h[i],status)
                    w=moments[0]
                    coefficients=skeleton_at_query(skeleton,e,q[i]-center)
                    u=pair(real(0.))
                    for j in range(wp.static(size)):
                        u[0]=fma(moments[j],coefficients[2*j],u[0])
                        u[1]=fma(moments[j],coefficients[2*j+1],u[1])
                    du=response(resistance,u,e)
                elif wp.static(linear):
                    moments=linear_weights(q[i],center,radii[e],h[i],status)
                    w=moments[0]
                    offset=q[i]-center
                    x=fma(offset[0],w,moments[1])
                    y=fma(offset[1],w,moments[2])
                    u=pair(w*skeleton[e,0,0]+x*skeleton[e,1,0]+y*skeleton[e,2,0],
                           w*skeleton[e,0,1]+x*skeleton[e,1,1]+y*skeleton[e,2,1])
                    du=response(resistance,u,e)
                else:
                    w=weight(q[i],center,radii[e],h[i],status)[0]
                    du=w*response(resistance,pair(skeleton[e,0,0],skeleton[e,0,1]),e)
                value=six(w*resistance[e,0,0,0],w*resistance[e,0,0,1],
                          w*resistance[e,0,1,0],w*resistance[e,0,1,1],du[0],du[1])
                for j in range(wp.static(6)):
                    term=value[j]-residual[j]
                    updated=total[j]+term
                    residual[j]=(updated-total[j])-term
                    total[j]=updated
        for j in range(wp.static(6)):
            out[i,j]=total[j]

    for k in (forward,loads,integrals):
        wp.set_module_options({'fuse_fp':False},module=k.module)
    return SimpleNamespace(forward=forward,loads=loads,integrals=integrals)


class DiscMaterialEvaluator:
    def __init__(self,material,kernel,precision,device,compact,search):
        self.material=material
        self.degree=material.provenance['velocity_degree']
        self.affine=isinstance(material,AffineMaterialData)
        if search.periodic_images and (self.degree or self.affine):
            raise NotImplementedError('compact periodic disc materials require constant point controls')
        self.evaluator=ScratchEvaluator(material.geometry,(Request((0,0)),),kernel=kernel,precision=precision,
                                 device=device,compact=compact,search=search)
        ev=self.evaluator
        ev.status_source=material.status
        self.coefficient_generation=material.generation
        self.coefficient_geometry_generation=material.geometry.generation
        self.static_bytes=ev.static_bytes+material.controls.capacity+material.resistance_controls.capacity

    def make_batch(self,queries=None,supports=None,pair_capacity=0,*,neighbors=None,integrals=False):
        ev=self.evaluator
        build=neighbors is None
        if build:
            _,_,neighbors=ev._device_inputs(queries,supports,pair_capacity,build_reverse=not integrals and not ev.disc_exterior)
        batch=Batch(ev,neighbors,value_columns=6 if integrals else 0)
        batch.owner=self
        if build:
            batch.update_device(queries,supports)
        return batch

    def prepare_device(self,queries,supports,*,pair_capacity):
        return self.make_batch(queries,supports,pair_capacity)


class DiscMaterialBatch(MaterialBatch):
    def __init__(self,material,batch):
        super().__init__(material,batch,direct=True)
        ev=batch.evaluator
        self.affine=batch.owner.affine
        if self.affine:
            self.gradient_load=wp.empty((batch.query_count,2,2),dtype=ev.api.real,device=ev.device)
            self.rhs=wp.empty((batch.query_count,2),dtype=ev.api.real,device=ev.device)
            self.configure_outputs()
        self.kernels=kernels(ev.precision,batch.owner.degree,ev.kernel,self.affine,ev.device_search.periodic_images,
                             outside=ev.disc_exterior)

    def apply_device(self,velocity,masses,velocity_gradient=None):
        if not self.affine and velocity_gradient is not None:
            raise ValueError('point material does not consume a velocity gradient')
        b=self.batch
        ev=b.evaluator
        g=ev.geometry
        m=self.material
        require_array(velocity,self.force.shape,ev.api.real,ev.device,'velocity')
        require_array(masses,(b.query_count,),ev.api.real,ev.device,'masses')
        if self.affine:
            require_array(velocity_gradient,self.gradient_load.shape,ev.api.real,ev.device,'velocity gradient')
        validate_aliases(self,(velocity,masses,velocity_gradient) if self.affine else (velocity,masses))
        b.refresh_status()
        wp.copy(self.action_status,b.status)
        if b.query_count:
            guards=(velocity,masses,velocity_gradient) if self.affine else (velocity,masses)
            wp.launch(self.input_guards.affine if self.affine else self.input_guards.point,
                      b.query_count,inputs=[*guards,self.action_status],device=ev.device)
            wp.launch(self.kernels.forward,b.query_count,inputs=[
                b.q,b.h,g.centers,g.radii,b.offsets,b.pe,b.shifts,m.resistance_controls,m.controls,
                velocity,masses,velocity_gradient,self.force,self.power,getattr(self,'gradient_load',None),
                getattr(self,'rhs',None),self.action_status],device=ev.device)
        if g.element_count:
            wp.launch(self.kernels.loads,g.element_count,inputs=[
                b.q,b.h,g.centers,g.radii,b.pq,b.neighbors.reverse,b.neighbors.reverse_offsets,
                b.shifts,m.resistance_controls,m.controls,velocity,masses,velocity_gradient,self.reaction,self.action_status],device=ev.device)
        self.energy_reduction.run(self.power,self.action_status)
        self.output_contract.run(self.action_status)
        self.record_action()
        self.action_launched=True
        return (self.force,self.gradient_load,self.reaction,self.power) if self.affine else (self.force,self.reaction,self.power)

    def prepare_integrals_device(self):
        return DiscIntegrals(self.batch.owner,neighbors=self.batch.neighbors)


class DiscIntegrals:
    def __init__(self,owner,queries=None,supports=None,pair_capacity=0,*,neighbors=None):
        self.batch=owner.make_batch(queries,supports,pair_capacity,neighbors=neighbors,integrals=True)
        self.material=owner.material
        self.values=self.batch.values
        self.status=self.batch.status
        ev=owner.evaluator
        n=self.batch.query_count
        item=wp.types.type_size_in_bytes(ev.api.real)
        self.resistance=wp.array(ptr=self.values.ptr,shape=(n,2,2),strides=(6*item,2*item,item),
                                 dtype=ev.api.real,device=ev.device)
        self.forcing=wp.array(ptr=self.values.ptr+4*item if n else self.values.ptr,
                              shape=(n,2),strides=(6*item,item),dtype=ev.api.real,device=ev.device)
        self.saved_query=wp.empty(1,dtype=wp.int64,device=ev.device)
        self.saved_coefficients=wp.empty(1,dtype=wp.int64,device=ev.device)
        self.saved_status=wp.empty(1,dtype=int,device=ev.device)
        self.launched=False

    @property
    def bytes(self):
        return self.batch.bytes+sum(x.capacity for x in (self.saved_query,self.saved_coefficients,self.saved_status))

    def launch(self):
        b=self.batch
        ev=b.evaluator
        g=ev.geometry
        m=self.material
        b.refresh_status()
        if b.query_count:
            action = kernels(ev.precision,b.owner.degree,ev.kernel,periodic=ev.device_search.periodic_images,
                             outside=ev.disc_exterior).integrals
            wp.launch(action,b.query_count,inputs=[
                b.q,b.h,g.centers,g.radii,b.offsets,b.pe,b.shifts,m.resistance_controls,m.controls,self.values,self.status],
                device=ev.device)
        b.output_contract.run(self.status)
        wp.copy(self.saved_query,b.query_generation)
        wp.copy(self.saved_coefficients,m.generation)
        wp.copy(self.saved_status,self.status)
        self.launched=True
        return self.resistance,self.forcing

    def update_device(self,queries,supports):
        self.batch.update_device(queries,supports)
        return self

    def check(self):
        b=self.batch
        b.check()
        if self.launched:
            wp.launch(result_status,1,inputs=[self.saved_status,b.query_generation,self.saved_query,
                      self.material.generation,self.saved_coefficients,self.status],device=b.evaluator.device)
            if int(self.status.numpy()[0]):
                raise ValueError('stale or invalid disc material integrals')
        return self
