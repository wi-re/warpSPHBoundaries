"""Scale physical fields and constant materials on resolved circular obstacles."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
import warpSPHCore
from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots

from fluxbridge_disc_frontend import COUNTS,PRECISIONS,action_resources,rates,setup_time,warmed_audit
from fluxbridge_disc_gradient import fixture
from fluxbridge_disc_scalar import oracle as mass_oracle
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge import (AffineResistanceMaterial,DeviceSearch,FieldEvaluator,Geometry,
                                         PolynomialField,ResistanceMaterial)
from warpSPHBoundaries.fluxbridge.contract import monomials
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_hessian,disc_mass
from warpSPHBoundaries.validation.disc_weighted import (first_weight_hessian,first_weights,higher_first_weights,
                                                       higher_weighted_gradient,second_weight_gradient,second_weight_hessian,
                                                       second_weights,third_weight_gradient,third_weight_hessian,third_weights)
from warpSPHBoundaries.validation.disc_material import quadratic_disc_material
from warpSPHBoundaries.validation.execution import CudaPool


OPERATORS=("value","gradient","hessian","coefficient-load","jet","jet-load",
           "material","material-integrals","torque","jet-hessian","jet-hessian-load")


def oracle(query,poses,coefficients,operator,degree,skeleton_degree=0,kernel='w2',fluid_gradient=None,*,radius=4.):
    # Same typed dyadic translations in every independent unit-support stencil.
    x=query.reshape(len(poses),128,2)[0].astype(float)-poses[0].astype(float)
    if kernel=='w2':
        w=np.array([mass_oracle(radius,np.linalg.norm(s),256) for s in x])
    else:
        w=np.array([disc_mass([0.,0.],radius,s,1.,192,kernel=kernel) for s in x])

    def moment(s):
        if kernel=='w2':
            return first_weights([0.,0.],radius,s,1.,128)[0]
        return higher_first_weights([0.,0.],radius,s,1.,128,kernel=kernel)

    if degree>0:
        if kernel=='w2':
            first,covariance=map(np.asarray,zip(*(first_weights([0.,0.],radius,s,1.,128) for s in x)))
        else:
            first=np.array([moment(s) for s in x])
        values=np.column_stack((w,first+x*w[:,None]))
        if degree>=2:
            tensor=np.array([second_weights([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
            if degree==3:
                third=np.array([third_weights([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
                alphas=monomials(2,3)
                raw=dict(zip(alphas,np.column_stack((w,first,tensor[:,(0,0,1),(0,1,1)],third)).T))
                cubic=[sum(comb(a,i)*comb(b,j)*x[:,0]**(a-i)*x[:,1]**(b-j)*raw[i,j]
                           for i in range(a+1) for j in range(b+1)) for a,b in alphas[-4:]]
            tensor+=first[:,:,None]*x[:,None,:]+x[:,:,None]*first[:,None,:]+w[:,None,None]*x[:,:,None]*x[:,None,:]
            values=np.column_stack((values,tensor[:,(0,0,1),(0,1,1)]))
            if degree==3:
                values=np.column_stack((values,*cubic))
        if operator=="coefficient-load":
            load=values.sum(axis=0)[:,None]*np.array([[.625,-.25]])
            return (np.broadcast_to(load,coefficients.shape),)
        value=np.einsum('na,eac->enc',values,coefficients).reshape(len(query),2)
        if operator=="value":
            return (value,)
        if operator in ("hessian","jet-hessian","jet-hessian-load"):
            hess=np.array([disc_hessian([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
            linear=np.array([first_weight_hessian([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
            hessians=np.concatenate((hess[:,None,:,:],linear+x[:,:,None,None]*hess[:,None,:,:]),axis=1)
            if degree>=2:
                quadratic=np.array([second_weight_hessian([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
                if degree==3:
                    cub=np.array([third_weight_hessian([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
                    h3=cub[:,(0,0,0,1),(0,0,1,1),(0,1,1,1),:,:]
                    raw=dict(zip(monomials(2,3),np.concatenate((hess[:,None],linear,quadratic[:,(0,0,1),(0,1,1)],h3),axis=1).transpose(1,0,2,3)))
                    cubic_hess=[sum(comb(a,i)*comb(b,j)*x[:,0,None,None]**(a-i)*x[:,1,None,None]**(b-j)*raw[i,j]
                                    for i in range(a+1) for j in range(b+1)) for a,b in monomials(2,3)[-4:]]
                quadratic+=linear[:,:,None,:,:]*x[:,None,:,None,None]+x[:,:,None,None,None]*linear[:,None,:,:,:]
                quadratic+=x[:,:,None,None,None]*x[:,None,:,None,None]*hess[:,None,None,:,:]
                hessians=np.concatenate((hessians,quadratic[:,(0,0,1),(0,1,1),:,:]),axis=1)
                if degree==3:
                    hessians=np.concatenate((hessians,np.stack(cubic_hess,axis=1)),axis=1)
            field_hess=np.einsum('najk,eac->encjk',hessians,coefficients).reshape(len(query),2,2,2)
            if operator=="hessian":
                return (field_hess[:,:,0,1],)
        if kernel!='w2':
            covariance=np.array([higher_weighted_gradient([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
        grad=np.array([disc_gradient([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
        gradients=np.concatenate((grad[:,None,:],covariance+x[:,:,None]*grad[:,None,:]),axis=1)
        if degree>=2:
            weighted=np.array([second_weight_gradient([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
            if degree==3:
                third=np.array([third_weight_gradient([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
                g3=third[:,(0,0,0,1),(0,0,1,1),(0,1,1,1),:]
                raw=dict(zip(monomials(2,3),np.concatenate((grad[:,None,:],covariance,weighted[:,(0,0,1),(0,1,1),:],g3),axis=1).transpose(1,0,2)))
                cubic=[sum(comb(a,i)*comb(b,j)*x[:,0,None]**(a-i)*x[:,1,None]**(b-j)*raw[i,j]
                           for i in range(a+1) for j in range(b+1)) for a,b in monomials(2,3)[-4:]]
            weighted+=covariance[:,:,None,:]*x[:,None,:,None]+x[:,:,None,None]*covariance[:,None,:,:]
            weighted+=x[:,:,None,None]*x[:,None,:,None]*grad[:,None,None,:]
            gradients=np.concatenate((gradients,weighted[:,(0,0,1),(0,1,1),:]),axis=1)
            if degree==3:
                gradients=np.concatenate((gradients,np.stack(cubic,axis=1)),axis=1)
        derivative=np.einsum('naj,eac->encj',gradients,coefficients).reshape(len(query),2,2)
        if operator=="gradient":
            return (derivative[:,:,0],)
        result=(value,derivative,np.trace(derivative,axis1=1,axis2=2),derivative[:,1,0]-derivative[:,0,1])
        if operator in ("jet-hessian","jet-hessian-load"):
            result=(value,derivative,field_hess,np.trace(field_hess,axis1=2,axis2=3),*result[2:])
        if operator in ("jet-load","jet-hessian-load"):
            load=np.einsum('naj,cj->ac',gradients,np.array([[.25,-.5],[.625,.75]]))
            if operator=="jet-hessian-load":
                load+=np.trace(hessians,axis1=-2,axis2=-1).sum(axis=0)[:,None]*[.0625,-.125]
            result=(*result,np.broadcast_to(load,coefficients.shape))
        return result
    if operator in ("gradient","jet","jet-load"):
        grad=np.array([disc_gradient([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
    if operator in ("hessian","jet","jet-load"):
        hess=np.array([disc_hessian([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
    if operator=="value":
        return (np.einsum('n,ec->enc',w,coefficients).reshape(len(query),-1),)
    if operator=="gradient":
        return (np.einsum('n,ec->enc',grad[:,0],coefficients).reshape(len(query),-1),)
    if operator=="hessian":
        return (np.einsum('n,ec->enc',hess[:,0,1],coefficients).reshape(len(query),-1),)
    if operator=="coefficient-load":
        return (np.broadcast_to(w.sum()*np.array([[.625,-.25]]),(len(poses),1,2)),)
    if operator in ("jet","jet-load"):
        values=np.einsum('n,ec->enc',w,coefficients).reshape(len(query),2)
        gradients=np.einsum('na,ec->enca',grad,coefficients).reshape(len(query),2,2)
        hessians=np.einsum('nab,ec->encab',hess,coefficients).reshape(len(query),2,2,2)
        laplacian=np.trace(hessians,axis1=-2,axis2=-1)
        divergence=np.trace(gradients,axis1=-2,axis2=-1)
        curl=gradients[:,1,0]-gradients[:,0,1]
        expected=(values,gradients,hessians,laplacian,divergence,curl)
        if operator=="jet-load":
            weights=grad@np.array([[.25,-.5],[.625,.75]]).T+np.trace(hess,axis1=-2,axis2=-1)[:,None]*[.0625,-.125]
            expected=(*expected,np.broadcast_to(weights.sum(axis=0),(len(poses),1,2)))
        return expected
    resistance,skeleton,fluid=coefficients
    if skeleton_degree in (2,3):
        samples=[]
        for e in range(min(2,len(poses))):
            gradient=np.zeros((2,2)) if fluid_gradient is None else fluid_gradient[e]
            samples.append([quadratic_disc_material((0.,0.),radius,site,1.,resistance[e],skeleton[e],
                                                    fluid[e],gradient,1.,kernel=kernel) for site in x])
        take=np.arange(len(poses))%len(samples)
        dual,power,pullback,compact,forcing,rhs=(np.asarray(array)[take] for array in zip(*(zip(*v) for v in samples)))
        if operator=="material-integrals":
            return compact.reshape(len(query),2,2),forcing.reshape(len(query),2)
        reactions=dual.sum(axis=1)
        if operator=="torque":
            torque=-.125*reactions[:,0,1]-.25*reactions[:,0,0]+reactions[:,1,1]-reactions[:,2,0]
            return reactions[:,0],torque
        result=(-dual[:,:,0].reshape(len(query),2),reactions,power.ravel(),np.array([power.sum()]))
        if fluid_gradient is not None:
            result=(*result,pullback.reshape(len(query),2,2),rhs.reshape(len(query),2))
        return result
    if skeleton_degree==1:
        first=np.array([moment(s) for s in x])
        second=np.array([second_weights([0.,0.],radius,s,1.,128,kernel=kernel) for s in x])
        slopes=skeleton[:,1:,:]
        base=skeleton[:,0,:]
        delta=fluid[:,None,:]-base[:,None,:]-np.einsum('nj,ejc->enc',x,slopes)
        stress=np.einsum('eij,enj->eni',resistance,delta)
        if fluid_gradient is not None:
            slopes=slopes-fluid_gradient.transpose(0,2,1)
        response=np.einsum('eij,ekj->eki',resistance,slopes)
        force=w[None,:,None]*stress-np.einsum('nk,eki->eni',first,response)
        modal=first[None,:,:,None]*stress[:,:,None,:]-np.einsum('nlk,eki->enli',second,response)
        gradient=-modal.transpose(0,1,3,2).reshape(len(query),2,2)
        modal+=x[None,:,:,None]*force[:,:,None,:]
        if operator=="material-integrals":
            a=np.einsum('n,eij->enij',w,resistance)
            b=np.einsum('n,ei->eni',w,np.einsum('eij,ej->ei',resistance,base))
            b+=np.einsum('nk,eki->eni',first+w[:,None]*x,response)
            return a.reshape(len(query),2,2),b.reshape(len(query),2)
        reaction=force.sum(axis=1)
        first_traction=modal.sum(axis=1)
        if operator=="torque":
            torque=(-.125*reaction[:,1]-.25*reaction[:,0])+first_traction[:,0,1]-first_traction[:,1,0]
            return reaction,torque
        power=w[None,:]*np.einsum('eni,eni->en',delta,stress)
        power-=2*np.einsum('eni,nk,eki->en',stress,first,slopes)
        power+=np.einsum('nlk,eli,eki->en',second,slopes,response)
        reactions=np.concatenate((reaction[:,None,:],first_traction),axis=1)
        result=(-force.reshape(len(query),2),reactions,power.ravel(),np.array([power.sum()]))
        if fluid_gradient is not None:
            lhs=w[None,:,None]*np.einsum('eij,ej->ei',resistance,fluid)[:,None,:]
            result=(*result,gradient,(lhs-force).reshape(len(query),2))
        return result
    delta=fluid-skeleton
    response=np.einsum('eij,ej->ei',resistance,delta)
    forces=-np.einsum('n,ei->eni',w,response)
    power=np.einsum('en,ei,ei->en',np.broadcast_to(w,(len(poses),len(w))),response,delta)
    reactions=-forces.sum(axis=1)
    if operator=="material-integrals":
        a=np.einsum('n,eij->enij',w,resistance).reshape(len(query),2,2)
        b=np.einsum('n,eij,ej->eni',w,resistance,skeleton).reshape(len(query),2)
        return a,b
    if operator=="torque":
        first=np.array([moment(s) for s in x])
        arm=first+(x-[.125,-.25])*w[:,None]
        torque=np.einsum('n,e->e',arm[:,0],response[:,1])-np.einsum('n,e->e',arm[:,1],response[:,0])
        return reactions,torque
    return forces.reshape(len(query),2),reactions[:,None,:],power.ravel(),np.array([power.sum()])


def case(device,precision,operator,count,repeats,degree,skeleton_degree,kernel,affine,*,radius=4.,contained=False,long_arc=False,periodic=False):
    centers,queries,_,live,_=fixture(count,precision,"gradient",radius,kernel,
                                     contained=contained,long_arc=long_arc)
    supports=np.ones(count,dtype=precision)
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=="float32" else wp.vec3d
    arr=lambda value:wp.array(value,dtype=real,device=device)
    h=arr(supports)
    if periodic:
        corner_min,corner_max=centers.min(axis=0),centers.max(axis=0)
        centre=.5*(corner_min+corner_max)
        period=(corner_max-corner_min)+16.
        origin=np.array([.25,.5],dtype=precision)
        if operator in ("material","material-integrals","torque"):
            # Place the first authored disc across both seams without moving
            # its physical stencil relative to the wall.
            origin+=centre-centers[0]
        world=(queries-centre+origin)%period
        q2=arr(world)
        domain=SimpleNamespace(dim=2,min=arr([0.,0.]),max=arr(period),
                               periodic=wp.array([True,True],dtype=wp.bool,device=device))
        slots=makeHashMapSlots(count,domain,arr([1.]),device=device)
        grid=slots.update_device(q2,h)
        g=Geometry.discs(arr(centers-centre),wp.full(len(centers),radius,dtype=real,device=device))
        search=DeviceSearch(g,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                            cell_capacity=len(centers)*196,image_capacity=len(centers)*9,device=device,
                            periodic=domain.periodic,domain_max=domain.max,frame=(arr(origin),arr(np.eye(2))))
        q3=wp.empty(count,dtype=vec,device=device)
        frame_status=wp.empty(1,dtype=int,device=device)
        search.local_queries_device(q2,out=q3,status=frame_status)
    else:
        grid,width,bound,_,slots=typed_core_grid(queries,supports,device,precision,
                                                 domain_min=(-8.,-8.),domain_max=tuple(queries.max(axis=0)+8.))
        g=Geometry.discs(arr(centers),wp.full(len(centers),radius,dtype=real,device=device))
        search=DeviceSearch(g,particle_grid=grid,cell_width=width,support_bound=bound,
                            cell_capacity=len(centers)*196,device=device)
        q2=arr(queries)
        q3=wp.array(np.pad(queries,((0,0),(0,1))),dtype=vec,device=device)
    multiplier=np.where(np.arange(len(centers))%2,1.25,.875).astype(precision)
    transpose=operator in ("coefficient-load","jet-load","jet-hessian-load")
    if operator in ("material","material-integrals","torque"):
        d=multiplier[:,None,None]*np.array([[1.5,.25],[.25,.75]],dtype=precision)
        v=multiplier[:,None]*np.array([.25,-.125],dtype=precision)
        if skeleton_degree:
            slope=multiplier[:,None,None]*np.array([[0.,.1875],[-.1875,0.]],dtype=precision)
            v=np.concatenate((v[:,None,:],slope),axis=1)
            if skeleton_degree>=2:
                quadratic=np.array([[.015625,-.046875],[.03125,.015625],[-.015625,.03125]],dtype=precision)
                v=np.concatenate((v,multiplier[:,None,None]*quadratic[None]),axis=1)
                if skeleton_degree==3:
                    cubic=np.array([[.00390625,-.0078125],[-.00390625,.00390625],[.0078125,.00390625],[-.0078125,.00390625]],dtype=precision)
                    v=np.concatenate((v,multiplier[:,None,None]*cubic[None]),axis=1)
        u=np.broadcast_to(np.array([.875,.625],dtype=precision),(len(centers),2))
        supplied=u[:,:,None]*np.array([1.5,-.75],dtype=precision)[None,None,:] if affine else None
        expected=oracle(queries,centers,(d,v,u),operator,degree,skeleton_degree,kernel,supplied,radius=radius)
        controls=v if skeleton_degree else v[:,None,:]
        model=AffineResistanceMaterial if affine else ResistanceMaterial
        m=model(g,arr(d[:,None,:,:]),arr(controls),velocity_degree=skeleton_degree)
        ev=m.compile(kernel=kernel,precision=precision,device=device,search=search)
        if operator=="material-integrals":
            batch=ev.prepare_integrals_device(q3,h,pair_capacity=live)
            inner=batch.batch
            operation=batch.launch
            outputs=(batch.resistance,batch.forcing)
        else:
            batch=ev.prepare_device(q3,h,pair_capacity=live)
            inner=batch.batch
            fluid=arr(np.repeat(u,128,axis=0))
            masses=wp.full(count,1.,dtype=real,device=device)
            gradient=arr(np.repeat(supplied,128,axis=0)) if affine else None
            if operator=="torque":
                owner=wp.array(np.arange(len(centers),dtype=np.int32),dtype=int,device=device)
                body=batch.prepare_body_loads(owner,len(centers))
                authored=centers-centre+origin if periodic else centers
                origins=arr(authored+np.array([.125,-.25],dtype=precision))
                if skeleton_degree:
                    def operation():
                        batch.apply_device(fluid,masses,gradient)
                        return body.apply_device(origins)
                else:
                    operation=lambda:body.apply_device(origins,velocity=fluid,masses=masses)
                outputs=(body.force,body.torque)
            else:
                operation=lambda:batch.apply_device(fluid,masses,gradient)
                outputs=(batch.force,batch.reaction,batch.power,batch.dissipation)
                if affine:
                    outputs=(*outputs,batch.gradient_load,batch.rhs)
    else:
        coefficients=multiplier[:,None]*np.array([.75,-.25],dtype=precision)
        if degree>0:
            slopes=np.array([[.25,-.0625],[.125,.25]],dtype=precision)
            coefficients=np.concatenate((coefficients[:,None,:],multiplier[:,None,None]*slopes[None]),axis=1)
        if degree>=2:
            quadratic=np.array([[.0625,-.015625],[.03125,.0625],[.125,.03125]],dtype=precision)
            coefficients=np.concatenate((coefficients,multiplier[:,None,None]*quadratic[None]),axis=1)
        if degree==3:
            cubic=np.array([[.03125,.0625],[.125,.03125],[-.0625,.015625],[.03125,-.125]],dtype=precision)
            coefficients=np.concatenate((coefficients,multiplier[:,None,None]*cubic[None]),axis=1)
        expected=oracle(queries,centers,coefficients,operator,degree,kernel=kernel,radius=radius)
        field=PolynomialField(g,arr(coefficients),degree=degree) if degree else PolynomialField.constant(g,arr(coefficients))
        derivative={"gradient":(0,),"hessian":(0,1)}.get(operator,())
        jet=operator in ("jet","jet-load","jet-hessian","jet-hessian-load")
        with_hessian=jet and (degree==0 or operator in ("jet-hessian","jet-hessian-load"))
        ev=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=search,
                          derivative=derivative,differential=jet,hessian=with_hessian)
        batch=ev.prepare_device(q3,h,pair_capacity=live,transpose=transpose)
        inner=batch
        operation=batch.launch
        outputs=(batch.values,)
        if jet:
            names=("values","gradient","hessian","laplacian","divergence","curl")
            if not with_hessian:
                names=("values","gradient","divergence","curl")
            outputs=tuple(getattr(batch,x) for x in names)
        if transpose:
            volumes=wp.full(count,1.,dtype=real,device=device)
            loads=wp.empty_like(field.coefficients)
            if jet:
                gradient=arr(np.broadcast_to([[.25,-.5],[.625,.75]],(count,2,2)))
                rhs=dict(gradient=gradient)
                if with_hessian:
                    rhs["laplacian"]=arr(np.broadcast_to([.0625,-.125],(count,2)))
                operation=lambda:batch.launch(loads=rhs,volumes=volumes,coefficient_loads=loads)
                outputs=(*outputs,loads)
            else:
                rhs=arr(np.broadcast_to([.625,-.25],(count,2)))
                operation=lambda:batch.transpose_device(rhs,volumes,loads)
                outputs=(loads,)

    def complete():
        if periodic:
            search.local_queries_device(q2,out=q3,status=frame_status)
        batch.update_device(q3,h)
        operation()

    def with_core():
        slots.update_device(q2,h)
        complete()

    _,first=setup_time(operation,device)
    assert inner.neighbors.check()==live and not inner.pairs.capacity and not inner.work.capacity
    timings,audits={},{}
    pool=CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    for label,action in (("evaluate",operation),("complete",complete),("with_core",with_core)):
        timings[label]=rates(action,device,repeats,count,live)
        audits[label]=warmed_audit(action,device,precision,pool)
    resources=action_resources(operation,device)
    batch.check()
    if operator=="torque":
        body.check()
    error=float(max(np.max(abs(x.numpy()-y)/(1.+abs(y))) for x,y in zip(outputs,expected)))
    budget=1e-5 if precision=="float32" else 1e-10
    warm=all(not any(a["native"].values()) for a in audits.values())
    return dict(precision=precision,operator=operator,degree=degree,skeleton_degree=skeleton_degree,kernel=kernel,affine=affine,
                radius_support=radius,contained=contained,long_arc=long_arc,periodic=periodic,
                queries=count,live=live,max_scaled_error=error,
                passed=error<=budget and warm,first_ms=first,timings=timings,audits=audits,resources=resources,
                storage_bytes=dict(geometry=g.array_bytes,search=search.array_bytes,batch=batch.bytes,
                                   workspace=inner.work.capacity,pairs=inner.pairs.capacity,
                                   reverse_csr=inner.neighbors.build_reverse))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("output",type=Path)
    parser.add_argument("--counts",nargs="+",type=int)
    parser.add_argument("--precisions",nargs="+",choices=PRECISIONS,default=PRECISIONS)
    parser.add_argument("--operators",nargs="+",choices=OPERATORS,default=OPERATORS[:-2])
    parser.add_argument("--degree",type=int,choices=(0,1,2,3),default=0)
    parser.add_argument("--radius-support",type=float,choices=(.375,.625,4.),default=4.)
    arc=parser.add_mutually_exclusive_group()
    arc.add_argument("--contained",action="store_true")
    arc.add_argument("--long-arc",action="store_true")
    parser.add_argument("--skeleton-degree",type=int,choices=(0,1,2,3),default=0)
    parser.add_argument("--kernel",choices=('w2','w4','w6','cubic'),default='w2')
    parser.add_argument("--fluid-affine",action='store_true')
    parser.add_argument("--repeats",type=int,default=7)
    parser.add_argument("--periodic",action="store_true")
    args=parser.parse_args()
    if args.degree==1 and set(args.operators)&{"material","material-integrals","torque"}:
        parser.error("degree-one field scaling uses the field operators")
    if set(args.operators)&{"jet-hessian","jet-hessian-load"} and args.degree not in (1,2,3):
        parser.error("explicit weighted Hessian jets use field degree one through three")
    if args.kernel!='w2' and args.radius_support<1 and set(args.operators)&{"hessian","jet-hessian","jet-hessian-load"}:
        parser.error("higher-kernel affine Hessian scaling uses resolved discs")
    if args.periodic and (args.radius_support!=4. or args.skeleton_degree or args.fluid_affine):
        parser.error("compact periodic scaling uses resolved fields and constant point materials")
    if args.degree==2 and set(args.operators)&{"material","material-integrals","torque"}:
        parser.error("degree-two scaling uses the field operators")
    if args.degree==3 and not set(args.operators)<={'value','coefficient-load','gradient','jet','jet-load','hessian','jet-hessian','jet-hessian-load'}:
        parser.error("degree-three scaling measures values, gradients and their coefficient loads")
    small_affine_integrals=args.skeleton_degree==1 and set(args.operators)=={"material-integrals"}
    if args.radius_support<1. and not small_affine_integrals and (
            args.degree>1 or (args.kernel=='w2' and args.degree!=1) or args.skeleton_degree):
        parser.error("sub-support scaling uses linear fields, constant models or affine compact integrals")
    if (args.contained and args.radius_support!=.375) or (args.long_arc and args.radius_support!=.625):
        parser.error("contained scaling uses radius/support .375 and long-arc scaling uses .625")
    if args.skeleton_degree>=2 and args.radius_support<1.:
        parser.error("higher skeleton scaling uses resolved discs")
    if args.skeleton_degree and (args.degree or not set(args.operators)<={'material','material-integrals','torque'}):
        parser.error("affine skeleton scaling measures only the material actions")
    if args.fluid_affine and (not args.skeleton_degree or not set(args.operators)<={'material','torque'}):
        parser.error("fluid-affine scaling measures material and torque with an authored polynomial skeleton")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("generated evidence must be outside the checkout")
    device=wp.get_device(args.device)
    counts=args.counts or COUNTS["cuda" if device.is_cuda else "cpu"]
    core=Path(warpSPHCore.__file__).resolve().parents[2]
    report=dict(source=provenance(),device=str(device),hardware=device.name,warp=wp.__version__,rows=[],
                core_source_files={str(p.relative_to(core)):sha256(p.read_bytes()).hexdigest()
                                   for p in sorted((core/"src").rglob("*.py"))})
    for precision in args.precisions:
        for operator in args.operators:
            for count in counts:
                row=case(device,precision,operator,count,args.repeats,args.degree,args.skeleton_degree,
                         args.kernel,args.fluid_affine,radius=args.radius_support,
                         contained=args.contained,long_arc=args.long_arc,periodic=args.periodic)
                report["rows"].append(row)
                args.output.write_text(json.dumps(report,indent=2)+"\n")
                print(precision,operator,count,row["max_scaled_error"],
                      *(round(t["million_pairs_per_second"],4) for t in row["timings"].values()),flush=True)
    if not all(row["passed"] for row in report["rows"]):
        raise SystemExit(1)


if __name__=="__main__":
    main()
