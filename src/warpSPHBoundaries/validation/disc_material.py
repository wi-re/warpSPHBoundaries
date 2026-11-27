"""Independent physical integration for disc drag material verification."""

import numpy as np

from .disc_directional import _radial_segments
from .disc_gradient import nodes,shell_radii
from .disc_weighted import higher_profile


def _integrand(y,weights,offset,resistance,controls,velocity,gradient,mass):
    x,z=np.moveaxis(y+offset,-1,0)
    columns=(np.ones_like(x),x,z,x*x,x*z,z*z)
    if len(controls)==10:
        columns=(*columns,x*x*x,x*x*z,x*z*z,z*z*z)
    basis=np.stack(columns,axis=-1)
    skeleton=basis@controls
    du=velocity+y@gradient.T-skeleton
    traction=du@resistance.T
    qa=np.asarray(weights,dtype=float).ravel()
    y=y.reshape(-1,2)
    basis=basis.reshape(-1,len(controls))
    traction=traction.reshape(-1,2)
    dual=mass*np.einsum('n,na,ni->ai',qa,basis,traction,optimize=True)
    power=mass*np.einsum('n,ni,ni->',qa,du.reshape(-1,2),traction,optimize=True)
    pullback=-mass*np.einsum('n,nj,ni->ij',qa,y,traction,optimize=True)
    compact=qa.sum()*resistance
    forcing=np.einsum('n,ni->i',qa,skeleton.reshape(-1,2))@resistance.T
    rhs=compact@velocity-np.einsum("n,ni->i",qa,traction)
    return dual,power,pullback,compact,forcing,rhs


def quadratic_disc_material(center,radius,query,support,resistance,controls,velocity,gradient,mass,*,kernel,order=96):
    offset=np.asarray(query,dtype=float)-np.asarray(center,dtype=float)
    d=np.linalg.norm(offset)/support
    r=radius/support
    full=np.clip(r-d,0.,1.)
    axis=-offset/(d*support) if d else np.array([1.,0.])
    tangent=np.array([-axis[1],axis[0]])
    angles,aweight=nodes(24)
    y,weights=[],[]

    def shell(rho,dr,half):
        theta=half[:,None]*angles
        coord=support*rho[:,None,None]*(np.cos(theta)[:,:,None]*axis+np.sin(theta)[:,:,None]*tangent)
        integral=(dr*rho*half*higher_profile(rho,kernel))[:,None]*aweight
        y.append(coord.reshape(-1,2))
        weights.append(integral.ravel())

    if full>0.:
        rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
        shell(rho,dr,np.full(len(rho),np.pi))
    if d:
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half,_ in _radial_segments(d,r,knots,order):
            shell(rho,dr,half)
    if not weights:
        return np.zeros((len(controls),2)),0.,np.zeros((2,2)),np.zeros((2,2)),np.zeros(2),np.zeros(2)
    return _integrand(np.concatenate(y),np.concatenate(weights),offset,resistance,controls,velocity,gradient,mass)


def quadratic_mesh_material(vertices,center,query,support,resistance,controls,velocity,gradient,mass,*,kernel,order=64):
    """Independent inscribed fan integration for geometry refinement."""
    offset=np.asarray(query,dtype=float)-np.asarray(center,dtype=float)
    a=vertices.astype(float)-center
    b=np.roll(a,-1,axis=0)
    node,weight=nodes(order)
    radial=.5*(node+1)
    angle,angular_weight=nodes(12)
    angle=.5*(angle+1)
    sector=a[:,None,:]+angle[None,:,None]*(b-a)[:,None,:]
    relative=radial[None,None,:,None]*sector[:,:,None,:]-offset
    rho=np.minimum(1.,np.linalg.norm(relative,axis=-1)/support)
    determinant=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    weights=(.25/support**2)*(determinant[:,None,None]*angular_weight[None,:,None]*(radial*weight)[None,None,:])
    return _integrand(relative,weights*higher_profile(rho,kernel),offset,resistance,controls,velocity,gradient,mass)
