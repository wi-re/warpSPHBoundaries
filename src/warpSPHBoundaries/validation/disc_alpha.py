"""Independent circular shells and straight-edge flux for C2 projection."""
import numpy as np

from .disc_directional import _radial_segments
from .disc_gradient import nodes


def alpha_tensor(center,radius,query,support,order):
    towards=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(towards)
    r,d=radius/support,distance/support
    full=min(1.,max(0.,r-d))
    base=-140*full**2*(.5+full*(-1.+full*(.75-.2*full)))
    normal,tangent=base,base
    if d>0. and full<1.:
        for rho,dr,phi,sine in _radial_segments(d,r,(),order):
            cosine=((d-r)*(d+r)+rho*rho)/(2*d*rho)
            weight=-(140/np.pi)*rho*(1-rho)**3
            normal+=np.dot(weight*(phi+sine*cosine),dr)
            tangent+=np.dot(weight*(phi-sine*cosine),dr)
        axis=towards/distance
        return (tangent*np.eye(2)+(normal-tangent)*np.outer(axis,axis))/support**2
    return base*np.eye(2)/support**2


def alpha_polygon(edges,query,support,order):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    point=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    x,y=np.moveaxis(point,-1,0)
    rho2=x*x+y*y
    rho=np.sqrt(rho2)
    coeff=-(140/np.pi)*np.array([1.,-3.,3.,-1.])/(np.arange(4)+2)
    f=np.polynomial.polynomial.polyval(np.minimum(1.,rho),coeff)
    outside=rho>=1.
    f[outside]=coeff.sum()/rho2[outside]
    trace=.5*np.dot(np.sum(a*normal,axis=1),f@weight)
    radial=-(140/np.pi)*np.maximum(0.,1.-rho)**3
    rotated_flux=-y*normal[:,0,None]+x*normal[:,1,None]
    area=radial*rotated_flux/rho2
    diagonal=.5*np.sum((area*x*y)@weight)
    cross=-.125*np.sum((area*(x*x-y*y))@weight)
    return np.array([[.5*(trace+diagonal),cross],[cross,.5*(trace-diagonal)]])/support**2


def _profile(rho,kernel):
    if kernel=='w4':
        return -(168/np.pi)*(1-rho)**5*(1+5*rho)
    if kernel=='w6':
        return -(1716/(7*np.pi))*(1-rho)**7*(1+7*rho+16*rho**2)
    if kernel=='cubic':
        return -(240/(7*np.pi))*np.where(rho<.5,2-3*rho,(1-rho)**2/rho)
    return -(140/np.pi)*(1-rho)**3

def alpha_cartesian(center,radius,query,support,degree,order,*,kernel='w2'):
    """Independent polar cubature for query-centred projected moments."""
    direction=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(direction)
    r,d=radius/support,distance/support
    answer=np.zeros(degree+1)
    full=min(1.,max(0.,r-d))
    knots=(.5,) if kernel=='cubic' else ()
    if full:
        node,weight=nodes(order)
        integral=0.
        left=0.
        for right in (*[x for x in knots if x<full],full):
            half=.5*(right-left)
            rho=left+half*(1+node)
            integral+=half*np.dot(weight,rho**(degree-1)*_profile(rho,kernel))
            left=right
        if degree==2:
            answer=np.pi*integral*np.array([1.,0.,1.])
        elif degree==4:
            answer=integral*(np.pi/4)*np.array([3.,0.,1.,0.,3.])
    if distance>0. and full<1.:
        axis=direction/distance
        tangent=np.array([-axis[1],axis[0]])
        angles,weights=nodes(24)
        for rho,dr,phi,_ in _radial_segments(d,r,knots,order):
            theta=phi[:,None]*angles
            ray=np.cos(theta)[:,:,None]*axis+np.sin(theta)[:,:,None]*tangent
            scale=(rho**(degree-1)*_profile(rho,kernel)*dr*phi)[:,None]*weights
            for i in range(degree+1):
                answer[i]+=np.sum(scale*ray[:,:,0]**(degree-i)*ray[:,:,1]**i)
    return support**(degree-4)*answer


def alpha_cartesian_polygon(edges,query,support,degree,order,*,kernel='w2'):
    """Straight-edge reference for projected monomials."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weights=nodes(order)
    y=a[:,None,:]+(.5*(node+1))[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(y,axis=-1)
    limit=np.minimum(1.,rho)
    if degree==2:
        from .disc_weighted import higher_profile

        primitive=higher_profile(limit,kernel)-higher_profile(0.,kernel)
        radial=.5*primitive/rho**4
    else:
        local,radial_weights=nodes(24)
        cap=np.minimum(limit,.5) if kernel=='cubic' else limit
        half=.5*cap
        r=half[:,:,None]*(1+local)
        primitive=half*((r**(degree-1)*_profile(r,kernel))@radial_weights)
        if kernel=='cubic':
            width=.5*(limit-cap)
            r=cap[:,:,None]+width[:,:,None]*(1+local)
            primitive+=width*((r**(degree-1)*_profile(r,kernel))@radial_weights)
        radial=.5*primitive/rho**(degree+2)
    measure=radial*np.sum(a*normal,axis=1)[:,None]*weights
    return support**(degree-4)*np.array([
        np.sum(measure*y[:,:,0]**(degree-i)*y[:,:,1]**i) for i in range(degree+1)
    ])


def alpha_fixed_distance(center,radius,query,support,order,*,kernel='w2'):
    """Direct integration against a supplied affine wall-distance coordinate."""
    direction=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(direction)
    axis=direction/distance
    tangent=np.array([-axis[1],axis[0]])
    node,weight=nodes(24)
    result=np.zeros((3,2,2))
    # This independent oracle is used at an exterior fluid site.
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,phi,_ in _radial_segments(distance/support,radius/support,knots,order):
        angle=phi[:,None]*node
        ray=np.cos(angle)[:,:,None]*axis+np.sin(angle)[:,:,None]*tangent
        offset=(support*rho)[:,None,None]*ray
        signed=(distance-radius)-offset@axis
        integrand=(rho*_profile(rho,kernel)*dr*phi/support**2)[:,None]*weight
        moment=np.stack((np.ones_like(signed),signed,signed**2))
        result+=np.einsum('ran,ram,kra,ra->knm',ray,ray,moment,integrand,optimize=True)
    return result
