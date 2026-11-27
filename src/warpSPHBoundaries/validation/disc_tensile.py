"""Independent radial-shell integral of each original fifth-power gradient."""
import numpy as np

from .disc_directional import _radial_segments


def tensile_mass(center,radius,query,support,order=160,*,kernel='w2'):
    """Integrate the original fifth-power kernel on typed physical disc shells."""
    from .disc_gradient import shell_radii
    from .disc_weighted import higher_profile

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)/support
    r=radius/support
    full=min(1.,max(0.,r-distance))

    def integrand(rho):
        return rho*higher_profile(rho,kernel)**5

    rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
    value=2*np.pi*np.dot(dr,integrand(rho))
    if distance>0.:
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half,_ in _radial_segments(distance,r,knots,order):
            value+=np.dot(dr,2*half*integrand(rho))
    return value/support**8


def tensile_gradient(center,radius,query,support,order=160,*,kernel='w2'):
    towards=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(towards)
    if distance==0.:
        return np.zeros(2)
    magnitude=0.
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,_,sine in _radial_segments(distance/support,radius/support,knots,order):
        depth=1.-rho
        if kernel=='w2':
            value=(7/np.pi)*depth**4*(1+4*rho)
            slope=(140/np.pi)*rho*depth**3
        elif kernel=='w4':
            value=(9/np.pi)*depth**6*(1+6*rho+(35./3)*rho**2)
            slope=(168/np.pi)*rho*depth**5*(1+5*rho)
        elif kernel=='w6':
            value=(78/(7*np.pi))*depth**8*(1+8*rho+25*rho**2+32*rho**3)
            slope=(1716/(7*np.pi))*rho*depth**7*(1+7*rho+16*rho**2)
        elif kernel=='cubic':
            value=(80/(7*np.pi))*np.where(rho<.5,.5-3*rho**2+3*rho**3,depth**3)
            slope=(240/(7*np.pi))*np.where(rho<.5,rho*(2-3*rho),depth**2)
        else:
            raise ValueError('unknown disc tensile kernel')
        magnitude+=np.dot(10*rho*slope*value**4*sine,dr)
    return (magnitude/support**9)*(towards/distance)


def tensile_hessian(center,radius,query,support,order=160,*,kernel='w2'):
    """Straight angular integration of the physical disc boundary flux."""
    from .disc_gradient import nodes
    from .disc_weighted import higher_profile

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)/support
    radius=radius/support
    answer=np.zeros((2,2))
    gap=abs(distance-radius)
    if gap>=1.:
        return answer
    axis=np.array([1.,0.])
    if distance>0.:
        axis=offset/(distance*support)
    tangent=np.array([-axis[1],axis[0]])
    node,weight=nodes(order)

    def angle(limit):
        if distance==0. or limit>=distance+radius:
            return np.pi
        ratio=(limit-gap)*(limit+gap)/(4*radius*distance)
        return 2*np.arcsin(np.sqrt(np.clip(ratio,0.,1.)))

    stop=angle(1.)
    knot=angle(.5) if kernel=='cubic' and gap<.5 else 0.
    low=0.
    for up in (knot,stop):
        width=.5*(up-low)
        if width<=0.:
            continue
        u=low+width*(1+node)
        nx,ny=-np.cos(u),np.sin(u)
        solved=np.column_stack((distance+radius*nx,radius*ny))
        rho=np.linalg.norm(solved,axis=1)
        depth=1.-rho
        slope=_kernel_slope(rho,kernel)
        factor=-10*radius*width*weight*slope*higher_profile(rho,kernel)**4/rho
        answer[0,0]+=np.dot(factor,solved[:,0]*nx)
        answer[1,1]+=np.dot(factor,solved[:,1]*ny)
        low=up
    rotation=np.column_stack((axis,tangent))
    return (rotation@answer@rotation.T)/support**10


def _kernel_slope(rho,kernel):
    depth=np.maximum(0.,1.-rho)
    if kernel=='w2':
        return (140/np.pi)*rho*depth**3
    if kernel=='w4':
        return (168/np.pi)*rho*depth**5*(1+5*rho)
    if kernel=='w6':
        return (1716/(7*np.pi))*rho*depth**7*(1+7*rho+16*rho**2)
    return (240/(7*np.pi))*np.where(rho<.5,rho*(2-3*rho),depth**2)


def tensile_polygon_hessian(edges,query,support,order,*,kernel):
    from .disc_gradient import nodes
    from .disc_weighted import higher_profile

    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normals=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    y=a[:,None,:]+(.5*(node+1))[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(y,axis=-1)
    radial=-(2.5/support**10)*_kernel_slope(rho,kernel)*higher_profile(np.minimum(rho,1.),kernel)**4
    radial/=np.where(rho>0.,rho,1.)
    return np.einsum('nm,nmi,nj,m->ij',radial,y,normals,weight,optimize=True)


def tensile_first_weights(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent volume moments for y_i W^5 and y_i times its query gradient."""
    from .disc_gradient import shell_radii
    from .disc_weighted import higher_profile

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    r,d=radius/support,distance/support
    full=min(1.,max(0.,r-d))

    def profile(rho):
        return higher_profile(rho,kernel)

    def radial_slope(rho):
        return 5*rho**2*_kernel_slope(rho,kernel)*profile(rho)**4

    radii,weights=shell_radii(0.,full,order,split=kernel=='cubic')
    tangent=np.pi*np.dot(weights,radial_slope(radii))
    axial=tangent
    spatial=0.
    if distance>0.:
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half_angle,sine in _radial_segments(d,r,knots,order):
            cosine=(rho**2+(d-r)*(d+r))/(2*d*rho)
            slope=radial_slope(rho)
            spatial+=np.dot(dr,2*rho**2*profile(rho)**5*sine)
            axial+=np.dot(dr,(half_angle+sine*cosine)*slope)
            tangent+=np.dot(dr,(half_angle-sine*cosine)*slope)
    axis=offset/distance if distance>0. else np.zeros(2)
    covariance=tangent*np.eye(2)+(axial-tangent)*np.outer(axis,axis)
    return (spatial/support**7)*axis,covariance/support**8


def tensile_cross_weight(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent radial shell integral of the physical Cartesian cross moment."""
    from .disc_weighted import higher_profile

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    if distance==0.:
        return 0.
    d,r=distance/support,radius/support
    knots=(.5,) if kernel=='cubic' else ()
    difference=0.
    for rho,dr,_,sine in _radial_segments(d,r,knots,order):
        cosine=(rho**2+(d-r)*(d+r))/(2*d*rho)
        difference+=np.dot(dr,2*rho**3*higher_profile(rho,kernel)**5*sine*cosine)
    return difference*np.prod(offset/distance)/support**6


def tensile_polygon_cross_weight(edges,query,support,order=32,*,kernel='w2'):
    """Straight-side Green reference for the physical cross moment."""
    from .disc_gradient import nodes
    from .disc_weighted import higher_profile

    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normals=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    numerics=0.
    for start in range(0,len(a),128):
        chunk=slice(start,start+128)
        y=a[chunk,None,:]+(.5*(node+1))[None,:,None]*side[chunk,None,:]
        rho=np.linalg.norm(y,axis=-1)
        cap=np.minimum(rho,1.)
        first=np.minimum(cap,.5) if kernel=='cubic' else cap
        half=.5*first
        z=half[:,:,None]*(1.+node)
        green=half*((z**3*higher_profile(z,kernel)**5)@weight)
        if kernel=='cubic':
            half=.5*(cap-first)
            z=first[:,:,None]+half[:,:,None]*(1.+node)
            green+=half*((z**3*higher_profile(z,kernel)**5)@weight)
        normal_weight=np.sum(a[chunk]*normals[chunk],axis=1)
        profile=green*np.prod(y,axis=2)/rho**4
        numerics+=.5*np.dot(normal_weight,profile@weight)
    return numerics/support**6


def tensile_linear_hessian(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent volume contraction of y times the powered kernel Hessian."""
    from .disc_gradient import nodes
    from .disc_weighted import higher_profile

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    value=np.zeros((2,2,2))
    if distance==0.:
        return value
    axis=offset/distance
    tangent=np.array([-axis[1],axis[0]])
    node,weight=nodes(20)
    scale={'w2':140/np.pi,'w4':168/np.pi,'w6':1716/(7*np.pi),'cubic':240/(7*np.pi)}[kernel]
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,half,_ in _radial_segments(distance/support,radius/support,knots,order):
        angle=half[:,None]*node
        unit=np.cos(angle)[:,:,None]*axis+np.sin(angle)[:,:,None]*tangent
        cubic=np.einsum('rai,raj,rak->raijk',unit,unit,unit)
        diagonal=np.einsum('rai,jk->raijk',unit,np.eye(2))
        slope=_kernel_slope(rho,kernel)
        profile=higher_profile(rho,kernel)
        deficit=1.-rho
        if kernel=='w2':
            anisotropy=3*rho*deficit**2
        elif kernel=='w4':
            anisotropy=30*rho**2*deficit**4
        elif kernel=='w6':
            anisotropy=24*rho**2*deficit**6*(1+6*rho)
        else:
            anisotropy=np.where(rho<.5,3*rho,(1-rho**2)/rho)
        radial=5*scale*profile**4*anisotropy+20*profile**3*slope**2
        iso=-5*profile**4*slope/rho
        strength=radial[:,None,None,None,None]*cubic+iso[:,None,None,None,None]*diagonal
        volume=(dr*rho**2*half)[:,None]*weight
        value+=np.einsum('ra,raijk->ijk',volume,strength)
    return value/support**9


def tensile_polygon_linear_hessian(edges,query,support,order=48,*,kernel='w2'):
    """Straight-edge geometry reference for the fixed first-weight Hessian."""
    from .disc_gradient import nodes,polygon_gradient
    from .disc_weighted import higher_profile

    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    sides=b-a
    normals=sides[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    y=a[:,None,:]+.5*(node+1)[None,:,None]*sides[:,None,:]
    rho=np.linalg.norm(y,axis=-1)
    radial=-2.5*_kernel_slope(rho,kernel)*higher_profile(np.minimum(rho,1.),kernel)**4
    radial/=np.where(rho>0.,rho,1.)
    flux=np.einsum('em,ema,emj,ek,m->ajk',radial,y,y,normals,weight,optimize=True)
    gradient=polygon_gradient(edges,query,support,order,power=5,kernel=kernel)
    return flux/support**9+np.einsum('ak,j->ajk',np.eye(2),gradient)
