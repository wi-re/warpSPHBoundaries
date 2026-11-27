"""Independent volume integrals of the C2 spatial weights."""
import numpy as np

from .disc_directional import _radial_segments
from .disc_gradient import nodes,polygon_mass


def higher_profile(radius,kernel):
    if kernel=='w2':
        return (7/np.pi)*(1-radius)**4*(1+4*radius)
    if kernel=='w4':
        return (9/np.pi)*(1-radius)**6*(1+6*radius+(35./3)*radius**2)
    if kernel=='w6':
        return (78/(7*np.pi))*(1-radius)**8*(1+8*radius+25*radius**2+32*radius**3)
    if kernel=='cubic':
        return (80/(7*np.pi))*((1-radius)**3-4*np.maximum(0.,.5-radius)**3)
    raise ValueError('unknown higher disc kernel')


def higher_first_weights(center,radius,query,support,order,*,kernel):
    towards=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(towards)
    if distance==0.:
        return np.zeros(2)
    splits=(.5,) if kernel=='cubic' else ()
    value=sum(np.dot(2*rho**2*sine*higher_profile(rho,kernel),dr)
              for rho,dr,_,sine in _radial_segments(distance/support,radius/support,splits,order))
    return (support*value/distance)*towards


def higher_weighted_gradient(center,radius,query,support,order,*,kernel):
    towards=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(towards)
    d,r=distance/support,radius/support
    full=min(1.,max(0.,r-d))

    def profile(rho):
        if kernel=='w4':
            return (168/np.pi)*rho**3*(1-rho)**5*(1+5*rho)
        if kernel=='w6':
            return (1716/(7*np.pi))*rho**3*(1-rho)**7*(1+7*rho+16*rho**2)
        return (240/(7*np.pi))*rho**2*np.where(rho<.5,rho*(2-3*rho),(1-rho)**2)

    from .disc_gradient import shell_radii
    rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
    radial=tangent=np.pi*np.dot(profile(rho),dr)
    if distance>0. and full<1.:
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,phi,sine in _radial_segments(d,r,knots,order):
            cosine=((d-r)*(d+r)+rho*rho)/(2*d*rho)
            value=profile(rho)
            radial+=np.dot(value*(phi+sine*cosine),dr)
            tangent+=np.dot(value*(phi-sine*cosine),dr)
        axis=towards/distance
        return tangent*np.eye(2)+(radial-tangent)*np.outer(axis,axis)
    return tangent*np.eye(2)


def polygon_higher_first(edges,query,support,order,*,kernel):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    outward=side[:,::-1]*[1.,-1.]
    node,quad=nodes(order)
    radial,radial_quad=nodes(18)
    xy=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    rho=np.minimum(1.,np.linalg.norm(xy,axis=-1))
    flux=np.empty_like(rho)
    for start in range(0,len(edges),256):
        stop=start+256
        lower=rho[start:stop]
        middle=np.maximum(.5,lower) if kernel=='cubic' else lower
        total=np.zeros_like(lower)
        for lo,hi in ((lower,middle),(middle,1.)):
            half=.5*(hi-lo)
            r=lo[:,:,None]+half[:,:,None]*(radial+1.)
            total+=half*((r*higher_profile(r,kernel))@radial_quad)
        flux[start:stop]=total
    return -.5*support*np.einsum('ni,n->i',outward,flux@quad)


def polygon_higher_weighted_gradient(edges,query,support,order,*,kernel):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    y=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    profile=higher_profile(np.minimum(1.,np.linalg.norm(y,axis=-1)),kernel)
    flux=np.einsum('nmi,nj,nm,m->ij',y,normal,profile,weight,optimize=True)
    return polygon_mass(edges,query,support,order,kernel=kernel)*np.eye(2)-.5*flux


def first_weights(center,radius,query,support,order=128):
    """Return the physical first moment and its kernel-gradient tensor."""
    towards = np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    norm = np.linalg.norm(towards)
    d,r = norm/support,radius/support
    full = min(1.,max(0.,r-d))
    if full == 1.:
        return np.zeros(2),np.eye(2)
    full_tensor = 140*full**4*(1./4+full*(-3./5+full*(1./2-full/7)))
    tangent,radial = full_tensor,full_tensor
    moment = 0.
    if norm == 0.:
        return np.zeros(2),full_tensor*np.eye(2)
    for rho,dr,phi,sine in _radial_segments(d,r,(),order):
        cosine = ((d-r)*(d+r)+rho*rho)/(2*d*rho)
        depth = (1.-rho)
        w = (7./np.pi)*depth**4*(1+4*rho)
        slope = (140./np.pi)*rho**3*depth**3
        moment += 2*support*np.dot(w*rho*rho*sine,dr)
        tangent += np.dot(slope*(phi-sine*cosine),dr)
        radial += np.dot(slope*(phi+sine*cosine),dr)
    axis = towards/norm
    return moment*axis,tangent*np.eye(2)+(radial-tangent)*np.outer(axis,axis)


def first_weight_hessian(center,radius,query,support,order=128,*,kernel='w2'):
    """Integrate the Cartesian kernel Hessian times the query-relative offset."""
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    value=np.zeros((2,2,2))
    if distance==0.:
        return value
    axis=offset/distance
    tangent=np.array([-axis[1],axis[0]])
    nodes_angle,weights=nodes(20)
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,half_angle,_ in _radial_segments(distance/support,radius/support,knots,order):
        angle=half_angle[:,None]*nodes_angle
        unit=np.cos(angle)[:,:,None]*axis+np.sin(angle)[:,:,None]*tangent
        angular=np.einsum('rai,raj,rak->raijk',unit,unit,unit)
        diagonal=np.einsum('rai,jk->raijk',unit,np.eye(2))
        depth=1-rho
        if kernel=='w2':
            scale=140/np.pi
            radial=3*rho*depth**2
            iso=depth**3
        elif kernel=='w4':
            scale=168/np.pi
            radial=30*rho**2*depth**4
            iso=depth**5*(1+5*rho)
        elif kernel=='w6':
            scale=1716/(7*np.pi)
            radial=24*rho**2*depth**6*(1+6*rho)
            iso=depth**7*(1+7*rho+16*rho**2)
        elif kernel=='cubic':
            scale=240/(7*np.pi)
            radial=np.where(rho<.5,3*rho,(1-rho**2)/rho)
            iso=np.where(rho<.5,2-3*rho,depth**2/rho)
        else:
            raise ValueError('unknown first Hessian kernel')
        tensor=radial[:,None,None,None,None]*angular-iso[:,None,None,None,None]*diagonal
        volume=(dr*scale*rho**2*half_angle)[:,None]*weights
        value+=np.einsum('ra,raijk->ijk',volume,tensor)
    return value/support


def polygon_linear_hessian(edges,center,query,support,order,*,kernel='w2'):
    """Integrate the fixed physical affine Hessian via straight-edge flux."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    y=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    delta=(np.asarray(query,dtype=float)-center)/support
    radius=np.minimum(1.,np.linalg.norm(y,axis=-1))
    depth=1.-radius
    W=higher_profile(radius,kernel)
    if kernel=='w2':
        radial=(140/np.pi)*depth**3
    elif kernel=='w4':
        radial=(168/np.pi)*depth**5*(1+5*radius)
    elif kernel=='w6':
        radial=(1716/(7*np.pi))*depth**7*(1+7*radius+16*radius**2)
    else:
        radial=(240/(7*np.pi))*np.where(radius<.5,2-3*radius,depth**2/np.where(radius>0,radius,1.))
    gradient=-radial[:,:,None]*y
    aff=np.einsum('nmi,nmj,nk,m->ijk',y+delta,gradient,normal,weight,optimize=True)
    surface=np.einsum('nm,nj,m->j',W,normal,weight,optimize=True)
    return (.5/support)*(aff-np.einsum('ik,j->ijk',np.eye(2),surface))


def _kernel_slope(rho,kernel):
    depth=1.-rho
    if kernel=='w2':
        return -(140/np.pi)*depth**3,(420/np.pi)*depth**2
    if kernel=='cubic':
        radii=np.where(rho>0.,rho,1.)
        slope=-(240/(7*np.pi))*np.where(rho<.5,2-3*rho,depth**2/radii)
        derivative=(240/(7*np.pi))*np.where(rho<.5,3.,1./radii**2-1.)
        return slope,derivative
    if kernel=='w4':
        return -(168/np.pi)*depth**5*(1+5*rho),(5040/np.pi)*rho*depth**4
    shape=1+7*rho+16*rho**2
    return -(1716/(7*np.pi))*depth**7*shape,(41184/(7*np.pi))*rho*(1+6*rho)*depth**6


def second_weight_hessian(center,radius,query,support,order=128,*,kernel="w2"):
    """Independent shell integral of y_a y_b times the Cartesian kernel Hessian."""
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    r,d=float(radius)/float(support),distance/float(support)
    identity=np.eye(2)
    one=np.einsum('ab,jk->abjk',identity,identity)
    four=one+one.transpose(0,2,1,3)+one.transpose(0,2,3,1)
    full=min(1.,max(0.,r-d))
    from .disc_gradient import shell_radii
    rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
    slope,derivative=_kernel_slope(rho,kernel)
    value=(np.pi/4)*np.dot(dr,rho**4*derivative)*four+np.pi*np.dot(dr,rho**3*slope)*one
    if not distance:
        return value
    axis=offset/distance
    tangent=np.array([-axis[1],axis[0]])
    angular,weights=nodes(20)
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,half_angle,_ in _radial_segments(d,r,knots,order):
        angle=half_angle[:,None]*angular
        unit=np.cos(angle)[:,:,None]*axis+np.sin(angle)[:,:,None]*tangent
        quartic=np.einsum('rai,raj,rak,ral->raijkl',unit,unit,unit,unit)
        diagonal=np.einsum('rai,raj,kl->raijkl',unit,unit,identity)
        slope,derivative=_kernel_slope(rho,kernel)
        tensor=(rho*derivative)[:,None,None,None,None,None]*quartic+slope[:,None,None,None,None,None]*diagonal
        volume=(dr*rho**3*half_angle)[:,None]*weights
        value+=np.einsum('ra,raijkl->ijkl',volume,tensor)
    return value


def polygon_quadratic_hessian(edges,center,query,support,order,*,kernel="w2"):
    """Straight-edge flux and analytic second derivatives of the fixed basis."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    y=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    shifted=y+(np.asarray(query,dtype=float)-center)/support
    radius=np.minimum(1.,np.linalg.norm(y,axis=-1))
    W=higher_profile(radius,kernel)
    slope,_=_kernel_slope(radius,kernel)
    gradient=slope[:,:,None]*y
    identity=np.eye(2)
    flux=np.einsum('nma,nmb,nmj,nk,m->abjk',shifted,shifted,gradient,normal,weight,optimize=True)
    first=np.einsum('nma,nm,nj,m->aj',shifted,W,normal,weight,optimize=True)
    correction=np.einsum('ak,bj->abjk',identity,first)+np.einsum('bk,aj->abjk',identity,first)
    trace=np.einsum('ak,bj->abjk',identity,identity)+np.einsum('bk,aj->abjk',identity,identity)
    return .5*(flux-correction)+polygon_mass(edges,query,support,order,kernel=kernel)*trace


def second_weights(center,radius,query,support,order=128,*,kernel="w2"):
    """Return the physical second moment about the query in the original shell measure."""
    towards=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(towards)
    d,r=distance/support,radius/support
    full=min(1.,max(0.,r-d))
    if kernel=='w2':
        base=7*full**4*(.25+full**2*(-10./6+full*(20./7+full*(-15./8+4./9*full))))
    else:
        from .disc_gradient import shell_radii
        rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
        base=np.pi*np.dot(rho**3*higher_profile(rho,kernel),dr)
    radial,tangent=base,base
    if distance>0 and full<1.:
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,phi,sine in _radial_segments(d,r,knots,order):
            cosine=((d-r)*(d+r)+rho*rho)/(2*d*rho)
            profile=rho**3*higher_profile(rho,kernel)
            radial+=np.dot(profile*(phi+sine*cosine),dr)
            tangent+=np.dot(profile*(phi-sine*cosine),dr)
        axis=towards/distance
        return support**2*(tangent*np.eye(2)+(radial-tangent)*np.outer(axis,axis))
    return support**2*base*np.eye(2)


def second_weight_gradient(center,radius,query,support,order=128,*,kernel="w2"):
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    if not distance:
        return np.zeros((2,2,2))
    trace,cross=0.,0.
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,_,sine in _radial_segments(distance/support,radius/support,knots,order):
        if kernel=='w2':
            slope=(280/np.pi)*rho**4*(1-rho)**3
        elif kernel=='w4':
            slope=(336/np.pi)*rho**4*(1-rho)**5*(1+5*rho)
        elif kernel=='w6':
            slope=(3432/(7*np.pi))*rho**4*(1-rho)**7*(1+7*rho+16*rho**2)
        else:
            slope=(480/(7*np.pi))*rho**3*np.where(rho<.5,rho*(2-3*rho),(1-rho)**2)
        trace+=np.dot(slope*sine,dr)
        cross+=np.dot(slope*sine**3/3,dr)
    axis=offset/distance
    product=np.einsum('i,j,k->ijk',axis,axis,axis)
    one=np.einsum('ij,k->ijk',np.eye(2),axis)
    isotropy=one+one.transpose(0,2,1)+one.transpose(2,1,0)
    return support*((trace-4*cross)*product+cross*isotropy)


def third_weights(center,radius,query,support,order=128,*,kernel="w2"):
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    if not distance:
        return np.zeros(4)
    trace,cross=0.,0.
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,_,sine in _radial_segments(distance/support,radius/support,knots,order):
        radial=2*rho**4*higher_profile(rho,kernel)
        trace+=np.dot(radial*sine,dr)
        cross+=np.dot(radial*sine**3/3,dr)
    x,y=offset/distance
    return support**3*((trace-4*cross)*np.array([x**3,x*x*y,x*y*y,y**3])
                       +cross*np.array([3*x,y,x,3*y]))


def polygon_third_weights(edges,query,support,order,*,kernel="w2"):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,quad=nodes(order)
    position=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    x,y=np.moveaxis(position,-1,0)
    p=np.array([y*(x*x+(2./3)*y*y),-x**3/3,y**3/3,-x*(y*y+(2./3)*x*x)])
    radius=np.minimum(np.linalg.norm(position,axis=-1),1.)
    radial=higher_profile(radius,kernel)*(-y*normal[:,0,None]+x*normal[:,1,None])
    return .5*support**3*np.einsum('inm,nm,m->i',p,radial,quad)


def polygon_second_weight_gradient(edges,query,support,order,*,kernel="w2"):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weights=nodes(order)
    xy=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    rho=np.minimum(np.linalg.norm(xy,axis=-1),1.)
    boundary=.5*support*np.einsum('nmi,nmj,nk,nm,m->ijk',xy,xy,normal,higher_profile(rho,kernel),weights)
    first=polygon_higher_first(edges,query,support,order,kernel=kernel)
    correction=np.einsum('ik,j->ijk',np.eye(2),first)
    return correction+correction.transpose(1,0,2)-boundary


def polygon_second_weights(edges,query,support,order):
    """Independent straight-edge Green flux for the second spatial tensor."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,w=nodes(order)
    xy=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(xy,axis=2)
    coefficients=(7./np.pi)*np.array([1./14,0.,-.5,0.,2.5,-4.,2.5,-4./7])
    radial=np.polynomial.polynomial.polyval(np.minimum(rho,1.),coefficients)
    flux=np.polynomial.polynomial.polyval(np.minimum(rho,1.),coefficients/(np.arange(len(coefficients))+2))
    outside=rho>=1.
    radial[outside]=0.
    flux[outside]=np.sum(coefficients/(np.arange(len(coefficients))+2))/rho[outside]**2
    isotropic=.5*np.dot(np.sum(a*normal,axis=1),flux@w)
    boundary=.5*np.einsum('nmi,nj,nm,m->ij',xy,normal,radial,w)
    return support**2*(isotropic*np.eye(2)-boundary)


def third_weight_gradient(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent physical third monomial times the Cartesian kernel gradient."""
    from .disc_gradient import shell_radii
    from .disc_tensile import _kernel_slope

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    d,r=distance/support,radius/support
    full=np.clip(r-d,0.,1.)
    radii,weights=shell_radii(0.,full,order,split=kernel=='cubic')
    radial=np.dot(weights,radii**4*_kernel_slope(radii,kernel))
    identity=np.eye(2)
    full_angle=np.einsum('ab,cd->abcd',identity,identity)
    value=(np.pi*.25*radial)*(full_angle+full_angle.transpose(0,2,1,3)+full_angle.transpose(0,2,3,1))
    if distance>0.:
        axis=offset/distance
        tangent=np.array([-axis[1],axis[0]])
        node,weight=nodes(20)
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half,_ in _radial_segments(d,r,knots,order):
            angles=half[:,None]*node
            unit=np.cos(angles)[:,:,None]*axis+np.sin(angles)[:,:,None]*tangent
            profile=(dr*rho**4*_kernel_slope(rho,kernel)*half)[:,None]*weight
            value+=np.einsum('ra,rai,raj,rak,ral->ijkl',profile,unit,unit,unit,unit)
    return support**2*value


def polygon_third_weight_gradient(edges,query,support,order=32,*,kernel='w2'):
    """Straight-side Green reference for third weighted physical gradients."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    tensor=np.zeros((2,2))
    flux=np.zeros((2,2,2,2))
    for start in range(0,len(a),128):
        chunk=slice(start,start+128)
        y=a[chunk,None,:]+(.5*(node+1.))[None,:,None]*side[chunk,None,:]
        rho=np.linalg.norm(y,axis=-1)
        cap=np.minimum(rho,1.)
        first=np.minimum(cap,.5) if kernel=='cubic' else cap
        half=.5*first
        z=half[:,:,None]*(1.+node)
        green=half*((z**3*higher_profile(z,kernel))@weight)
        if kernel=='cubic':
            half=.5*(cap-first)
            z=first[:,:,None]+half[:,:,None]*(1.+node)
            green+=half*((z**3*higher_profile(z,kernel))@weight)
        normal_weight=np.sum(a[chunk]*normal[chunk],axis=1)
        tensor+=.5*np.einsum('n,nm,nmi,nmj,m->ij',normal_weight,green/rho**4,y,y,weight,optimize=True)
        flux+=.5*np.einsum('nmi,nmj,nmk,nl,nm,m->ijkl',y,y,y,normal[chunk],higher_profile(cap,kernel),weight,optimize=True)
    correction=np.einsum('il,jk->ijkl',np.eye(2),tensor)
    return support**2*(correction+correction.transpose(1,0,2,3)+correction.transpose(1,2,0,3)-flux)


def third_weight_hessian(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent shell contraction of cubic weights and the physical kernel Hessian."""
    from .disc_tensile import _kernel_slope

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    value=np.zeros((2,2,2,2,2))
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
        cube=np.einsum('rai,raj,rak->raijk',unit,unit,unit)
        dyadic=np.einsum('ral,ram->ralm',unit,unit)
        deficit=1.-rho
        if kernel=='w2':
            anisotropy=3*rho*deficit**2
        elif kernel=='w4':
            anisotropy=30*rho**2*deficit**4
        elif kernel=='w6':
            anisotropy=24*rho**2*deficit**6*(1+6*rho)
        else:
            anisotropy=np.where(rho<.5,3*rho,(1-rho**2)/rho)
        hessian=(scale*anisotropy[:,None,None,None]*dyadic
                 -(_kernel_slope(rho,kernel)/rho)[:,None,None,None]*np.eye(2))
        volume=(dr*rho**4*half)[:,None]*weight
        value+=np.einsum('ra,raijk,ralm->ijklm',volume,cube,hessian)
    return support*value


def polygon_third_weight_hessian(edges,query,support,order=40,*,kernel='w2'):
    """Straight-side Green flux for the third weighted physical Hessian."""
    from .disc_tensile import _kernel_slope

    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    normal=side[:,::-1]*[1.,-1.]
    node,weights=nodes(order)
    y=a[:,None,:]+(.5*(node+1.))[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(y,axis=-1)
    radial=-.5*_kernel_slope(rho,kernel)/np.where(rho>0.,rho,1.)
    flux=support*np.einsum('em,emi,emj,emk,eml,ez,m->ijklz',radial,y,y,y,y,normal,weights,optimize=True)
    lower=polygon_second_weight_gradient(edges,query,support,order,kernel=kernel)
    correction=np.einsum('iz,jkl->ijklz',np.eye(2),lower)
    return flux+correction+correction.transpose(1,0,2,3,4)+correction.transpose(1,2,0,3,4)


def fourth_weights(center,radius,query,support,order=160,*,kernel='w2'):
    """Independent physical quartic volume monomials for material work."""
    from .disc_gradient import shell_radii

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    d,r=distance/support,radius/support
    full=np.clip(r-d,0.,1.)
    radii,weights=shell_radii(0.,full,order,split=kernel=='cubic')
    radial=np.dot(weights,radii**5*higher_profile(radii,kernel))
    value=(np.pi*.25*radial)*np.array([3.,0.,1.,0.,3.])
    if distance>0.:
        axis=offset/distance
        tangent=np.array([-axis[1],axis[0]])
        node,weight=nodes(20)
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half,_ in _radial_segments(d,r,knots,order):
            angles=half[:,None]*node
            unit=np.cos(angles)[:,:,None]*axis+np.sin(angles)[:,:,None]*tangent
            profile=(dr*rho**5*higher_profile(rho,kernel)*half)[:,None]*weight
            for i in range(5):
                value[i]+=np.sum(profile*unit[:,:,0]**(4-i)*unit[:,:,1]**i)
    return support**4*value


def higher_spatial_weights(center,radius,query,support,order=160,*,kernel='w2',degree):
    """Independent shell weights for the fixed quartic-to-sextic monomials."""
    from math import gamma

    from .disc_gradient import shell_radii

    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    d,r=distance/support,radius/support
    full=np.clip(r-d,0.,1.)
    rho,dr=shell_radii(0.,full,order,split=kernel=='cubic')
    radial=np.dot(dr,rho**(degree+1)*higher_profile(rho,kernel))
    out=np.array([0. if j%2 or (degree-j)%2 else 2*gamma((degree-j+1)/2)*gamma((j+1)/2)/gamma((degree+2)/2)
                  for j in range(degree+1)])*radial
    if distance>0.:
        axis=offset/distance
        tangent=np.array([-axis[1],axis[0]])
        node,weight=nodes(24)
        knots=(.5,) if kernel=='cubic' else ()
        for rho,dr,half,_ in _radial_segments(d,r,knots,order):
            theta=half[:,None]*node
            unit=np.cos(theta)[:,:,None]*axis+np.sin(theta)[:,:,None]*tangent
            radial=(dr*rho**(degree+1)*half*higher_profile(rho,kernel))[:,None]*weight
            for j in range(degree+1):
                out[j]+=np.sum(radial*unit[:,:,0]**(degree-j)*unit[:,:,1]**j)
    return support**degree*out
