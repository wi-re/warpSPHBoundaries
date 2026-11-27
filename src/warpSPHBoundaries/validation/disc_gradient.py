"""Independent circle-shell and straight-polygon disc oracles."""
from functools import lru_cache

import numpy as np


@lru_cache(None)
def nodes(order):
    return np.polynomial.legendre.leggauss(order)


def shell_radii(lo,hi,order,*,split=False):
    node, weight=nodes(order)
    angle=np.pi/4*(node+1.)
    intervals=((lo,.5),(.5,hi)) if split and lo<.5<hi else ((lo,hi),)
    radii,weights=[],[]
    for a,b in intervals:
        radii.append(a+(b-a)*np.sin(angle)**2)
        weights.append((b-a)*np.sin(2*angle)*(np.pi/4)*weight)
    return np.concatenate(radii),np.concatenate(weights)


def disc_mass(center,radius,query,support,order,*,kernel):
    # Keep the independent positive grazing signal after converting the typed
    # Cartesian inputs to the reference's wider arithmetic.
    wide=np.longdouble
    offset=(np.asarray(query,dtype=wide)-np.asarray(center,dtype=wide))/wide(support)
    d=np.sqrt(offset@offset)
    r=wide(radius)/wide(support)
    lo,hi=abs(d-r),min(1.,d+r)

    def profile(rho):
        if kernel=='cubic':
            return (80/(7*np.pi))*rho*((1-rho)**3-4*np.maximum(0.,.5-rho)**3)
        if kernel=='w4':
            return (9/np.pi)*rho*(1-rho)**6*(1+6*rho+(35./3)*rho*rho)
        if kernel=='w6':
            return (78/(7*np.pi))*rho*(1-rho)**8*(1+8*rho+25*rho*rho+32*rho*rho*rho)
        raise ValueError('unknown disc mass reference kernel')

    full=min(1.,max(r-d,0.))
    split=kernel=='cubic'
    rho,dr=shell_radii(0.,full,order,split=split)
    mass=2*np.pi*np.dot(profile(rho),dr)
    if hi<=lo:
        return mass
    rho,dr=shell_radii(lo,hi,order,split=split)
    sine=np.sqrt(np.maximum(0.,((d+rho-r)*(d+rho+r))*((r-d+rho)*(r+d-rho))))
    angle=np.arctan2(sine,((d-r)*(d+r)+rho*rho))
    return float(mass+2*np.dot(profile(rho)*angle,dr))


def disc_cubic_mass(center,radius,query,support,order):
    return disc_mass(center,radius,query,support,order,kernel='cubic')


def polygon_mass(edges,query,support,order,*,kernel):
    """Independently integrate the circular kernel's regular flux on straight edges."""
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    outward=side[:,::-1]*[1.,-1.]
    node,weight=nodes(order)
    t=(node+1.)/2.
    samples=a[:,None,:]+t[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(samples,axis=2)
    if kernel=='cubic':
        radial_r=np.minimum(1.,rho)
        regular=.25+radial_r**2*(-.75+.6*radial_r)
        clipped=np.maximum(0.,radial_r-.5)
        # Integrate the continuation of the inner piece plus its outer correction.
        safe=np.where(radial_r>0.,radial_r,1.)
        radial=(80/(7*np.pi))*(regular-clipped**4*(.5+.8*clipped)/safe**2)
    elif kernel in ('w2','w4','w6'):
        if kernel=='w2':
            exponent,profile,normal=4,[1.,4.],7/np.pi
        elif kernel=='w4':
            exponent,profile,normal=6,[1.,6.,35./3.],9/np.pi
        else:
            exponent,profile,normal=8,[1.,8.,25.,32.],78/(7*np.pi)
        polynomial=np.polynomial.polynomial.polymul(np.polynomial.polynomial.polypow([1.,-1.],exponent),profile)
        radial=np.polynomial.polynomial.polyval(np.minimum(1.,rho),normal*polynomial/(np.arange(len(polynomial))+2.))
    else:
        raise ValueError('unknown disc mass reference kernel')
    outside=rho>=1.
    radial[outside]=1./(2*np.pi*rho[outside]**2)
    return float(.5*np.dot(np.sum(a*outward,axis=1),radial@weight))


def disc_gradient(center, radius, query, support, order, *, kernel='w2'):
    """Integrate the original gradient through query-centred radial shells."""
    toward = np.asarray(center, dtype=float)-np.asarray(query, dtype=float)
    distance = np.linalg.norm(toward)
    if distance == 0.:
        return np.zeros(2)
    d, r = distance/float(support), float(radius)/float(support)
    lo, hi = abs(d-r), min(d+r, 1.)
    if hi <= lo:
        return np.zeros(2)
    rho,dr=shell_radii(lo,hi,order,split=kernel=='cubic')
    chord2 = ((d+rho-r)*(d+rho+r))*((r-d+rho)*(r+d-rho))
    sine = np.sqrt(np.maximum(0., chord2))/(2*d*rho)
    if kernel=='w2':
        slope = -(140/np.pi)*rho*(1-rho)**3
    elif kernel=='w4':
        slope = -(168/np.pi)*rho*(1-rho)**5*(1+5*rho)
    elif kernel=='w6':
        slope = -(1716/(7*np.pi))*rho*(1-rho)**7*(1+7*rho+16*rho*rho)
    elif kernel=='cubic':
        slope=-(240/(7*np.pi))*np.where(rho<.5,rho*(2-3*rho),(1-rho)**2)
    else:
        raise ValueError('unknown disc gradient reference kernel')
    magnitude = -2*np.dot(rho*slope*sine, dr)/float(support)
    return magnitude*toward/distance


def polygon_gradient(edges, query, support, order, *, power=1,kernel='w2'):
    """Independent straight-edge flux over the *typed* polygon geometry."""
    first, last = np.moveaxis((edges.astype(float)-query)/support, 1, 0)
    side = last-first
    length = np.linalg.norm(side, axis=1)
    tangent = side/length[:, None]
    normal = tangent[:, ::-1]*[1., -1.]
    height = np.sum(first*normal, axis=1)
    foot = -np.sum(first*tangent, axis=1)
    reach = np.sqrt(np.maximum(0., 1-height*height))
    a, b = np.maximum(0., foot-reach), np.minimum(length, foot+reach)
    live = (abs(height) < 1.) & (b > a)
    node, weight = nodes(order)
    half = (b[live]-a[live])/2
    sample = first[live, None, :]+((a[live]+b[live])[:, None]/2+half[:, None]*node)[..., None]*tangent[live, None, :]
    r = np.linalg.norm(sample, axis=2)
    if kernel=='w2':
        w = (7/np.pi)*np.maximum(0., 1-r)**4*(1+4*r)
    else:
        from .disc_weighted import higher_profile
        w=higher_profile(np.minimum(1.,r),kernel)
    return -np.sum((half*(w**power@weight))[:, None]*normal[live], axis=0)/support**(2*power-1)



def disc_hessian(center, radius, query, support, order, *, kernel='w2'):
    """Integrate the original radial kernel Hessian over full and clipped shells."""
    outward = np.asarray(query, dtype=float)-np.asarray(center, dtype=float)
    distance = np.linalg.norm(outward)
    d, r = distance/float(support), float(radius)/float(support)
    full = min(1., max(0., r-d))
    if kernel=='cubic':
        normalization=240./7.
        radial_slope=full*(2.-3.*full) if full<.5 else (1.-full)**2
        diagonal=-normalization*full*radial_slope
    else:
        exponent,normalization,polynomial={
            'w2':(3,140.,(1.,)),
            'w4':(5,168.,(1.,5.)),
            'w6':(7,1716./7.,(1.,7.,16.)),
        }[kernel]
        diagonal=-normalization*full*full*(1-full)**exponent*np.polynomial.polynomial.polyval(full,polynomial)
    if distance == 0.:
        return np.eye(2)*diagonal/support**2
    lo, hi = abs(d-r), min(d+r, 1.)
    if hi <= lo:
        return np.eye(2)*diagonal/support**2
    rho,dr=shell_radii(lo,hi,order,split=kernel=='cubic')
    cosine = ((d-r)*(d+r)+rho*rho)/(2*d*rho)
    chord2 = ((d+rho-r)*(d+rho+r))*((r-d+rho)*(r+d-rho))
    sine = np.sqrt(np.maximum(0., chord2))/(2*d*rho)
    phi = np.arctan2(sine, cosine)
    if kernel=='cubic':
        outer=(1-rho)**2/rho
        radial_difference=(normalization/np.pi)*np.where(rho<.5,3*rho,2*(1-rho)+outer)
        isotropic_slope=-(normalization/np.pi)*np.where(rho<.5,2-3*rho,outer)
    else:
        profile=np.polynomial.polynomial.polyval(rho,polynomial)
        slope=np.polynomial.polynomial.polyval(rho,np.polynomial.polynomial.polyder(polynomial))
        radial_difference=(normalization/np.pi)*rho*(1-rho)**(exponent-1)*(exponent*profile-(1-rho)*slope)
        isotropic_slope=-(normalization/np.pi)*(1-rho)**exponent*profile
    symmetric = diagonal+np.dot(rho*(radial_difference+2*isotropic_slope)*phi, dr)
    anisotropic = np.dot(rho*radial_difference*sine*cosine, dr)
    e = outward/distance
    return ((symmetric-anisotropic)*np.eye(2)+2*anisotropic*np.outer(e,e))/support**2


def polygon_hessian(edges, query, support, order, *, kernel='w2'):
    """Integrate the original kernel gradient times the straight-edge normal."""
    first, last = np.moveaxis((edges.astype(float)-query)/support, 1, 0)
    side = last-first
    length = np.linalg.norm(side, axis=1)
    tangent = side/length[:, None]
    normal = tangent[:, ::-1]*[1., -1.]
    height = np.sum(first*normal, axis=1)
    foot = -np.sum(first*tangent, axis=1)
    reach = np.sqrt(np.maximum(0., 1-height*height))
    a, b = np.maximum(0., foot-reach), np.minimum(length, foot+reach)
    live = (abs(height) < 1.) & (b > a)
    node, weight = nodes(order)
    half = (b[live]-a[live])/2
    sample = first[live, None, :]+((a[live]+b[live])[:, None]/2+half[:, None]*node)[..., None]*tangent[live, None, :]
    r = np.linalg.norm(sample, axis=2)
    depth=np.maximum(0.,1-r)
    if kernel=='w2':
        slope=-(140/np.pi)*depth**3
    elif kernel=='w4':
        slope=-(168/np.pi)*depth**5*(1+5*r)
    elif kernel=='w6':
        slope=-(1716/(7*np.pi))*depth**7*(1+7*r+16*r*r)
    elif kernel=='cubic':
        outer=np.divide(depth**2,r,out=np.zeros_like(r),where=r>0.)
        slope=-(240/(7*np.pi))*np.where(r<.5,2-3*r,outer)
    else:
        raise ValueError('unknown disc Hessian reference kernel')
    return np.einsum('ni,nkj,nk,k,n->ij', normal[live], sample, slope, weight, half)/support**2
