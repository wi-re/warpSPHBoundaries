"""Independent shell and polygon flux integration for regularized C2 Morris."""
from math import pi

import numpy as np

from .disc_directional import _radial_segments
from .disc_gradient import nodes


def weight(rho,kernel='w2'):
    depth=np.maximum(0.,1-rho)
    if kernel=='w4':
        return -(168/pi)*rho**2*depth**5*(1+5*rho)/(rho**2+.0025)
    if kernel=='w6':
        return -(1716/(7*pi))*rho**2*depth**7*(1+7*rho+16*rho**2)/(rho**2+.0025)
    if kernel=='cubic':
        slope=np.where(rho<.5,rho*(2-3*rho),depth**2)
        return -(240/(7*pi))*rho*slope/(rho**2+.0025)
    return -(140/pi)*rho**2*np.maximum(0.,1-rho)**3/(rho**2+.0025)


def morris_scalar(center,radius,query,support,order,*,kernel='w2'):
    distance=np.linalg.norm(np.asarray(query,dtype=float)-np.asarray(center,dtype=float))
    r,d=radius/support,distance/support
    full=min(1.,max(0.,r-d))
    radial,weights=nodes(order)
    knots=(.5,) if kernel=='cubic' else ()
    origin=0.
    total=0.
    for end in (*[x for x in knots if x<full],full):
        width=.5*(end-origin)
        rho=origin+width*(1+radial)
        total+=(2*pi*width)*np.dot(weights,rho*weight(rho,kernel))
        origin=end
    if d>0. and full<1.:
        for rho,dr,phi,_ in _radial_segments(d,r,knots,order):
            total+=np.dot((2*phi)*rho*weight(rho,kernel),dr)
    return total/support**2


def morris_polygon(edges,query,support,order,*,kernel='w2'):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    outward=side[:,::-1]*[1.,-1.]
    node,quad=nodes(order)
    radial,radial_quad=nodes(32)
    position=a[:,None,:]+(.5*(node+1))[None,:,None]*side[:,None,:]
    rho=np.linalg.norm(position,axis=-1)
    limit=np.minimum(rho,1.)
    # Independent numerical radial antiderivative followed by straight-edge flux.
    flux=np.empty_like(limit)
    for start in range(0,len(edges),256):
        stop=start+256
        cap=limit[start:stop]
        lower=np.minimum(cap,.5) if kernel=='cubic' else cap
        r=.5*lower[:,:,None]*(1+radial)
        flux[start:stop]=.5*lower*((r*weight(r,kernel))@radial_quad)
        if kernel=='cubic':
            half=.5*(cap-lower)
            r=lower[:,:,None]+half[:,:,None]*(1+radial)
            flux[start:stop]+=half*((r*weight(r,kernel))@radial_quad)
    return .5*np.dot(np.sum(a*outward,axis=1),(flux/(rho*rho))@quad)/support**2


def morris_first(center,radius,query,support,order,*,kernel="w2"):
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    if distance==0.:
        return np.zeros(2)
    total=0.
    knots=(.5,) if kernel=='cubic' else ()
    for rho,dr,phi,_ in _radial_segments(distance/support,radius/support,knots,order):
        total+=np.dot((2*np.sin(phi))*rho**2*weight(rho,kernel),dr)
    return (total/(distance*support))*offset


def morris_first_polygon(edges,query,support,order,*,kernel="w2"):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    outward=side[:,::-1]*[1.,-1.]
    node,quad=nodes(order)
    radial,radial_quad=nodes(64)
    position=a[:,None,:]+(.5*(node+1))[None,:,None]*side[:,None,:]
    gap=np.maximum(1.-np.linalg.norm(position,axis=-1),0.)
    flux=np.empty_like(gap)
    for start in range(0,len(edges),256):
        stop=start+256
        limit=1.-gap[start:stop]
        split=np.maximum(limit,.5) if kernel=='cubic' else limit
        half=.5*(1.-split)
        r=1.-half[:,:,None]*(1+radial)
        value=half*((r*weight(r,kernel))@radial_quad)
        if kernel=='cubic':
            half=.5*(split-limit)
            r=split[:,:,None]-half[:,:,None]*(1+radial)
            value+=half*((r*weight(r,kernel))@radial_quad)
        flux[start:stop]=-value
    return .5*(outward.T@(flux@quad))/support


def morris_second(center,radius,query,support,order,*,kernel="w2"):
    offset=np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance=np.linalg.norm(offset)
    r,d=radius/support,distance/support
    full=min(1.,max(0.,r-d))
    radial,weights=nodes(order)
    knots=(.5,) if kernel=='cubic' else ()
    isotropic=0.
    origin=0.
    for end in (*[x for x in knots if x<full],full):
        width=.5*(end-origin)
        rho=origin+width*(1+radial)
        isotropic+=pi*width*np.dot(weights,rho**3*weight(rho,kernel))
        origin=end
    radial_value,transverse=isotropic,isotropic
    if distance==0. or full>=1.:
        return isotropic*np.eye(2)
    for rho,dr,phi,_ in _radial_segments(d,r,knots,order):
        scale=rho**3*weight(rho,kernel)*dr
        cross=np.sin(phi)*np.cos(phi)
        radial_value+=np.dot(scale,phi+cross)
        transverse+=np.dot(scale,phi-cross)
    e=offset/distance
    return transverse*np.eye(2)+(radial_value-transverse)*np.outer(e,e)


def morris_second_polygon(edges,query,support,order,*,kernel="w2"):
    a,b=np.moveaxis((edges.astype(float)-query)/support,1,0)
    side=b-a
    outward=side[:,::-1]*[1.,-1.]
    node,quad=nodes(order)
    radial,radial_quad=nodes(64)
    result=np.zeros((2,2))
    for start in range(0,len(edges),256):
        stop=slice(start,start+256)
        y=a[stop,None,:]+(.5*(node+1))[None,:,None]*side[stop,None,:]
        rho=np.linalg.norm(y,axis=-1)
        cap=np.minimum(rho,1.)
        split=np.minimum(cap,.5) if kernel=='cubic' else cap
        half=.5*split
        r=half[:,:,None]*(1+radial)
        flux=half*((r**3*weight(r,kernel))@radial_quad)
        if kernel=='cubic':
            half=.5*(cap-split)
            r=split[:,:,None]+half[:,:,None]*(1+radial)
            flux+=half*((r**3*weight(r,kernel))@radial_quad)
        measure=flux/rho**4*(np.sum(a[stop]*outward[stop],axis=1)[:,None]*quad)
        result+=.5*np.einsum('na,nai,naj->ij',measure,y,y,optimize=True)
    return result
