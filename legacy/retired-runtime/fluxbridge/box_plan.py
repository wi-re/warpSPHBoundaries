"""Unchanged exact rotated rectangle geometry adapter."""
import numpy as np
from .geometry import Geometry

def box_geometry(centres,half_extents,angles):
    centres=np.asarray(centres,dtype=float)
    if centres.shape==(0,):centres=centres.reshape(0,2)
    if centres.ndim==1:centres=centres.reshape(1,-1)
    if centres.shape!=(len(centres),2):
        raise ValueError("box centres must have shape (E,2)")
    count=len(centres)
    try:
        extents=np.asarray(half_extents,dtype=float)
        if count==0 and extents.shape==(0,):extents=extents.reshape(0,2)
        extents=np.broadcast_to(extents,(count,2)).copy()
        angle=np.broadcast_to(np.asarray(angles,dtype=float),(count,)).copy()
    except ValueError as exc:
        raise ValueError("incompatible box extents/angles") from exc
    if not all(np.isfinite(a).all() for a in (centres,extents,angle)) or np.any(extents<=0):
        raise ValueError("finite box inputs and positive half extents required")
    corners=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    elements=[]
    for c,e,a in zip(centres,extents,angle):
        ca,sa=np.cos(a),np.sin(a)
        rotation=np.array([[ca,-sa],[sa,ca]])
        elements.append((corners*e)@rotation.T+c)
    return Geometry(elements,2)
