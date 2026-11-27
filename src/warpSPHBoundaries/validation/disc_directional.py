"""Independent radial-shell and mesh references for the Barecasco disc terms."""
import numpy as np

from .disc_gradient import nodes


def _angular_overlap(orientation, half, phi):
    length = np.zeros_like(phi)
    for image in (-2*np.pi,0.,2*np.pi):
        a,b = orientation-half+image,orientation+half+image
        length += np.maximum(0.,np.minimum(phi,b)-np.maximum(-phi,a))
    return length


def _radial_segments(distance,radius,breaks,order):
    lo,hi = abs(distance-radius),min(distance+radius,1.)
    if hi <= lo:
        return
    node,weight = nodes(order)
    angle = (np.pi/4)*(node+1.)
    boundaries = sorted({lo,hi,*(x for x in breaks if lo < x < hi)})
    for a,b in zip(boundaries,boundaries[1:]):
        rho = a+(b-a)*np.sin(angle)**2
        dr = (b-a)*(np.pi/4)*np.sin(2*angle)*weight
        cosine = ((distance-radius)*(distance+radius)+rho*rho)/(2*distance*rho)
        chord2 = (distance+rho-radius)*(distance+rho+radius)*(radius-distance+rho)*(radius+distance-rho)
        sine = np.sqrt(np.maximum(0.,chord2))/(2*distance*rho)
        yield rho,dr,np.arctan2(sine,cosine),sine


def disc_cone_gradient(center,radius,query,support,order=96):
    """Integrate the original gradient of 3(1-r)/(pi*h^2) on radial shells."""
    towards = np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance = np.linalg.norm(towards)
    if distance == 0.:
        return np.zeros(2)
    total = sum(np.dot(rho*sine,dr) for rho,dr,_,sine in
                _radial_segments(distance/support,radius/support,(),order))
    return ((6./np.pi)*total/support)*(towards/distance)


def disc_sector_area(center,radius,query,support,axis,half,order=96):
    """Integrate the angular overlap of the disc and wedge on radial shells."""
    towards = np.asarray(center,dtype=float)-np.asarray(query,dtype=float)
    distance = np.linalg.norm(towards)
    d,r = distance/support,radius/support
    half = min(half,np.pi)
    if distance == 0.:
        return float(half*min(r,1.)**2*support**2)
    dot = np.dot(towards,axis)
    cross = towards[0]*axis[1]-towards[1]*axis[0]
    orientation = np.arctan2(cross,dot)
    breaks = []
    for angle in (orientation-half,orientation+half):
        projection = d*np.cos(angle)
        square = r*r-(d*np.sin(angle))**2
        if square > 0.:
            root = np.sqrt(square)
            breaks.extend((projection-root,projection+root))
    total = half*min(1.,max(0.,r-d))**2
    for rho,dr,phi,_ in _radial_segments(d,r,breaks,order):
        total += np.dot(rho*_angular_overlap(orientation,half,phi),dr)
    return float(total*support**2)


def polygon_cone_gradient(vertices,query,support,order=32):
    """Integrate the original cone profile on straight oriented edges."""
    first = (np.asarray(vertices,dtype=float)-query)/support
    side = np.roll(first,-1,axis=0)-first
    length = np.linalg.norm(side,axis=1)
    tangent = side/length[:,None]
    normal = tangent[:,::-1]*[1.,-1.]
    height = np.sum(first*normal,axis=1)
    foot = -np.sum(first*tangent,axis=1)
    reach = np.sqrt(np.maximum(0.,1.-height**2))
    lo,hi = np.maximum(0.,foot-reach),np.minimum(length,foot+reach)
    active = (abs(height)<1.) & (hi>lo)
    node,weight = nodes(order)
    half = (hi[active]-lo[active])/2.
    along = (hi[active]+lo[active])[:,None]/2.+half[:,None]*node
    sample = first[active,None,:]+along[...,None]*tangent[active,None,:]
    profile = np.maximum(0.,1.-np.linalg.norm(sample,axis=-1))
    return -(3./(np.pi*support))*((half*(profile@weight))@normal[active])


def polygon_sector_area(vertices,query,support,axis,half):
    """Clip an inscribed polygon by two rays and intersect with a unit disk."""
    points = (np.asarray(vertices,dtype=float)-query)/support
    angle = np.arctan2(axis[1],axis[0])
    full_minus_complement = half > np.pi/2
    if full_minus_complement:
        angle += np.pi
        half = np.pi-half

    def clip(points,normal):
        if not len(points):
            return points
        clipped = []
        previous = points[-1]
        old = previous@normal
        for current,new in zip(points,points@normal):
            if (old < 0.) != (new < 0.):
                clipped.append(previous+(current-previous)*(old/(old-new)))
            if new >= 0.:
                clipped.append(current)
            previous,old = current,new
        return np.asarray(clipped)

    def disk_polygon(points):
        total = 0.
        for a,b in zip(points,np.roll(points,-1,axis=0)):
            side = b-a
            length2 = np.dot(side,side)
            if length2 == 0.:
                continue
            projection = -np.dot(a,side)/length2
            foot = a+projection*side
            square = (1.-np.dot(foot,foot))/length2
            cuts = [0.,1.]
            if square > 0.:
                reach = np.sqrt(square)
                cuts[1:1] = [x for x in (projection-reach,projection+reach) if 0. < x < 1.]
            for lo,hi in zip(cuts,cuts[1:]):
                p,q = a+lo*side,a+hi*side
                cross = p[0]*q[1]-p[1]*q[0]
                mid = (p+q)/2.
                total += cross if np.dot(mid,mid) <= 1. else np.arctan2(cross,np.dot(p,q))
        return total/2.

    left,right = angle-half,angle+half
    wedge = clip(points,[-np.sin(left),np.cos(left)])
    wedge = clip(wedge,[np.sin(right),-np.cos(right)])
    area = disk_polygon(wedge)
    if full_minus_complement:
        area = disk_polygon(points)-area
    return float(support**2*area)
