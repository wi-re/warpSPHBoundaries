"""Independent ACSPH wall area references; never imported by runtime code."""
import math

def area_moments(q,h,lo=(0.,0.),hi=(2.,2.),order=192):
    """Independent polar area rule over disk outside the rectangle.

    Exact radial polynomial integrals; refined angular Gauss rule is validation
    only. It does not call the runtime Green/edge primitive or its schedules.
    """
    import numpy as np
    from warpSPHBoundaries.validation.power5 import rule
    nodes,weights=rule(order)
    breaks=[0.,math.pi/2,math.pi,3*math.pi/2,2*math.pi]
    for x in (lo[0],hi[0]):
        for y in (lo[1],hi[1]):breaks.append(math.atan2(y-q[1],x-q[0])%(2*math.pi))
    for axis in range(2):
        for plane in (lo[axis],hi[axis]):
            d=abs(plane-q[axis])
            if d<h:
                r=math.sqrt(h*h-d*d)
                for off in (-r,r):
                    xy=[0.,0.];xy[axis]=plane-q[axis];xy[1-axis]=off
                    breaks.append(math.atan2(xy[1],xy[0])%(2*math.pi))
    out=np.zeros(9,dtype=np.longdouble)
    def tail(a,power):
        return sum((-1)**k*math.comb(3,k)*(1-a**(power+k+1))/(power+k+1) for k in range(4))
    for a,b in zip(sorted(set(breaks)),sorted(set(breaks))[1:]):
        t=a+(b-a)*nodes;ux,uy=np.cos(t),np.sin(t)
        lower=np.zeros_like(t);upper=np.ones_like(t)
        for axis,direction in enumerate((ux,uy)):
            t0=(lo[axis]-q[axis])/(h*direction)
            t1=(hi[axis]-q[axis])/(h*direction)
            lower=np.maximum(lower,np.minimum(t0,t1))
            upper=np.minimum(upper,np.maximum(t0,t1))
        lower=np.clip(lower,0,1);upper=np.clip(upper,0,1)
        exists=upper>lower
        # A ray from outside can enter AND leave the box. Integrate the two
        # solid intervals, rather than extending an inside-only exit radius.
        def solid(power):
            return tail(0,power)-np.where(exists,tail(lower,power)-tail(upper,power),0)
        w=(b-a)*weights
        g=140/np.pi*solid(2)/h
        m=140/np.pi*solid(3)
        v=-140/np.pi*solid(1)/(h*h)
        out+=np.array([np.sum(w*f) for f in (g*ux,g*uy,m*ux*ux,m*ux*uy,m*ux*uy,m*uy*uy,v*ux*ux,v*ux*uy,v*uy*uy)])
    return tuple(float(v) for v in out)


def positive_pressure_moments(q,h,intercept,gradient,lo=(0.,0.),hi=(2.,2.),order=192):
    """Independent polar integration of max(p+a.z,0) grad_x W outside a box.

    Radial polynomial integrals are exact; only this validation oracle uses
    angular quadrature and extended arithmetic. No runtime Green primitives.
    """
    import numpy as np
    from warpSPHBoundaries.validation.power5 import rule
    a=np.array(gradient,dtype=np.longdouble);q=np.array(q,dtype=np.longdouble)
    h=np.longdouble(h);p=np.longdouble(intercept);points=[0.,math.pi/2,math.pi,3*math.pi/2,2*math.pi]
    def ray(z):
        if np.dot(z,z)>0:points.append(float(np.arctan2(z[1],z[0])%(2*np.pi)))
    for x in (lo[0],hi[0]):
        for y in (lo[1],hi[1]):ray(np.array([x,y])-q)
    for axis in range(2):
        other=1-axis
        for plane in (lo[axis],hi[axis]):
            d=plane-q[axis]
            if abs(d)<h:
                for off in (-np.sqrt(h*h-d*d),np.sqrt(h*h-d*d)):
                    z=np.zeros(2,dtype=np.longdouble);z[axis]=d;z[other]=off;ray(z)
            if a[other]!=0:
                z=np.zeros(2,dtype=np.longdouble);z[axis]=d;z[other]=(-p-a[axis]*d)/a[other]
                if lo[other]<=q[other]+z[other]<=hi[other]:ray(z)
    length=np.sqrt(a@a)
    if length:
        theta=np.arctan2(a[1],a[0])
        for d in (np.pi/2,3*np.pi/2):points.append(float((theta+d)%(2*np.pi)))
        if abs(p)<h*length:
            offset=np.arccos(-p/(h*length))
            for d in (-offset,offset):points.append(float((theta+d)%(2*np.pi)))
    u,w=rule(order);out=np.zeros(4,dtype=np.longdouble)
    def radial(lower,upper,b):
        lower=lower.copy();upper=upper.copy()
        positive=b>0;negative=b<0
        root=np.divide(-p,b,out=np.zeros_like(b),where=b!=0)
        lower=np.where(positive,np.maximum(lower,root),lower)
        upper=np.where(negative,np.minimum(upper,root),upper)
        lower=np.clip(lower,0,1);upper=np.clip(upper,0,1)
        valid=(upper>lower)&((b!=0)|(p>0))
        result=np.zeros_like(b);active=np.zeros_like(b)
        for power in (2,3):
            integ=sum((-1)**k*math.comb(power,k)*((1-lower)**(4+k)-(1-upper)**(4+k))/(4+k) for k in range(power+1))
            result+=(p if power==2 else b)*integ
            if power==2:active=integ
        return np.where(valid,result,0),np.where(valid,active,0)
    for left,right in zip(sorted(set(points)),sorted(set(points))[1:]):
        theta=left+(right-left)*u;direction=np.stack((np.cos(theta),np.sin(theta)),1)
        lower=np.zeros_like(theta);upper=np.ones_like(theta)
        for axis in range(2):
            v=direction[:,axis]*h
            t0=(lo[axis]-q[axis])/v;t1=(hi[axis]-q[axis])/v
            lower=np.maximum(lower,np.minimum(t0,t1));upper=np.minimum(upper,np.maximum(t0,t1))
        exists=upper>lower;b=h*(direction@a)
        full,full_active=radial(np.zeros_like(theta),np.ones_like(theta),b)
        interior,interior_active=radial(lower,upper,b)
        integral=full-np.where(exists,interior,0)
        active=full_active-np.where(exists,interior_active,0)
        scale=140/(np.longdouble(str(math.pi))*h)
        out[:2]+=np.sum(((right-left)*w*integral)[:,None]*direction,axis=0)*scale
        out[2:]+=np.sum(((right-left)*w*active)[:,None]*direction,axis=0)*scale
    return tuple(float(v) for v in out)


def positive_pressure_gradient(q,h,intercept,gradient,lo=(0.,0.),hi=(2.,2.),order=192):
    return positive_pressure_moments(q,h,intercept,gradient,lo,hi,order)[:2]


def pressure_chord_curvature(q,h,intercept,gradient,lo=(0.,0.),hi=(2.,2.),order=192):
    """Independent line quadrature of d G_active / d pressure; validation only."""
    import numpy as np
    from warpSPHBoundaries.validation.power5 import rule
    a=np.array(gradient,dtype=np.longdouble);length=np.sqrt(a@a)
    if not length:return (0.,0.)
    d=-np.longdouble(intercept)/(h*length)
    if abs(d)>=1:return (0.,0.)
    normal=a/length;tangent=np.array([normal[1],-normal[0]])
    limit=np.sqrt((1-d)*(1+d));low,high=-limit,limit
    centre=np.array(q,dtype=np.longdouble)+h*d*normal
    for axis in range(2):
        derivative=h*tangent[axis]
        if derivative:
            first=(lo[axis]-centre[axis])/derivative;last=(hi[axis]-centre[axis])/derivative
            low=max(low,min(first,last));high=min(high,max(first,last))
        elif centre[axis]<lo[axis] or centre[axis]>hi[axis]:high=low
    segments=[(-limit,limit)] if high<=low else [(-limit,low),(high,limit)]
    nodes,weights=rule(order);out=np.zeros(2,dtype=np.longdouble)
    for left,right in segments:
        cuts=[left]+([np.longdouble(0)] if left<0<right else [])+[right]
        for left,right in zip(cuts,cuts[1:]):
            if right<=left:continue
            t=left+(right-left)*nodes;r=np.sqrt(d*d+t*t)
            z=d*normal[None,:]+t[:,None]*tangent[None,:]
            out+=np.sum(((right-left)*weights*(1-r)**3)[:,None]*z,axis=0)
    out*=140/(np.longdouble(str(math.pi))*h*h*length)
    return tuple(float(v) for v in out)
