"""Independent scalar W2^5 area oracle and practical fixtures; not runtime.

Ray/triangle clipping followed by refined polar quadrature evaluates the
factored physical kernel directly, independently of Green/line primitives.
"""
from functools import lru_cache
import numpy as np


@lru_cache(None)
def rule(order):
    # Validation-only extended arithmetic: refine the nodes and weights,
    # rather than letting double-precision rule errors set the cancellation
    # floor of the sharper C6 second-derivative reference.
    z,_=np.polynomial.legendre.leggauss(order)
    z=z.astype(np.longdouble)
    for _ in range(5):
        previous=np.ones_like(z);current=z.copy()
        for n in range(2,order+1):
            previous,current=current,((2*n-1)*z*current-(n-1)*previous)/n
        derivative=order*(z*current-previous)/(z*z-1)
        z-=current/derivative
    w=2/((1-z*z)*derivative*derivative)
    return (z+1)*.5,w*.5


def scalar_oracle(vertices,query,order=64,*,differential=False,alpha=(0,0),derivative=None,kernel='w2',profile='kernel_power5'):
    derivative=(0,) if differential else () if derivative is None else tuple(sorted(derivative))
    key=tuple(tuple(float(x) for x in row) for row in vertices)
    qkey=tuple(float(x) for x in query)
    channel=((),(0,),(1,),(0,0),(0,1),(1,1)).index(derivative)
    return _oracle_weighted_jet(key,qkey,order,kernel,tuple(alpha),profile)[channel]


def polygon_c6_power5_gradient(edges, query, support, order=96):
    """Positive boundary quadrature of the C6 fifth power on directed sides."""
    real = np.longdouble
    h = real(support)
    vertices = (np.asarray(edges,dtype=real)-np.asarray(query,dtype=real))/h
    normalizer = (real(78)/(real(7)*np.arccos(real(-1))))**5/h**9
    nodes, weights = rule(order)
    parts = np.zeros((len(vertices),2),dtype=real)
    for side,(a,b) in enumerate(vertices):
        tangent = b-a
        length = np.sqrt(tangent@tangent)
        tangent /= length
        normal = np.array([tangent[1],-tangent[0]])
        height = normal@a
        if abs(height)>=1:
            continue
        half = np.sqrt((1-abs(height))*(1+abs(height)))
        lo,hi = max(-half,a@tangent),min(half,b@tangent)
        if hi<=lo:
            continue
        middle = np.clip(0,lo,hi)
        for begin,end in ((lo,middle),(middle,hi)):
            t = begin+(end-begin)*nodes
            radius = np.sqrt(t*t+height*height)
            kernel = np.maximum(1-radius,0)**40*(1+radius*(8+radius*(25+32*radius)))**5
            parts[side] -= (end-begin)*(weights@kernel)*normal*normalizer
    return parts


def polygon_c6_power5_hessian(edges, query, support, order=96):
    """Integrate radial and tangential slope traces on the typed edges."""
    real = np.longdouble
    h = real(support)
    vertices = (np.asarray(edges,dtype=real)-np.asarray(query,dtype=real))/h
    normalizer = (real(78)/(real(7)*np.arccos(real(-1))))**5/h**10
    nodes, weights = rule(order)
    parts = np.zeros((len(vertices),3),dtype=real)
    for side,(a,b) in enumerate(vertices):
        tangent = b-a
        tangent /= np.sqrt(tangent@tangent)
        normal = np.array([tangent[1],-tangent[0]])
        height = normal@a
        if abs(height)>=1:
            continue
        half = np.sqrt((1-abs(height))*(1+abs(height)))
        lo,hi = max(-half,a@tangent),min(half,b@tangent)
        if hi<=lo:
            continue
        def slope_integral(begin,end,odd):
            t = begin+(end-begin)*nodes
            r = np.sqrt(t*t+height*height)
            p = 1+r*(8+r*(25+32*r))
            slope = -110*np.maximum(1-r,0)**39*p**4*(1+7*r+16*r*r)
            if odd:
                slope *= t
            return (end-begin)*(weights@slope)
        if lo<0<hi:
            # Cancel the symmetric interval of the odd trace analytically.
            # The asymmetric part still uses independent line quadrature.
            perpendicular = height*(slope_integral(0,-lo,False)+slope_integral(0,hi,False))
            tangential = slope_integral(-lo,hi,True)
        else:
            perpendicular = height*slope_integral(lo,hi,False)
            tangential = slope_integral(lo,hi,True)
        x,y = normalizer*(normal*perpendicular+tangent*tangential)
        nx,ny = normal
        parts[side] = (nx*x,(nx*y+ny*x)/2,ny*y)
    return parts


@lru_cache(2)
def _oracle_weighted_jet(vertices,query,order,kernel,alpha,profile):
    # All six kernel-derivative references consume the same physical weight.
    # Cache only six scalars for each coarse/refined rule, not a moment pack.
    nodes,weights=_oracle_samples(vertices,query,order,kernel,profile)
    polynomial=nodes[0]**alpha[0]*nodes[1]**alpha[1]
    return tuple(float(np.sum(row*polynomial)) for row in weights)


@lru_cache(2)
def _oracle_samples(vertices,query,order,kernel,profile='kernel_power5'):
    """Validation-only area nodes and physical jet weights, shared by requests.

    This cache is never imported by the runtime. Its two entries cover the
    independent coarse/refined rules for one fixture, rather than repeating
    expensive factored profile evaluation for every monomial.
    """
    from warpSPHBoundaries.curvbound.kernels import KERNELS
    shape=KERNELS[kernel]
    v=np.asarray(vertices,dtype=float)-np.asarray(query,dtype=float)
    a,b=v[1:-1]-v[0],v[2:]-v[0]
    if np.sum(a[:,0]*b[:,1]-a[:,1]*b[:,0])<0:
        v=np.concatenate((v[:1],v[:0:-1]))
    points=[0.,.5*np.pi,np.pi,1.5*np.pi,2*np.pi]
    for p,q in zip(v,np.roll(v,-1,axis=0)):
        if np.dot(p,p)>0:points.append(float(np.arctan2(p[1],p[0])%(2*np.pi)))
        d=q-p;A=d@d;B=2*(p@d);C=p@p-1
        for radius in ((.5,1.) if kernel=='cubic' else (1.,)):
            disc=B*B-4*A*(p@p-radius*radius)
            if disc>=0:
                for t in ((-B-np.sqrt(disc))/(2*A),(-B+np.sqrt(disc))/(2*A)):
                    if 0<=t<=1:
                        x=p+t*d;points.append(float(np.arctan2(x[1],x[0])%(2*np.pi)))
    points=sorted(set(points));u,w=rule(order);rnode,rweight=rule(max(36,order//2) if profile=='viscosity_morris' else 36)
    nodes=[];weights=[]
    for lo,hi in zip(points,points[1:]):
        theta=lo+(hi-lo)*u;direction=np.column_stack((np.cos(theta),np.sin(theta)))
        lower=np.zeros_like(theta);upper=np.ones_like(theta)
        for p,q in zip(v,np.roll(v,-1,axis=0)):
            edge=q-p;den=edge[0]*direction[:,1]-edge[1]*direction[:,0]
            rhs=edge[0]*p[1]-edge[1]*p[0]
            positive=den>0;negative=den<0
            lower[positive]=np.maximum(lower[positive],rhs/den[positive])
            upper[negative]=np.minimum(upper[negative],rhs/den[negative])
            upper[(den==0)&(rhs>0)]=0
        boundaries=[lower]
        if kernel=='cubic':boundaries.append(np.clip(np.full(order,.5),lower,np.maximum(lower,upper)))
        boundaries.append(upper)
        for a,b in zip(boundaries,boundaries[1:]):
            width=np.maximum(b-a,0)
            # Extended precision is explicit and confined to this independent
            # validation oracle; production remains selected ordinary FP32/64.
            r=(a[:,None]+width[:,None]*rnode).astype(np.longdouble);u1=np.maximum(1-r,0)
            if kernel=='cubic':
                inner=r<=.5
                W=np.where(inner,.5-3*r*r+3*r*r*r,u1**3)
                dW=np.where(inner,-6*r+9*r*r,-3*u1*u1)
                ddW=np.where(inner,-6+18*r,6*u1)
            else:
                P=sum(float(c)*r**p for p,c in shape.poly)
                dP=sum(p*float(c)*r**(p-1) for p,c in shape.poly if p)
                ddP=sum(p*(p-1)*float(c)*r**(p-2) for p,c in shape.poly if p>=2)
                W=u1**shape.n*P
                dW=u1**(shape.n-1)*(u1*dP-shape.n*P)
                ddW=u1**(shape.n-2)*(u1*u1*ddP-2*shape.n*u1*dP+shape.n*(shape.n-1)*P)
            norm=(float(shape.c2_pi)/np.pi)**5
            f=norm*W**5;first=norm*5*W**4*dW
            second=norm*(20*W**3*dW*dW+5*W**4*ddW)
            if profile=='viscosity_alpha':
                f=float(shape.c2_pi)/np.pi*np.divide(dW,r**3,out=np.zeros_like(r),where=r!=0)
                first=np.zeros_like(f);second=first
            elif profile=='viscosity_morris':
                f=float(shape.c2_pi)/np.pi*dW*r/(r*r+np.longdouble('.0025'))
                first=np.zeros_like(f);second=first
            elif profile=='kernel':
                ordinary_norm=float(shape.c2_pi)/np.pi
                f,first,second=ordinary_norm*W,ordinary_norm*dW,ordinary_norm*ddW
            elif profile=='cone':
                f,first,second=(3/np.pi)*u1,np.full_like(r,-3/np.pi),np.zeros_like(r)
            elif profile=='support':
                f,first,second=np.ones_like(r),np.zeros_like(r),np.zeros_like(r)
            elif profile!='kernel_power5':raise ValueError(profile)
            slope=np.divide(first,r,out=second.copy(),where=r!=0)
            ux=direction[:,0,None];uy=direction[:,1,None]
            density=(f,-first*ux,-first*uy,slope+(second-slope)*ux*ux,
                     (second-slope)*ux*uy,slope+(second-slope)*uy*uy)
            measure=(hi-lo)*w[:,None]*width[:,None]*rweight[None,:]*r
            nodes.append(np.stack((r*ux,r*uy)).reshape(2,-1))
            weights.append(np.stack([value*measure for value in density]).reshape(6,-1))
    return np.concatenate(nodes,axis=1),np.concatenate(weights,axis=1)


def fixtures(precision):
    T=np.dtype(precision)
    thin=np.array([[0.,0.],[1.,0.],[.2,.03]],dtype=T)
    rotation=np.array([[.8,-.6],[.6,.8]],dtype=T)
    cases=[
        ('clipped', [[-2.,-.2],[2.,-.2],[0.,2.]], [0.,0.]),
        ('corner', [[0.,0.],[0.,-2.],[2.,0.]], [0.,.2]),
        ('inner', [[.12,.10],[.30,.10],[.12,.28]], [0.,0.]),
        ('exterior', [[.6,.10],[.78,.10],[.6,.28]], [0.,0.]),
        ('exterior_rotated', np.array([[.6,.10],[.78,.10],[.6,.28]],dtype=T)@rotation, [0.,0.]),
        ('exterior_wall', [[-4.,0.],[4.,0.],[0.,-4.]], [0.,.6]),
        ('exterior_corner', [[0.,0.],[0.,-2.],[2.,0.]], [0.,.6]),
        ('full_disk', [[-4.,-4.],[8.,-4.],[-4.,8.]], [0.,0.]),
        ('thin',thin,thin.mean(0)),
        ('rotated',thin@rotation,thin.mean(0)@rotation),
        ('disjoint', [[2.,0.],[3.,0.],[2.,1.]], [0.,0.]),
        ('interior', [[0.,0.],[.3,0.],[0.,.3]], [.1,.1]),
        ('wall', [[-4.,0.],[4.,0.],[0.,-4.]], [0.,0.]),
    ]
    return [(label,np.asarray(v,dtype=T),np.asarray(q,dtype=T)) for label,v,q in cases]


def tail_line_oracle(s,c,dps=70):
    """Independent factored remaining-mass line integral; validation only."""
    import mpmath as mp
    from math import comb
    with mp.workdps(dps):
        s=mp.mpf(float(s));c=mp.mpf(float(c))
        def tail_mass(radius):
            t=1-radius
            return sum(comb(5,k)*5**(5-k)*(-4)**k*(t**(21+k)/(21+k)-t**(22+k)/(22+k)) for k in range(6))
        return float(mp.quad(lambda u:tail_mass(mp.sqrt(c*c+u*u))/(c*c+u*u),[abs(s),mp.sqrt(1-c*c)]))


def cancellation_kernel(precision):
    """Explicit diagnostic outputs, never part of a resident production action."""
    import warp as wp
    from warpSPHBoundaries.fluxbridge._triangle_power5 import functions
    api=functions(precision);real,vec=api.real,api.vec

    @wp.kernel(module='unique',enable_backward=False)
    def edges(vertices:wp.array(dtype=vec),support:real,out:wp.array2d(dtype=real)):
        i=wp.tid();p=vertices[i]/support;q=vertices[(i+1)%3]/support
        tangent=wp.normalize(vertices[(i+1)%3]-vertices[i])
        out[i,0]=api.edge(p,q,tangent)
        out[i,1]=api.tail_edge(p,q,tangent)
    return edges
