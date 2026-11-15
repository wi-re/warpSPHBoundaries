"""Independent periodic-channel fixtures/oracles; never runtime dependencies."""
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch

def channel(device,precision,nx=16,*,length=4.,queries=None,framed=True):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    strips=[(-.25,0.),(2.,2.25)];vertices=[];ids=[]
    for body,(lo,hi) in enumerate(strips):
        for i in range(nx):
            a,b=length*i/nx,length*(i+1)/nx
            vertices.extend([[[a,lo],[b,lo],[a,hi]],[[b,lo],[b,hi],[a,hi]]]);ids.extend([body,body])
    vertices=np.asarray(vertices,dtype=precision);ids=np.asarray(ids,dtype=np.int32)
    C=np.asarray([length/2,1.],dtype=precision);R=np.eye(2,dtype=precision)
    center=wp.array(C,dtype=real,device=device);rotation=wp.array(R,dtype=real,device=device)
    xvalues=np.asarray([.03,.2,1.7,3.8,3.97],dtype=precision)
    q=np.asarray([[x,y] for y in [.1,1.9] for x in xvalues]+[[.5,1.],[.5,-.9],[.5,2.9]],dtype=precision)
    if queries is not None:q=np.asarray(queries,dtype=precision)
    h=np.full(len(q),.4,dtype=precision);x=wp.array(q,dtype=real,device=device);hw=wp.array(h,dtype=real,device=device)
    domain=SimpleNamespace(dim=2,min=wp.array([0.,-.5],dtype=real,device=device),max=wp.array([length,2.5],dtype=real,device=device),periodic=wp.array([True,False],dtype=bool,device=device))
    slots=makeHashMapSlots(len(q),domain,wp.full(1,.4,dtype=real,device=device),device=device);grid=slots.update_device(x,hw)
    v=(vertices-C if framed else vertices).astype(precision);geo=Geometry(wp.array(v,dtype=real,device=device),2)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,device=device,
                        periodic=slots.periodicT,image_capacity=len(v)*4,cell_capacity=len(v)*64,**(dict(frame=(center,rotation)) if framed else {}))
    queries=wp.empty(len(q),dtype=vec,device=device) if framed else wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
    status=wp.zeros(1,dtype=int,device=device)
    if framed:search.local_queries_device(x,out=queries,status=status)
    return SimpleNamespace(**locals())


@lru_cache(None)
def strip_oracle(q,h,velocity,L,mass,D,base,slope,low,high,tile_low,center,order,*,tile_length=4.):
    """Independent circle/strip Cartesian quadrature, with seam cuts explicit.

    x=h*sin(theta) makes circle endpoints smooth. Split where circle/strip or
    source-tile seams meet, then Gauss-integrate y. No mesh or runtime primitives.
    """
    q=np.asarray(q);L=np.asarray(L).reshape(2,2);D=np.asarray(D).reshape(2,2)
    velocity=np.asarray(velocity);base=np.asarray(base);slope=np.asarray(slope);center=np.asarray(center)
    cuts=[-np.pi/2,0.,np.pi/2]
    for edge in [low,high]:
        distance=abs(edge-q[1])
        if distance<h:
            angle=np.arccos(distance/h);cuts.extend([-angle,angle])
    for edge in [tile_low,tile_low+tile_length]:
        ratio=(edge-q[0])/h
        if abs(ratio)<1:cuts.append(np.arcsin(ratio))
    cuts=np.unique(cuts);nodes,w=np.polynomial.legendre.leggauss(order)
    sums=[np.zeros(2),np.zeros((2,2)),np.zeros(3),0.,np.zeros(3),np.zeros(2)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        theta=(a+b)/2+(b-a)/2*nodes;dx=h*np.sin(theta);radius_y=h*np.cos(theta)
        ya=np.maximum(low,q[1]-radius_y);yb=np.minimum(high,q[1]+radius_y)
        valid=yb>ya
        if not valid.any():continue
        dx=dx[valid];theta=theta[valid];ya=ya[valid];yb=yb[valid];radius_y=radius_y[valid]
        y=(ya[:,None]+yb[:,None])/2+(yb-ya)[:,None]/2*nodes
        r=np.stack((np.broadcast_to(dx[:,None],y.shape),y-q[1]),-1)
        weight=(b-a)/2*w[valid,None]*radius_y[:,None]*(yb-ya)[:,None]/2*w[None]
        distance=np.linalg.norm(r,axis=-1)/h
        W=7/np.pi/h**2*(1-distance)**4*(1+4*distance)
        us=base+slope*(y-(low+high)/2)[...,None]
        slip=velocity+r@L.T-us;drag=slip@D.T
        nodal_force=mass*drag
        force=-np.einsum('ab,abi->i',weight*W,nodal_force)
        gradient=-np.einsum('ab,abi,abj->ij',weight*W,nodal_force,r)
        # All reactions map back to the supplied unwrapped source tile.
        p=r+q;p[...,0]=tile_low+np.mod(p[...,0]-tile_low,tile_length)
        lever=p-center
        moment=np.sum(weight*W*(lever[...,0]*nodal_force[...,1]-lever[...,1]*nodal_force[...,0]))
        body=np.r_[-force,moment]
        power=mass*np.einsum('ab,abi,abi->',weight*W,slip,drag)
        density=np.r_[np.sum(weight*W),np.einsum('ab,abi->i',weight*140/np.pi/h**4*(1-distance)**3,r)]
        field=np.einsum('ab,abi->i',weight*W,us)
        for i,value in enumerate([force,gradient,body,power,density,field]):sums[i]+=value
    return sums

