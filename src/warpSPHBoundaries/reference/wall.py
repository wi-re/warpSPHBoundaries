"""Independent browser-fixture geometry and physical algebra; no integration backend.

These NumPy controls are validation oracles, never inputs to canonical runtime
preparation. Historical native evaluation lives only under legacy/.
"""
from itertools import permutations, product
from math import comb, factorial
from types import SimpleNamespace
import numpy as np
from ..visualizer.compute import number
from ..fluxbridge import Request, baseline
from ..fluxbridge.contract import monomials

DEFAULT_WALL = dict(dimension=2, geometry="wall", width=2., thickness=.4, depth=1.,
    fraction=.5, subdivisions=2, grading=1., angle=0., center=[0.,0.,0.],
    h=.6, kernel="w2", precision="float32", backend="numerical", device="cpu",preparation='host',
    resolution=9, slice=0., slice_plane='xy', degree=0, resistance=4., anisotropy=4., tensor_angle=0.,
    dt=.1, fluid=[0.,1.,0.], skeleton=[0.,0.,0.],
    fluid_gradient=[[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]],
    skeleton_gradient=[[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]],
    porous_enabled=True, exhaustive=False, segments=16, fibres=3, search='host')

def validate(payload):
    if not isinstance(payload,dict): raise ValueError("Configuration must be a JSON object")
    unknown=set(payload)-set(DEFAULT_WALL)-{'queries'}
    if unknown:raise ValueError('Unsupported wall configuration keys: '+', '.join(sorted(unknown)))
    c={**DEFAULT_WALL,**payload}
    for key,lo,hi,integer in (("dimension",2,3,True),("width",.2,6,False),
        ("thickness",.05,2,False),("depth",.1,4,False),("fraction",0,1,False),
        ("subdivisions",1,12,True),("grading",.5,3,False),("angle",-180,180,False),
        ("h",.05,3,False),("resolution",3,33,True),("slice",-4,4,False),
        ("degree",0,3,True),("resistance",0,1000,False),("anisotropy",1,100,False),
        ("tensor_angle",-180,180,False),("dt",0,10,False),("segments",8,64,True),
        ("fibres",1,8,True)):
        c[key]=number(c[key],key,lo,hi,integer)
    for key,choices in (("geometry",("wall","disk","fibres")),("kernel",("w2","w4","w6","cubic")),
        ("precision",("float32","float64")),("backend",("numerical","analytic")),("device",("cpu","cuda:0")),
        ("slice_plane",('xy','xz','yz')),("search",('host','device'))):
        if c[key] not in choices: raise ValueError(f"Unknown {key}")
    if c['dimension']==3 and c['geometry']!='wall':raise ValueError("3D explorer currently requires a tetrahedral wall")
    if c['backend']=='analytic' and c['precision']=='float32':
        raise ValueError("Analytic raw fp32 remains deferred; select numerical fp32 or analytic fp64")
    if c['preparation'] not in ('host','device') or (c['preparation']=='device' and (c['dimension']!=3 or c['backend']!='numerical')):
        raise ValueError('Device panel preparation requires the 3D numerical tetrahedral provider')
    for key in ('porous_enabled','exhaustive'):
        if not isinstance(c[key],bool):raise ValueError(f"{key} must be boolean")
    for key,shape in (("center",(3,)),("fluid",(3,)),("skeleton",(3,)),
        ("fluid_gradient",(3,3)),("skeleton_gradient",(3,3))):
        a=np.asarray(c[key],float)
        if a.shape!=shape or not np.isfinite(a).all() or np.max(abs(a))>100:
            raise ValueError(f"{key} must have finite shape {shape} with magnitude <= 100")
        c[key]=a.tolist()
    return c

def generate(c):
    """Conforming split interface; subdivisions change mesh, not wall dimensions."""
    d=c['dimension'];angle=np.deg2rad(c['angle']);rotation=np.eye(d)
    rotation[:2,:2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
    center=np.array(c['center'][:d]);parts=[];regions=[]
    if c['geometry']=='wall':
        cut=c['width']*(c['fraction']-.5)
        for left,right,label in ((-c['width']/2,cut,'porous'),(cut,c['width']/2,'solid')):
            if left==right:continue
            xs=left+(right-left)*np.linspace(0,1,c['subdivisions']+1)**c['grading']
            for a,b in zip(xs[:-1],xs[1:]):
                lo=np.array([a,-c['thickness']/2]+([-c['depth']/2] if d==3 else []))
                hi=np.array([b,c['thickness']/2]+([c['depth']/2] if d==3 else []))
                if d==2:
                    v=np.array([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
                    cells=[v[[0,1,2]],v[[0,2,3]]]
                else:
                    cells=[]
                    for order in permutations(range(3)):
                        v=[lo.copy()];q=lo.copy()
                        for axis in order:q=q.copy();q[axis]=hi[axis];v.append(q)
                        cells.append(np.array(v))
                for cell in cells:parts.append(cell@rotation.T+center);regions.append(label)
    else:
        # Chord geometry is explicit: refinement changes the represented circle.
        count=c['fibres'] if c['geometry']=='fibres' else 1
        radius=min(c['thickness']/2,c['width']/(3*count)) if count>1 else c['width']/2
        angles=np.arange(c['segments'])*2*np.pi/c['segments']
        for x in np.linspace(-c['width']/2+radius,c['width']/2-radius,count) if count>1 else [0.]:
            ring=np.column_stack([radius*np.cos(angles)+x,radius*np.sin(angles)])
            for a,b in zip(ring,np.roll(ring,-1,axis=0)):
                parts.append(np.array([[x,0.],a,b])@rotation.T+center);regions.append('solid')
    return SimpleNamespace(elements=np.asarray(parts), dimension=d),np.array(regions),rotation

def requests_for(d,degree):
    # D(s) times affine relative velocity squared needs degree p+2.
    return tuple(dict.fromkeys((*baseline(d),*(Request(a) for a in monomials(d,degree+2)))))

def contractions(c,queries,req,moments,rotation):
    """Common positive work for supplied affine velocities and polynomial D."""
    d=c['dimension'];n=len(queries);zero=(0,)*d;idx={r:i for i,r in enumerate(req)}
    get=lambda a,ds=():moments[:,idx[Request(tuple(a),tuple(sorted(ds)))]]
    eye=np.eye(d,dtype=int);m0=get(zero);m1=np.stack([get(a) for a in eye],axis=-1)
    m2=np.stack([np.stack([get(a+b) for b in eye],axis=-1) for a in eye],axis=-2)
    grad=np.stack([get(zero,(j,)) for j in range(d)],axis=-1)
    g1=np.stack([np.stack([get(a,(j,)) for j in range(d)],axis=-1) for a in eye],axis=-2)
    H=np.stack([np.stack([get(zero,(i,j)) for j in range(d)],axis=-1) for i in range(d)],axis=-2)
    S=np.array(c['skeleton_gradient'])[:d,:d];L=np.array(c['fluid_gradient'])[:d,:d];R=L-S
    rel=np.array(c['fluid'][:d])-np.array(c['skeleton'][:d])+(queries-np.array(c['center'][:d]))@R.T
    compression=np.einsum('ni,ni->n',rel,grad)-np.einsum('ij,nji->n',S,g1)
    t=rotation[:,0];xi=(queries-np.array(c['center'][:d]))@t/c['width']+.5
    # Exact binomial/multinomial expansion of (1+.25*xi(source))**p.
    coefficients={}
    for alpha in monomials(d,c['degree']):
        k=sum(alpha);coefficient=comb(c['degree'],k)*factorial(k)
        for a in alpha:coefficient/=factorial(a)
        coeff=coefficient*(1+.25*xi)**(c['degree']-k)
        for j,a in enumerate(alpha):coeff=coeff*(.25*t[j]/c['width'])**a
        coefficients[alpha]=coeff
    def weighted(beta):return sum(v*get(tuple(a+b for a,b in zip(alpha,beta))) for alpha,v in coefficients.items())
    wm0=weighted(zero);wm1=np.stack([weighted(a) for a in eye],axis=-1)
    wm2=np.stack([np.stack([weighted(a+b) for b in eye],axis=-1) for a in eye],axis=-2)
    a=np.deg2rad(c['tensor_angle']);axis=np.zeros(d);axis[:2]=[np.cos(a),np.sin(a)]
    tensor=c['resistance']*(np.eye(d)+(c['anisotropy']-1)*np.outer(axis,axis))
    tensor=rotation@tensor@rotation.T
    drag=-(wm0[:,None]*rel+wm1@R.T)@tensor.T
    diss=wm0*np.einsum('ni,ij,nj->n',rel,tensor,rel)+2*np.einsum('ni,ij,nj->n',rel,tensor,wm1@R.T)+np.einsum('ij,jk,kl,nli->n',R.T,tensor,R,wm2)
    integrated=tensor[None,:,:]*wm0[:,None,None]
    mobility=np.linalg.inv(np.eye(d)[None]+c['dt']*integrated)
    driven=np.einsum('nij,nj->ni',mobility,rel)
    normal=rotation[:,1]
    return dict(occupancy=m0,compression=compression,gradient=grad,first=m1,second=m2,
        hessian=H,laplacian=np.trace(H,axis1=-2,axis2=-1),resistance=integrated,
        skeleton_product=(wm0[:,None]*np.array(c['skeleton'][:d])+((queries-np.array(c['center'][:d]))*wm0[:,None]+wm1)@S.T)@tensor.T,
        drag=drag,reaction=-drag,dissipation=diss,mobility=mobility,
        normal_relative=rel@normal,normal_response=driven@normal)
