"""Independent fixtures for physical affine loads, never a runtime dependency.

A fixed three-particle linear reconstruction supplies both G and G^T. Numerical
area integration below is an independent test oracle, not production execution.
"""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import warp as wp


@lru_cache(None)
def reconstruction(precision):
    real=getattr(wp,precision)

    @wp.func
    def weight(node:int,axis:int):
        value=real(0.0)
        if node==0:value=real(-4.0)
        elif node==axis+1:value=real(4.0)
        return value

    @wp.kernel(module='unique',enable_backward=False)
    def forward(u:wp.array2d(dtype=real),L:wp.array3d(dtype=real)):
        q,i,j=wp.tid();start=(q//3)*3
        value=real(0.0)
        for a in range(3):value=value+u[start+a,i]*weight(a,j)
        L[q,i,j]=value

    @wp.kernel(module='unique',enable_backward=False)
    def transpose(M:wp.array3d(dtype=real),out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        q,i=wp.tid();start=(q//3)*3;value=real(0.0)
        if status[0]==0:
            for a in range(3):
                for j in range(2):value=value+M[start+a,i,j]*weight(q%3,j)
        out[q,i]=value

    return SimpleNamespace(forward=forward,transpose=transpose)


def area_oracle(q,u,L,mass,D,controls,order=128):
    """Polar Gauss angular/radial area oracle, split at all circle/axis knots.

    Used only for side-two right triangle and q in its interior. All three
    edges clip rays. Basis functions are 1-x/2-y/2,x/2,y/2.
    """
    qx,qy=q
    cuts=[0,np.pi/2,np.pi,3*np.pi/2,2*np.pi,
        np.arccos(-qx),2*np.pi-np.arccos(-qx),np.pi+np.arcsin(qy),
        2*np.pi-np.arcsin(qy),np.pi+np.arctan2(qy,qx)]
    cuts.extend(float(np.arctan2(v[1]-qy,v[0]-qx)%(2*np.pi)) for v in ((2,0),(0,2)))
    distance=(2-qx-qy)/np.sqrt(2)
    if distance<1:
        angle=np.arccos(distance)
        cuts.extend(((np.pi/4-angle)%(2*np.pi),(np.pi/4+angle)%(2*np.pi)))
    cuts=sorted(set(cuts))
    t,w=np.polynomial.legendre.leggauss(order)
    theta=np.concatenate([(t+1)*(b-a)/2+a for a,b in zip(cuts,cuts[1:])])
    angular=np.concatenate([w*(b-a)/2 for a,b in zip(cuts,cuts[1:])])
    directions=np.stack((np.cos(theta),np.sin(theta)),-1)
    ux,uy=directions.T
    R=np.minimum(1,np.minimum(np.where(ux<0,-qx/ux,np.inf),np.where(uy<0,-qy/uy,np.inf)))
    R=np.minimum(R,np.where(ux+uy>0,(2-qx-qy)/(ux+uy),np.inf))
    r=R[:,None]*(t+1)/2
    relative=r[:,:,None]*directions[:,None,:];s=relative+q
    weights=angular[:,None]*w[None,:]*R[:,None]/2*r*(7/np.pi)*(1-r)**4*(1+4*r)*mass
    phi=np.stack((1-s[:,:,0]/2-s[:,:,1]/2,s[:,:,0]/2,s[:,:,1]/2),-1)
    slip=u+relative@L.T-phi@controls;drag=slip@D.T
    return dict(force=-np.einsum('ar,ari->i',weights,drag),
                gradient_load=-np.einsum('ar,ari,arj->ij',weights,drag,relative),
                reaction=np.einsum('ar,arb,ari->bi',weights,phi,drag),
                power=np.einsum('ar,ari,ari->',weights,slip,drag))
