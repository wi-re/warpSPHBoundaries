"""Pure exact circle and projected-cylinder host plans."""
from fractions import Fraction as F
import numpy as np
from ..edge.kernels import KERNELS as BLOCKS
from ..edge.np2d import cheb_coeffs

def profiles(kernel):
    """Exact pi-free circle profiles before Chebyshev conversion/rounding."""
    pieces=BLOCKS[kernel].pieces
    mass=sum(c*(hi**(n+2)-lo**(n+2))/(n+2) for lo,hi,coeff in pieces for n,c in enumerate(coeff))
    variance=sum(c*(hi**(n+4)-lo**(n+4))/(n+4) for lo,hi,coeff in pieces for n,c in enumerate(coeff))
    assert mass==F(1,2)
    macc=F(0);aacc=F(0);result=[]
    for lo,hi,coeff in pieces:
        moff=macc-sum(c*lo**(n+2)/(n+2) for n,c in enumerate(coeff))
        macc=moff+sum(c*hi**(n+2)/(n+2) for n,c in enumerate(coeff))
        phi0=moff-mass
        apoly={n+4:c/((n+2)*(n+4)) for n,c in enumerate(coeff) if c}
        apoly[2]=phi0/2
        aoff=aacc-sum(c*lo**n for n,c in apoly.items())
        aacc=aoff+sum(c*hi**n for n,c in apoly.items())
        w={n:c for n,c in enumerate(coeff) if c}
        phi={n+2:c/(n+2) for n,c in enumerate(coeff) if c};phi[0]=phi0
        qm={n:c/(n+2) for n,c in enumerate(coeff) if c}
        qa={n-2:c for n,c in apoly.items() if c}
        ell={n-2:n*c for n,c in enumerate(coeff) if n>=2 and c}
        polynomials=[cheb_coeffs(p,hi) for p in (w,phi,qm,qa,ell)]
        result.append((lo,hi,polynomials,(moff,aoff,coeff[1] if len(coeff)>1 else F(0))))
    assert 2*aacc==-variance
    return result,(mass,aacc,variance)



def round_arrays(kind,kernel,precision,nodes):
    def paired(values):
        values=np.asarray(values,dtype=np.float64)
        high=values.astype(np.float32).astype(np.float64) if precision.startswith('float32') else values
        low=values-high if precision=='float32_compensated' else np.zeros_like(values)
        return np.stack([high,low],axis=-1)
    if kind=='cylinder':
        from ._cylinder_profiles import projected_profiles
        bounds,coefficients,constants=projected_profiles(kernel)
        budget=1e-15 if precision=='float64' else 1e-9
        lengths=np.full(coefficients.shape[:2],coefficients.shape[2],dtype=np.int32)
        for p in range(coefficients.shape[0]):
            for j in range(5):
                tail=0.
                while lengths[p,j]>1:
                    k=lengths[p,j]-1
                    if tail+abs(coefficients[p,j,k])>budget:break
                    tail+=abs(coefficients[p,j,k]);lengths[p,j]-=1
        result=dict(bounds=np.column_stack([bounds[:-1],bounds[1:]]),coefficients=paired(coefficients),lengths=lengths,offsets=paired(np.zeros((len(bounds)-1,3))),constants=paired(constants))
    else:
        pieces,constants=profiles(kernel);width=max(len(p) for _,_,polys,_ in pieces for p in polys)
        coefficients=np.zeros((len(pieces),5,width));lengths=np.zeros((len(pieces),5),dtype=np.int32)
        for i,(_,_,polys,_) in enumerate(pieces):
            for j,p in enumerate(polys):lengths[i,j]=len(p);coefficients[i,j,:len(p)]=[float(c)/np.pi for c in p]
        result=dict(bounds=np.array([[float(lo),float(hi)] for lo,hi,_,_ in pieces]),coefficients=paired(coefficients),lengths=lengths,offsets=paired([[float(c)/np.pi for c in off] for _,_,_,off in pieces]),constants=paired([float(constants[0])/np.pi,float(constants[1])/np.pi,float(constants[2])]))
    x,w=np.polynomial.legendre.leggauss(nodes);result.update(nodes=paired(x),weights=paired(w));return result
