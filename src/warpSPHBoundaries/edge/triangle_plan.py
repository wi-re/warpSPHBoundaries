"""Exact static metadata and quadrature plans shared by triangle backends."""
from fractions import Fraction
from functools import lru_cache
import numpy as np
from .kernels import kernel as get_kernel
from .np_fem import kernel_ubasis

def plane_second_moment(kernel):
    """int_plane y_x² W = int_plane y_y² W, h=1; exact rational normalization."""
    return float(sum(Fraction(co)*(hi**(k+4)-lo**(k+4))/Fraction(k+4)
                     for lo,hi,coeffs in get_kernel(kernel).pieces for k,co in enumerate(coeffs)))


def plane_channels(kernel):
    """Exact rational whole-support mass shared by lam and both g1 diagonals."""
    mass = float(2*sum(Fraction(co)*(hi**(k+2)-lo**(k+2))/Fraction(k+2)
                       for lo,hi,coeffs in get_kernel(kernel).pieces for k,co in enumerate(coeffs)))
    second = plane_second_moment(kernel)
    return np.array([mass,0.,0.,0.,0.,mass,0.,0.,mass,second,0.,second])


def prepare(vertices, edges):
    """Static triangle metadata or None; no per-evaluation geometry host reads."""
    if len(vertices)!=3 or len(edges)!=3:
        return None
    v=vertices.detach().cpu().numpy()
    e={tuple(pair) for pair in edges.detach().cpu().tolist()}
    if e not in [{(0,1),(1,2),(2,0)},{(0,2),(2,1),(1,0)}]:
        return None
    orient = [0,1,2] if (0,1) in e else [0,2,1]
    vf=[[Fraction(float(co)) for co in p] for p in v]
    a,b,c=[vf[i] for i in orient]
    signed=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    if not signed:
        return None
    # Short edge is the transverse direction. Preserve the integration sign.
    short=int(np.argmin([np.dot(v[(i+1)%3]-v[i],v[(i+1)%3]-v[i]) for i in range(3)]))
    return ([short,(short+2)%3,(short+1)%3],float(abs(signed)),float(1 if signed>0 else -1))



@lru_cache(None)
def host_plan(kernel):
    ub=[(float(R),k,float(co)) for R,d in kernel_ubasis(kernel).items() for k,co in d.items()]
    radii=sorted(set(v[0] for v in ub))
    if len(radii)>2:
        raise NotImplementedError('Conditioned triangle device rule supports at most two kernel radii')
    roots,weights=[],[]
    for count in [8,16,32]:
        x,w=np.polynomial.legendre.leggauss(count)
        roots.extend((x+1)/2);weights.extend(w/2)
    origin_piece=get_kernel(kernel).pieces[0]
    arrays=tuple(np.array(a,dtype=np.int32 if k==2 else np.float64) for k,a in enumerate((radii,[v[0] for v in ub],[v[1] for v in ub],[v[2] for v in ub],[float(co) for co in origin_piece[2]],roots,weights,plane_channels(kernel))))
    return arrays,min(.125,float(origin_piece[1]))
