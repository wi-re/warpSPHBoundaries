"""Pure exact 3D radial profiles, shared without execution-runtime imports."""
import numpy as np
from ..edge.kernels import KERNELS as BLOCKS
from ..curvbound.kernels import KERNELS as SHAPES

def factored_profiles(kernel):
    """Exact c2*pi profiles as c*r**p*(piece_hi-r)**k, before rounding.

    Profile 0 is W, 1 is L=W'/r, 2 is r*Q=L'. Profiles 3/4 instead
    carry the numerators r*L and r**3*Q on cubic's outer Laurent piece.
    Wendland residual coefficients have one sign per profile, so their
    evaluation no longer cancels shifted powers with large coefficients.
    """
    from fractions import Fraction as F
    rows=[]
    for lo,hi,coeff in BLOCKS[kernel].pieces:
        laurent=len(coeff)>1 and bool(coeff[1])
        polynomials=[(0,list(coeff))]
        if laurent:
            polynomials.extend([(3,[n*c for n,c in enumerate(coeff) if n>=1]),
                                (4,[n*(n-2)*c for n,c in enumerate(coeff) if n>=1])])
        else:
            polynomials.extend([(1,[n*c for n,c in enumerate(coeff) if n>=2]),
                                (2,[n*(n-2)*c for n,c in enumerate(coeff) if n>=3])])
        for profile,poly in polynomials:
            while poly and not poly[-1]:poly.pop()
            shifted=0
            while len(poly)>1 and sum(c*hi**i for i,c in enumerate(poly))==0:
                quotient=[F(0)]*(len(poly)-1)
                quotient[-1]=-poly[-1]
                for i in range(len(quotient)-1,0,-1):
                    quotient[i-1]=hi*quotient[i]-poly[i]
                assert poly[0]==hi*quotient[0]
                poly=quotient;shifted+=1
            for radial,c in enumerate(poly):
                if c:rows.append((profile,radial,shifted,lo,hi,c))
    return tuple(rows)



def radial_arrays(kernel,precision):
    powers=[];radial_powers=[];profiles=[];bounds=[];coefficients=[]
    ratio=SHAPES[kernel].c3_pi/SHAPES[kernel].c2_pi
    for profile,radial,shifted,lo,hi,c in factored_profiles(kernel):
        if profile in (3,4):assert lo>0,'singular derivative profile must be away from the origin'
        powers.append(shifted);radial_powers.append(radial);profiles.append(profile);bounds.append((float(lo),float(hi)))
        value=float(c*ratio);high=float(np.float32(value)) if precision.startswith('float32') else value
        coefficients.append((high,value-high if precision=='float32_compensated' else 0.))
    return dict(powers=np.array(powers,dtype=np.int32),radial_powers=np.array(radial_powers,dtype=np.int32),profiles=np.array(profiles,dtype=np.int32),bounds=np.array(bounds),coefficients=np.array(coefficients))
