"""Offline high-precision clipped Wendland2 gradient on the cylinder inventory chart.

Collapse the Maple-verified Appell F3 in its angular argument. All terms after
the constant have one sign; the omitted absolute tail is bounded explicitly.
This series is used only to build reference fields.
"""
import argparse
from functools import lru_cache
from pathlib import Path
from math import comb, ulp

import mpmath as mp
import numpy as np

from check_disc_moments import GAPS, RADII, ROOT

OUT = ROOT/"results/cylinder-gradient"
# Fixed precision for the reference, with a tighter truncation budget than a
# binary64 ulp of the dimensionless F3 factor (whose minimum exceeds 0.8).
FACTOR_TOL = mp.mpf("1e-19")


@lru_cache(maxsize=None)
def angular_weight(n):
    half = mp.mpf(1)/2
    if n == 0:
        return mp.mpf(1)
    # Build sequentially in clipped_factor; each coefficient is shared by every gap.
    return angular_weight(n-1)*(n-1-half)*(n+half)/(n*(n+5))


@lru_cache(maxsize=None)
def radial_value(n, delta):
    if delta == 1:
        return (n+4)*(n+5)/((n+mp.mpf("2.5"))*(n+mp.mpf("3.5")))
    return mp.hyp2f1(2,mp.mpf("1.5"),6+n,delta)


def clipped_factor(x, delta):
    value = radial_value(0,delta)
    power = mp.mpf(1)
    n = 0
    while True:
        n += 1
        power *= x
        weight = angular_weight(n)
        # H_n(delta)<=H_0(1)=16/7. Successive |w| ratios are <=n/(n+6).
        # Summing that majorant at x=1 gives (n+5)/5.
        tail = abs(weight)*power*(mp.mpf(16)/7)*(n+5)/5
        if tail <= FACTOR_TOL:
            return value
        value += weight*power*radial_value(n,delta)


def clipped_value(radius, distance):
    r, d = mp.mpf(radius), mp.mpf(distance)
    if d < 0 or d+r < 1:
        raise ValueError("the reference requires a clipped arc")
    gap = abs(d-r)
    if gap >= 1 or d == 0 or r == 0:
        return mp.mpf(0), mp.mpf(0)
    delta = (1-gap)*(1+gap)
    x = delta/(4*d*r)
    factor = clipped_factor(x,delta)
    return factor,(mp.mpf(21)/32)*mp.sqrt(r/d)*delta**5*factor


def generate(folder):
    mp.mp.dps = 40
    folder.mkdir(parents=True,exist_ok=True)
    factor = np.full((len(RADII),len(GAPS)),np.nan)
    gradient = np.full_like(factor,np.nan)
    for j,g in enumerate(GAPS):
        for i,r in enumerate(RADII):
            d = r+g
            if d<0 or d+r<1:
                continue
            f,value = clipped_value(float(r),float(d))
            factor[i,j],gradient[i,j] = float(f),float(value)
    np.savez_compressed(folder/"clipped-reference.npz",factor=factor,gradient=gradient,
                        radius=RADII,gap=GAPS)
    print("Clipped chart cells:",np.isfinite(gradient).sum(),"maximum gradient:",np.nanmax(gradient))


@lru_cache(maxsize=None)
def transverse_moments(gap):
    # Elementary beta integrals from maple/cylinder_gradient_bounds.mpl.
    width = 1-gap
    def beta(k):
        return mp.mpf(6)/((k+1)*(k+2)*(k+3)*(k+4))
    def radial(n):
        return mp.fsum(comb(n+1,j)*(2*gap)**(n+1-j)*width**j
                       *(gap*beta(n+1+j)+width*beta(n+2+j)) for j in range(n+2))
    return [2*comb(2*n+2,n+1)*radial(n)/(4**(n+1)*(1+gap)**n*radial(0))
            for n in (1,2,3)]


def verify(folder):
    """Check the full reference against independent bounds and direct Maple calls."""
    mp.mp.dps = 40
    with np.load(folder/"clipped-reference.npz") as data:
        field = data["gradient"]
    log = (folder/"direct-maple.log").read_text()
    if "PASS whole ring and clipped controls" not in log or "Error," in log:
        raise ValueError("direct Maple sweep is incomplete")
    overlaps = []
    visited = set()
    for line in log.splitlines():
        if line.startswith("FIELD "):
            _, row, column, value = line.split()
            i,j = int(row)-1,int(column)+len(GAPS)//2
            if (i,j) in visited:
                raise ValueError("duplicate Maple reference point")
            visited.add((i,j))
            if np.isfinite(field[i,j]):
                overlaps.append(abs(field[i,j]-float(value)))
    full_mask = (RADII[:,None]+GAPS>=0)&(2*RADII[:,None]+GAPS<=1)
    ri,gj = np.indices(field.shape)
    controls = ((ri+1)%19==1)&((gj-256)%29==0)&(RADII[:,None]+GAPS>=0)
    if visited!=set(zip(*np.where(full_mask|controls))) or max(overlaps)>2e-15:
        raise ValueError("incomplete reference or disagreement with direct clipped Maple values")
    for j,signed in enumerate(GAPS):
        gap = mp.mpf(float(abs(signed)))
        delta = (1-gap)*(1+gap)
        plane = mp.mpf("1.5")*(1-gap)**5*(1+5*gap+8*gap**2)
        mu1,mu2,mu3 = transverse_moments(gap)
        for i in np.flatnonzero(np.isfinite(field[:,j])):
            radius = mp.mpf(float(RADII[i]))
            d = radius+float(signed)
            value = field[i,j]
            if d==0 or delta==0:
                if value!=0:
                    raise ValueError("nonzero axis or empty-arc control")
                continue
            x = delta/(4*d*radius)
            scale = plane*mp.sqrt(radius/d)
            root = mp.sqrt(1-x)
            upper = scale*(1-x*mu1/2-x*x*mu2/8)
            interval = scale*mu3*x**3*(3+root)/(8*(1+root)**3)
            allowance = ulp(value)/2+(mp.mpf(21)/32)*mp.sqrt(radius/d)*delta**5*FACTOR_TOL
            if not upper-interval-allowance <= value <= upper+allowance:
                raise ValueError(f"reference violates physical enclosure at R={radius}, d={d}")
    print(f"{full_mask.sum()} whole-ring Maple cells, {len(overlaps)} direct clipped comparisons, "
          f"maximum absolute difference {max(overlaps):.3g}; all {np.isfinite(field).sum()} clipped references inside enclosure")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--verify",action="store_true")
    options = parser.parse_args()
    if options.verify:
        verify(options.output)
    else:
        generate(options.output)
