"""Evaluate a tilted finite-cylinder pressure contour from its Maple Euler differentials."""
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import mpmath as mp

from capped_side_euler_reference import euler_panel

OUT = Path(__file__).resolve().parents[1]/"results/capped-cylinder-tilted"


@lru_cache(maxsize=None)
def moments(left, right, factors, degree, digits):
    powers = defaultdict(lambda:mp.mpf(0))
    for factor in factors:
        real,imag,power = factor.split(",")
        powers[mp.mpc(real,imag)] += mp.mpf(power)
    return euler_panel(mp.mpf(left),mp.mpf(right),powers,defaultdict(int),degree)[0]


def read_values(log, digits):
    mp.mp.dps = digits
    rows = {}
    full = {}
    for line in log.splitlines():
        if line.startswith("REQUEST "):
            rows[tuple(line.split()[1:])] = []
        elif line.startswith("FULL "):
            _,name,expected = line.split()
            full[name] = mp.mpf(expected)
        elif line.startswith("TERM "):
            header,coeff,roots = line.split("|")
            _,case,kernel,axis,left,right = header.split()
            polynomial = [mp.mpf(v) for v in coeff.split()]
            measure = moments(left,right,tuple(roots.split()),len(polynomial)-1,digits)
            rows[case,kernel,axis].append(mp.fdot(measure,polynomial))
    return {key:mp.fsum(parts) for key,parts in rows.items()},full


def main():
    log = (OUT/"maple.log").read_text()
    if "PASS tilted cylinder pressure plane physical Euler differentials" not in log or "Error," in log:
        raise ValueError("Incomplete Maple contour export")
    low,_ = read_values(log,32)
    high,full = read_values(log,48)
    if len(high)!=63 or len(full)!=7:
        raise ValueError("Missing tilted plane, kernel or requested component")
    discrepancy = max(abs(v-low[key]) for key,v in high.items())
    if discrepancy>mp.mpf('1e-22'):
        raise ArithmeticError(f"Reference precision discrepancy {discrepancy}")
    for kernel,expected in full.items():
        for j in ("0","1","2"):
            check = high["full-footprint",kernel,j]-(expected if j=="0" else 0)
            mirror = high["mixed",kernel,j]-(-1 if j=="2" else 1)*high["reflected",kernel,j]
            if max(abs(check),abs(mirror))>mp.mpf('1e-32'):
                raise ArithmeticError(f"Full radial footprint or reflection mismatch {kernel} {j}")
    with (OUT/"plane-values.csv").open("w") as stream:
        table = csv.writer(stream)
        table.writerow(("geometry","kernel","component","reference"))
        for key,value in high.items():
            table.writerow((*key,mp.nstr(value,35)))
    print("63 tilted-plane components; largest precision difference",mp.nstr(discrepancy,6))
    print("Mixed Wendland2 (normal,tangent,axial-plane tangent)",
          [mp.nstr(high["mixed","Wendland2",str(j)],15) for j in range(3)])


if __name__=="__main__":
    main()
