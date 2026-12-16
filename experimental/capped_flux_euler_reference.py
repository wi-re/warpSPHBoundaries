"""Offline numerical evaluation of Maple's finite-cylinder bulk Euler differentials."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import mpmath as mp

from capped_side_euler_reference import euler_panel

OUT = Path(__file__).resolve().parents[1]/"results/capped-flux-euler"


def decode_factors(fields, left, right):
    roots = defaultdict(lambda:mp.mpf(0))
    for real,imag,exponent,endpoint in fields:
        if endpoint=="L":
            root = left
        elif endpoint=="R":
            root = right
        elif endpoint=="-":
            root = mp.mpc(real,imag) if mp.mpf(imag) else mp.mpf(real)
        else:
            raise ValueError(f"unknown Euler endpoint {endpoint}")
        roots[root] += mp.mpf(exponent)
    return roots


def factors(text):
    tokens = text.split()
    if len(tokens)%4:
        raise ValueError(f"incomplete root {text}")
    return tuple(sorted(tuple(tokens[j:j+4]) for j in range(0,len(tokens),4)))


@lru_cache(maxsize=None)
def weights(lo, hi, powers, logs, digits):
    left,right = mp.mpf(lo),mp.mpf(hi)
    if left>=right:
        raise ValueError("Euler differential has empty bounds")
    a = decode_factors(powers,left,right)
    b = decode_factors(logs,left,right)
    if not b and not a:
        return right-left,mp.mpf(0)
    regular,logged = euler_panel(left,right,a,b,0,(left+right)/2)
    return regular[0],logged[0]


def read(path, digits):
    rows = defaultdict(list)
    requested = {}
    checks = {}
    mp.mp.dps = digits
    finished = False
    with path.open() as stream:
        for line in stream:
            if line.startswith("EULER "):
                header,coeff,log = line.split("|")
                _,case,kernel,term,boundary,chart,lo,hi,cr,ci,has_log,lr,li = header.split()
                plain,logged = weights(lo,hi,factors(coeff),factors(log),digits)
                factor = mp.mpc(cr,ci)
                value = factor*(plain*mp.mpc(lr,li)+logged) if int(has_log) else factor*plain
                rows[case,kernel,term].append(value)
            elif line.startswith("REQUEST "):
                _,case,kernel,term,constant = line.split()
                requested[case,kernel,term] = mp.mpf(constant)
            elif line.startswith(("CHECK ","REF ")):
                _,case,kernel,term,expected = line.split()
                checks[case,kernel,term] = mp.mpf(expected)
            elif line.startswith("PASS "):
                finished = True
            elif "Error," in line:
                raise ValueError("Maple reported an error")
    if not finished or not requested or rows.keys()-requested.keys():
        raise ValueError("incomplete Maple bulk export")
    result = {key:offset+mp.fsum(rows[key]) for key,offset in requested.items()}
    for key,value in result.items():
        if not mp.isfinite(value) or abs(mp.im(value))>mp.power(10,9-digits):
            raise ArithmeticError(f"nonreal or nonfinite bulk moment {key}: {value}")
    return {key:mp.re(value) for key,value in result.items()},checks


def check_surface(values):
    """Check the swept side, the circle equation and the fixed height of each cap."""
    with (OUT.parent/"capped-cylinder-euler"/"side-values.csv").open() as stream:
        independent = {(r["kernel"],r["term"]):mp.mpf(r["reference"]) for r in csv.DictReader(stream)
                       if r["geometry"]=="mixed"}
    kernels = {name for name,term in independent if term=="side-W"}
    if len(kernels)!=7 or len(values)!=21*len(kernels):
        raise ValueError("Incomplete mixed surface inventory")
    distance, radius = mp.mpf(".75"), mp.mpf(".5")
    errors = []
    for name in kernels:
        def moment(face, powers):
            return values["mixed",name,face+"-"+powers]
        area = moment("side","000")
        x = moment("side","100")
        errors.extend((area-independent[name,"side-W"],
                       distance*area-x-radius*independent[name,"gradient-x"],
                       moment("side","200")+moment("side","020")-2*distance*x
                       -(radius**2-distance**2)*area))
        for face, height in (("lower",0),("upper",mp.mpf(".5"))):
            errors.extend((moment(face,"001")-height*moment(face,"000"),
                           moment(face,"101")-height*moment(face,"100"),
                           moment(face,"002")-height**2*moment(face,"000")))
    maximum = max(map(abs,errors))
    if maximum>mp.mpf("1e-25"):
        raise ArithmeticError(f"surface reference failed a cap, side or normal check: {maximum}")
    print(len(errors),"surface checks; maximum absolute difference",mp.nstr(maximum,6))


def assemble(paths, indices):
    """Join verified profiles, fill symmetry zeros, and contract the full Hessian."""
    values = {}
    zero = set()
    hessians = {}
    mp.mp.dps = 45
    for src in paths:
        with src.with_suffix(".csv").open() as stream:
            for row in csv.DictReader(stream):
                key = row["geometry"],row["kernel"],row["term"]
                if key in values:
                    raise ValueError(f"duplicate direct reference {key}")
                values[key] = mp.mpf(row["reference"])
        with src.open() as stream:
            for line in stream:
                if line.startswith("ZERO "):
                    _,case,kernel,term,reason = line.split()
                    if reason!="odd-y":
                        raise ValueError(line)
                    zero.add((case,kernel,term))
                elif line.startswith("HESSIAN "):
                    _,case,kernel,term,d,a,k = line.split()
                    hessians[case,kernel,term] = d,a,k
    direct = set(values)
    for key in zero:
        if values.get(key,0)!=0:
            raise ValueError(f"reflection conflict {key}")
        values[key] = mp.mpf(0)
    for (case,kernel,term),(d,a,k) in hessians.items():
        values[case,kernel,term] = (values[case,kernel,d]-values[case,kernel,a]
                                     -(0 if k=="-" else values[case,kernel,k]))
    kernels = sorted({key[1] for key in values})
    moments = {}
    for line in indices.read_text().splitlines():
        if line.startswith("MOMENT "):
            _,term,family,i,j,k = line.split()
            moments[family,(int(i),int(j),int(k))] = term
    if len(kernels)!=7 or len(moments)!=66 or len(hessians)!=34*7:
        raise ValueError("Incomplete physical component or Hessian manifest")
    errors = []
    for kernel in kernels:
        def value(family, index):
            return values["mixed",kernel,moments[family,index]]
        # In the mixed cylinder x >= 1/4, |y| <= 1/2 and 0 <= z <= 1/2.
        # W and -W_r are positive in its interior. The sign and coordinate
        # bounds apply to each separately integrated moment before assembly.
        for (family,index),term in moments.items():
            if family not in ("W","K1","A"):
                continue
            sign = -1 if family=="A" else 1
            current = sign*value(family,index)
            if current<=0:
                raise ArithmeticError(f"wrong sign of mixed {kernel} {term}: {value(family,index)}")
            for axis,step,lower,upper in ((0,1,mp.mpf(".25"),1),(1,2,0,mp.mpf(".25")),(2,1,0,mp.mpf(".5"))):
                higher = tuple(n+(step if i==axis else 0) for i,n in enumerate(index))
                if (family,higher) in moments and not lower*current < sign*value(family,higher) < upper*current:
                    raise ArithmeticError(f"moment bound failed for mixed {kernel} {family}, {index} to {higher}")
        for family,index in moments:
            if family!="W" or sum(index)>2 or index[1]%2:
                continue
            traces = [tuple(v+(2 if axis==j else 0) for j,v in enumerate(index)) for axis in range(3)]
            errors.extend([value("L",index)-value("Wrr",index)+2*value("K1",index),
                           sum(value("A",key) for key in traces)+value("K1",index),
                           sum(value("D",key) for key in traces)-value("Wrr",index)])
        errors.append(values["mixed",kernel,"hessian-xz-xz"]-values["mixed",kernel,"hessian-xz-101"])
        errors.append(values["mixed",kernel,"hessian-zz-zz"]-values["mixed",kernel,"hessian-zz-002"])
    # Independently constructed complete side flux for the mixed finite-cylinder gradient.
    with (OUT.parent/"capped-cylinder-euler/side-values.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["geometry"]=="mixed" and row["term"]=="gradient-x":
                errors.append(values["mixed",row["kernel"],row["term"]]-mp.mpf(row["reference"]))
    maximum = max(abs(v) for v in errors)
    if maximum>mp.mpf("1e-24"):
        raise ArithmeticError(f"independent tensor or side-gradient mismatch {maximum}")
    with (OUT/"bulk-values.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("geometry","kernel","term","reference","evaluation"))
        for key,v in sorted(values.items()):
            kind = "reflection" if key in zero else "Euler" if key in direct else "Hessian contraction"
            writer.writerow((*key,mp.nstr(v,34),kind))
    print(len(direct),"direct requests,",len(hessians),"Hessian contractions,",len(zero),"reflection zeros")
    print(len(errors),"tensor, Hessian and side-gradient checks; maximum difference",mp.nstr(maximum,6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,default=OUT/"base-final.log",nargs="?")
    parser.add_argument("--assemble",type=Path,nargs="+",metavar="MAPLE_LOG")
    parser.add_argument("--indices",type=Path,default=OUT/"moment-manifest.log")
    parser.add_argument("--check-surface",action="store_true",help="validate the mixed solid's physical surface moments")
    args = parser.parse_args()
    if args.assemble:
        assemble(args.assemble,args.indices)
        return
    low,_ = read(args.source,32)
    high,checks = read(args.source,48)
    if low.keys()!=high.keys():
        raise ValueError("precision passes have different coverage")
    differences = {key:abs(low[key]-value) for key,value in high.items()}
    worst = max(differences,key=differences.get)
    if differences[worst]>mp.mpf("1e-21"):
        raise ArithmeticError(f"Euler reference precision differs at {worst}: {differences[worst]}")
    for key,expected in checks.items():
        if abs(high[key]-expected)>mp.mpf("1e-25"):
            raise ArithmeticError(f"independent reference mismatch at {key}: {high[key]-expected}")
    if args.check_surface:
        check_surface(high)
    with args.source.with_suffix(".csv").open("w") as stream:
        table = csv.writer(stream)
        table.writerow(("geometry","kernel","term","reference"))
        for key,value in high.items():
            table.writerow((*key,mp.nstr(value,35)))
    print(len(high),"signed reference values;",len(checks),"independent identities")
    print("Maximum 32/48 digit difference",mp.nstr(differences[worst],5),"at",worst)


if __name__=="__main__":
    main()
