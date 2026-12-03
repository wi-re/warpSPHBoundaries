"""Check and time the signed coaxial capped-cylinder volume components."""
import argparse
import csv
import json
import math
from pathlib import Path

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_cylinder_axis import KERNELS
from check_straight_moments import ROOT
from cylinder_moments.capped_axis import capped_axis_gradient_z, capped_axis_occupancy
from cylinder_moments.coaxial import (coaxial_constant_laplacian, coaxial_diagonal_hessian,
                                      coaxial_hessian_moment, coaxial_moment)

OUT = ROOT / "results/capped-coaxial-moments"
REQUESTS = {
    "value": (0, 0, 0, 0), "value-z": (0, 0, 0, 1),
    "value-xx": (0, 2, 0, 0), "value-zz": (0, 0, 0, 2),
    "k1": (1, 0, 0, 0), "gradient-z": (1, 0, 0, 1),
    "affine-xx": (1, 2, 0, 0), "affine-zz": (1, 0, 0, 2),
    "wrr": (2, 0, 0, 0), "wrr-z": (2, 0, 0, 1), "wrr-zz": (2, 0, 0, 2),
    "projected-xx": (3, 2, 0, 0), "projected-zz": (3, 0, 0, 2),
    "projected-xxz": (3, 2, 0, 1), "angular-xx": (4, 2, 0, 0),
    "angular-zz": (4, 0, 0, 2), "laplacian": (5, 0, 0, 0),
    "laplacian-z": (5, 0, 0, 1), "laplacian-xx": (5, 2, 0, 0),
    "laplacian-zz": (5, 0, 0, 2), "laplacian-zzzz": (5, 0, 0, 4),
    "volume": (6, 0, 0, 0), "cone": (7, 0, 0, 0), "cone-z": (8, 0, 0, 1),
    "hessian-xx": (9, 2, 0, 0), "hessian-zz": (9, 0, 0, 2),
}

WEIGHTED_REQUESTS = {
    "wrr-xx": (2, 2, 0, 0), "projected-zzz": (3, 0, 0, 3),
    "projected-xxxx": (3, 4, 0, 0), "projected-xxzz": (3, 2, 0, 2), "projected-zzzz": (3, 0, 0, 4),
    "angular-xxz": (4, 2, 0, 1), "angular-zzz": (4, 0, 0, 3),
    "angular-xxxx": (4, 4, 0, 0), "angular-xxzz": (4, 2, 0, 2), "angular-zzzz": (4, 0, 0, 4),
    "hessian-xx-z": (10,0,0,1,0,0), "hessian-zz-z": (10,0,0,1,2,2),
    "hessian-xx-xx": (10,2,0,0,0,0), "hessian-xx-zz": (10,0,0,2,0,0),
    "hessian-zz-xx": (10,2,0,0,2,2), "hessian-zz-zz": (10,0,0,2,2,2),
    "hessian-xz-x": (10,1,0,0,0,2), "hessian-xz-xz": (10,1,0,1,0,2),
    "hessian-xy-xy": (10,1,1,0,0,1),
}
REQUESTS.update(WEIGHTED_REQUESTS)


def arguments(request):
    return (*request, 0, 0) if len(request) == 4 else request


@wp.kernel(enable_backward=False)
def evaluate(inputs: wp.array2d(dtype=scalar_t), kernel: int, family: int,
             x: int, y: int, z: int, a: int, b: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    radius, lower, upper = inputs[i, 0], inputs[i, 1], inputs[i, 2]
    if family == 10:
        out[i, 0] = coaxial_hessian_moment(radius,lower,upper,kernel,a,b,x,y,z)
    elif family == 9:
        out[i, 0] = coaxial_diagonal_hessian(radius, lower, upper, kernel, z)
    elif family == 5 and x+y+z == 0:
        out[i, 0] = coaxial_constant_laplacian(radius, lower, upper, kernel)
    elif family == 0 and x+y+z == 0:
        out[i, 0] = capped_axis_occupancy(radius, lower, upper, kernel)
    elif family == 1 and x+y == 0 and z == 1:
        out[i, 0] = capped_axis_gradient_z(radius, lower, upper, kernel)
    else:
        out[i, 0] = coaxial_moment(radius, lower, upper, kernel, x, y, z, family)


def check(reference_path, device, output):
    oracle = reference_path.read_text()
    if "PASS capped coaxial cylinder moment inventory" not in oracle or "Error," in oracle:
        raise ValueError("incomplete Maple reference")
    rows = {}
    for line in oracle.splitlines():
        if not line.startswith("ROW "):
            continue
        _, kernel, case, term, radius, lower, upper, reference = line.split()
        rows.setdefault((kernel, term), []).append((case, radius, lower, upper, reference))
    if set(rows) != {(k,t) for k in KERNELS for t in REQUESTS}:
        raise ValueError("missing Maple profile or term")

    summary = {}
    with (output / "signed-errors.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(("kernel","case","term","radius","lower","upper","reference","value","abs_error"))
        for (name, term), cases in rows.items():
            if len(cases) != 13:
                raise ValueError(f"wrong Maple control count for {name} {term}")
            points = [[float(r),float(lo),float(hi)] for _,r,lo,hi,_ in cases]
            inputs = wp.array(points,dtype=scalar_t,device=device)
            result = wp.empty((len(cases),1),dtype=scalar_t,device=device)
            selected = getattr(KernelFunctions,name).value
            wp.launch(evaluate,len(cases),inputs=[inputs,selected,*arguments(REQUESTS[term])],
                      outputs=[result],device=device)
            peak = max(abs(float(c[-1])) for c in cases)
            errors = []
            signs = 0
            nonfinite = 0
            unexpected = 0
            for (case,r,lo,hi,ref), value in zip(cases,result.numpy()[:,0],strict=True):
                ref, value = float(ref), float(value)
                error = abs(ref-value)
                if not math.isfinite(value):
                    nonfinite += 1
                else:
                    errors.append((error,case))
                if ref * value < 0 and abs(ref) > peak*1e-12:
                    signs += 1
                if abs(ref) <= peak*1e-12 and abs(value) > peak*0.001:
                    unexpected += 1
                writer.writerow((name,case,term,r,lo,hi,ref,value,error))
            worst, location = max(errors,default=(None,None))
            summary[f"{name}/{term}"] = dict(
                peak=peak, worst=worst, location=location,
                percent_of_peak=100*worst/peak if peak and worst is not None else None,
                wrong_sign=signs, nonfinite=nonfinite, unexpected_zero_residual=unexpected,
            )
    (output / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"{len(rows)} profile/term groups")
    print(f"Nonfinite: {sum(r['nonfinite'] for r in summary.values())}")
    print(f"Worst peak-relative: {max((r['percent_of_peak'] or 0,k,r['location']) for k,r in summary.items())}")


def bench(device, output, sizes, repeats, requested):
    # Same fixed, asymmetric set of interacting layouts for each timed scalar.
    points = []
    for i in range(max(sizes)):
        radius = (1+i%37)/32
        lower = ((i*11)%47-32)/32
        upper = lower + (1+(i*23)%43)/32
        points.append((radius, lower, upper))
    inputs = wp.array(points,dtype=scalar_t,device=device)
    for name in KERNELS:
        selected = getattr(KernelFunctions,name).value
        for term in requested:
            request = arguments(REQUESTS[term])
            folder = output / name / term
            folder.mkdir(parents=True,exist_ok=True)
            time_evaluations(inputs,device,sizes,repeats,folder,
                             [(term,evaluate,1)],(selected,*request))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","bench"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--reference", type=Path,default=OUT/"weighted"/"maple.log")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sizes",type=int,nargs="+",default=[4096,65536,1048576])
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--weighted-only",action="store_true")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    folder = args.output or OUT / "weighted" / args.device.replace(":","-") / scalar_t.__name__
    folder.mkdir(parents=True,exist_ok=True)
    if args.action == "check":
        check(args.reference,device,folder)
    else:
        requested = WEIGHTED_REQUESTS if args.weighted_only else REQUESTS
        bench(device,folder,args.sizes,args.repeats,requested)
