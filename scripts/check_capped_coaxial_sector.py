"""Compare odd coaxial sector and transverse approach moments with Maple."""
import argparse
import csv
import json
import math

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_cylinder_axis import KERNELS
from check_straight_moments import ROOT
from cylinder_moments.coaxial_sector import coaxial_sector_moment, coaxial_transverse_approach

OUT = ROOT / "results/capped-coaxial-sector"
REQUESTS = {
    "value-x": (0,1,0,0), "value-y": (0,0,1,0), "value-yzzz": (0,0,1,3),
    "value-xxy": (0,2,1,0), "gradient-x": (1,1,0,0), "morris-x": (1,1,0,1),
    "wrr-x": (2,1,0,0), "projected-xz": (3,1,0,1), "projected-yyx": (3,1,2,0),
    "projected-xzzz": (3,1,0,3), "angular-xzz": (4,1,0,2), "laplacian-yzz": (5,0,1,2),
    "laplacian-xxxz": (5,3,0,1), "volume-x": (6,1,0,0), "cone-x": (7,1,0,0),
    "cone-gradient-y": (8,0,1,0), "volume": (6,0,0,0),
    "volume-xy": (6,1,1,0), "volume-xxxx": (6,4,0,0),
}


@wp.kernel(enable_backward=False)
def measure(inputs: wp.array2d(dtype=scalar_t), kernel: int, family: int,
            x: int, y: int, z: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    r, lo, hi = inputs[i,0], inputs[i,1], inputs[i,2]
    u, v = inputs[i,4], inputs[i,5]
    if inputs[i,3] > scalar_t(0):
        out[i,0] = coaxial_transverse_approach(r,lo,hi,kernel,x,y,z,family,u,v)
    else:
        out[i,0] = coaxial_sector_moment(r,lo,hi,kernel,x,y,z,family,u,v)


def check(device, directory):
    oracle = (OUT/"maple.log").read_text()
    if "PASS capped coaxial odd sector moments" not in oracle or "Error," in oracle:
        raise ValueError("independent Maple reference did not pass")
    rows = {}
    for line in oracle.splitlines():
        if line.startswith("ROW "):
            _, kernel, case, term, r, lo, hi, gate, u, v, ref = line.split()
            points = [float(value) for value in (r,lo,hi,gate,u,v)]
            rows.setdefault((kernel,term),[]).append((case,points,float(ref)))
    if set(rows) != {(k,t) for k in KERNELS for t in REQUESTS}:
        raise ValueError("missing Maple requests")
    summary = {}
    with (directory/"signed-errors.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","term","case","radius","lower","upper","approach","u","v","reference","value","error"))
        for (kernel,term), cases in rows.items():
            if len(cases) != 12:
                raise ValueError(f"missing Maple controls for {kernel}, {term}")
            data = wp.array([p for _,p,_ in cases],dtype=scalar_t,device=device)
            out = wp.empty((len(cases),1),dtype=scalar_t,device=device)
            wp.launch(measure,len(cases),inputs=[data,getattr(KernelFunctions,kernel).value,*REQUESTS[term]],
                      outputs=[out],device=device)
            peak = max(abs(r) for _,_,r in cases)
            signed = []
            nonfinite = 0
            wrong_sign = 0
            for (case,points,ref), value in zip(cases,out.numpy()[:,0],strict=True):
                value = float(value)
                error = abs(value-ref)
                if math.isfinite(value):
                    signed.append((error,case))
                else:
                    nonfinite += 1
                if peak and abs(ref)>peak*1e-12 and value*ref<0:
                    wrong_sign += 1
                writer.writerow((kernel,term,case,*points,ref,value,error))
            error,case = max(signed,default=(math.inf,""))
            summary[f"{kernel}/{term}"] = dict(
                peak=peak, abs_error=error, case=case, nonfinite=nonfinite,
                wrong_sign=wrong_sign, percent_of_peak=100*error/peak if peak else None,
            )
    (directory/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("Nonfinite",sum(item["nonfinite"] for item in summary.values()))
    print("Worst",max((v["percent_of_peak"] or 0,k,v["case"]) for k,v in summary.items()))


def bench(device, directory, sizes, repeats):
    points = []
    for i in range(max(sizes)):
        radius = (5+i%41)/32
        lower = (i%37-29)/32
        upper = lower+(i%17+10)/32
        points.append((radius,lower,upper,1,1,0.75) if i%2 else (radius,lower,upper,0,-0.375,1.125))
    data = wp.array(points,dtype=scalar_t,device=device)
    for kernel in KERNELS:
        selected = getattr(KernelFunctions,kernel).value
        for term, request in REQUESTS.items():
            out = directory/kernel/term
            out.mkdir(parents=True,exist_ok=True)
            time_evaluations(data,device,sizes,repeats,out,[(term,measure,1)],(selected,*request))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","bench"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--sizes",nargs="+",type=int,default=[4096,65536,1048576])
    parser.add_argument("--repeats",type=int,default=3)
    args = parser.parse_args()
    target = OUT/args.device.replace(":","-")/scalar_t.__name__
    target.mkdir(parents=True,exist_ok=True)
    device = wp.get_device(args.device)
    if args.action == "check":
        check(device,target)
    else:
        bench(device,target,args.sizes,args.repeats)
