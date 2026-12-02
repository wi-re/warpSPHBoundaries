"""Check the three normalized cylinder weights against independent Maple Appell values."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import subprocess

import warp as wp
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.cylinder_appell import cylinder_appell_clipped, cylinder_appell_whole

from benchmark_special_functions import time_evaluations
from check_straight_moments import ROOT, adjacent, typed
from cylinder_appell_reference import reference_moments
from cylinder_appell_work import count_operations, mean_operations
from special_function_metrics import binary_format, error_ratio, ulp_width


@wp.kernel(enable_backward=False)
def clipped_log(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    weight, _unused0, _unused1 = cylinder_appell_clipped(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def clipped_angle0(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    _unused0, weight, _unused1 = cylinder_appell_clipped(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def clipped_angle1(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    _unused0, _unused1, weight = cylinder_appell_clipped(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def whole_log(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    weight, _unused0, _unused1 = cylinder_appell_whole(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def whole_angle0(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    _unused0, weight, _unused1 = cylinder_appell_whole(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def whole_angle1(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    _unused0, _unused1, weight = cylinder_appell_whole(chart[i, 0], chart[i, 1])
    out[i, 0] = weight


@wp.kernel(enable_backward=False)
def clipped_shared(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    log, angle0, angle1 = cylinder_appell_clipped(chart[i, 0], chart[i, 1])
    out[i, 0] = log
    out[i, 1] = angle0
    out[i, 2] = angle1


@wp.kernel(enable_backward=False)
def whole_shared(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    log, angle0, angle1 = cylinder_appell_whole(chart[i, 0], chart[i, 1])
    out[i, 0] = log
    out[i, 1] = angle0
    out[i, 2] = angle1


SEED = 104729
ULP_LIMIT = 12
KERNELS = {
    "clipped": (clipped_log, clipped_angle0, clipped_angle1, clipped_shared),
    "whole": (whole_log, whole_angle0, whole_angle1, whole_shared),
}
QUANTITIES = ("AppellLog", "AppellAngle0", "AppellAngle1")
PRINT_REFERENCE = '''
printRow:=proc(regime, ax, bx)
    local d,RR,aa,bb,result,knd;
    if (regime="clipped" and (ax=1 or bx=0)) or (regime="whole" and ax=1 and bx=1) then
        printf("ROW 0 0 0\\n"); return
    elif regime="whole" and bx=0 then
        printf("ROW Infinity Infinity 0\\n"); return
    end if;
    if regime="clipped" then aa:=ax; bb:=aa+(1-aa)/bx
    else bb:=bx; aa:=ax*bb end if;
    d:=(sqrt(bb)-sqrt(aa))/2; RR:=(sqrt(bb)+sqrt(aa))/2;
    printf("ROW");
    for knd in ["log","angle0","angle1"] do
        result:=CylinderReference:-InfiniteWeight(knd,d,RR,1);
        if result=infinity then printf(" Infinity")
        else printf(" %.46e",evalf(result)) end if;
    end do;
    printf("\\n");
end proc:
'''


def input_grid(precision, divisions):
    indices = {}
    uniform = [typed(i/divisions, precision) for i in range(divisions+1)]
    powers = [1, 2, 3, 4, 6, 8, 12, 16, 20] if precision == "float32" else [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48]
    log_levels = [2.0**-power for power in reversed(powers)] + [1.]

    def add(p, q):
        point = (typed(p, precision), typed(q, precision))
        return indices.setdefault(point, len(indices))

    charts = {}
    for key, label, levels, logarithmic in (
        ("linear", "Linear ratios", uniform, False), ("log", "Log₂ ratios", log_levels, True),
    ):
        charts[key] = {"label": label, "shape": "rect", "log": logarithmic, "x": levels, "y": levels,
                       "vertices": [[add(x,y) for x in levels] for y in levels]}
    for p in [0., .125, .5, .875, adjacent(1.,-1,precision), 1.]:
        for q in [adjacent(.5,-1,precision), .5, adjacent(.5,1,precision), adjacent(.625,-1,precision),
                  .625, adjacent(.625,1,precision), adjacent(1.,-1,precision)]:
            add(p,q)
    for q in [2.0**-k for k in powers]:
        for p in [.125,.5,.875,1.]:
            add(1.-q,p)
    return list(indices), charts


def clipped_transitions(precision):
    ratios = [typed(.5 + j/200, precision) for j in range(-4, 27)]
    for x in (.5, .625):
        ratios.extend(adjacent(x, direction, precision) for direction in (-1, 1))
    offsets = [i/16 for i in range(16)]
    offsets += [2.**-24, 2.**-12, .03125, .09375, adjacent(.5,-1,precision),
                adjacent(.5,1,precision), adjacent(1.,-1,precision)]
    points = {(a,x) for a in offsets for x in ratios}
    for a in offsets:
        width = 1-Fraction(a)
        end = min(width, Fraction(1,2))
        # Resolve the sign-mode crossover on both sides at the run precision.
        x = typed(float(width/(width+end)), precision)
        if x <= .625:
            points.update((a,z) for z in (adjacent(x,-1,precision), x, adjacent(x,1,precision)))
    return sorted(points)


def reference_points(points, regime, maple, output):
    inputs = ['read "maple/cylinder_reference.mpl":', PRINT_REFERENCE]
    for point in points:
        gaps = [min(x,1-x) for x in point if 0 < x < 1]
        digits = 90 - 2*math.floor(math.log10(min(gaps, default=1.)))
        x,y = map(Fraction,point)
        inputs.append(f'Digits:={digits}: printRow("{regime}",{x},{y}):')
    source = output/"reference.mpl"
    source.write_text("\n".join([*inputs,"quit:",""]))
    with (output/"maple.log").open("w") as log:
        subprocess.run([maple,"-q",str(source.resolve())],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    receipt = (output/"maple.log").read_text()
    if "Error," in receipt:
        raise RuntimeError(f"Maple error in {output/'maple.log'}")
    rows = [tuple(map(Decimal,line.split()[1:])) for line in receipt.splitlines() if line.startswith("ROW ")]
    if len(rows) != len(points) or any(len(row) != 3 or any(x.is_nan() for x in row) for row in rows):
        raise RuntimeError(f"Incomplete Maple results in {output/'maple.log'}")
    return rows


def save_reference(points, rows, output):
    with (output/"maple-values.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("x","y","log","angle0","angle1"))
        writer.writerows((*point,*row) for point,row in zip(points,rows,strict=True))


def load_reference(points, path):
    with path.open(newline="") as file:
        rows=list(csv.DictReader(file))
    if [(float(row["x"]),float(row["y"])) for row in rows] != points:
        raise ValueError("The saved reference has a different representable input grid")
    return [tuple(Decimal(row[key]) for key in ("log","angle0","angle1")) for row in rows]


def check(points, reference, evaluations, shared, device, output, precision, regime):
    count = len(points)
    data = wp.array(points, dtype=scalar_t, device=device)
    paired = wp.empty((count,3),dtype=scalar_t,device=device)
    wp.launch(shared,count,inputs=[data],outputs=[paired],device=device)
    shared_values=paired.list()
    operations = count_operations(data, regime, count)
    mantissa, normal_exp = binary_format(precision)
    failures = 0
    with (output/"accuracy.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("function","x","y","actual","maple","relative_error","ulp_error","status",
                         "estimated_ops","shared_estimated_ops"))
        for col, (label,kernel,_) in enumerate(evaluations):
            result = wp.empty((count,1),dtype=scalar_t,device=device)
            wp.launch(kernel,count,inputs=[data],outputs=[result],device=device)
            maximum = 0.
            for i,(point,row,actual) in enumerate(zip(points,reference,result.list(),strict=True)):
                ref=row[col]
                status="pass"
                rel,ulps=None,None
                if ref.is_infinite():
                    status="expected singularity" if actual==math.inf else "incorrect singular limit"
                    if shared_values[3*i+col] != math.inf:
                        status="incorrect shared singular limit"
                elif not math.isfinite(actual) or not math.isfinite(shared_values[3*i+col]):
                    status="nonfinite output"
                else:
                    target=Fraction(ref)
                    error=abs(Fraction(actual)-target)
                    shared_error=abs(Fraction(shared_values[3*i+col])-target)
                    rel=error_ratio(error,target) if target else None
                    unit=ulp_width(target,mantissa,normal_exp)
                    ulps=error_ratio(error,unit)
                    maximum=max(maximum,ulps)
                    if ulps > ULP_LIMIT:
                        status="over ULP limit"
                    elif error_ratio(shared_error,unit) > ULP_LIMIT:
                        status="shared output over ULP limit"
                failures+=status not in ("pass","expected singularity")
                writer.writerow((label,*point,actual,ref,rel,ulps,status,operations[i][col],operations[i][3]))
            print(f"{label} · {count} inputs · max finite error {maximum:.4f} ULP")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime",choices=KERNELS)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--divisions",type=int,default=16)
    parser.add_argument("--maple",default=os.getenv("MAPLE_BIN","maple"))
    parser.add_argument("--oracle",choices=("auto","maple"),default="auto",
                        help="Use direct Maple F3 on both grids, including whole-ring continuation")
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--transitions", action="store_true", help="Add clipped recurrence transition probes")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sizes",type=int,nargs="+",default=tuple(2**n for n in range(21)))
    parser.add_argument("--repeats",type=int,default=7)
    args=parser.parse_args()
    if min(args.divisions,args.repeats,*args.sizes)<1:
        parser.error("Divisions, repetitions and batch sizes must be positive")
    if args.transitions and args.regime != "clipped":
        parser.error("--transitions is only defined for the clipped chart")
    device=wp.get_device(args.device)
    precision={wp.float32:"float32",wp.float64:"float64"}[scalar_t]
    output=args.output or ROOT/"results"/"appell-cylinder"/f"{args.regime}-{str(device).replace(':','-')}-{precision}"
    output.mkdir(parents=True,exist_ok=True)
    points,charts=input_grid(precision,args.divisions)
    if args.reference:
        reference=load_reference(points,args.reference)
    elif args.oracle=="maple":
        reference=reference_points(points,args.regime,args.maple,output)
        save_reference(points,reference,output)
    elif args.regime=="whole":
        reference=reference_moments(points,args.regime)
        save_reference(points,reference,output)
    else:
        regular=[point for point in points if point[1]<.999]
        tangent=[point for point in points if point[1]>=.999]
        values=dict(zip(regular,reference_points(regular,args.regime,args.maple,output),strict=True))
        values.update(zip(tangent,reference_moments(tangent,args.regime),strict=True))
        reference=[values[point] for point in points]
        save_reference(points,reference,output)
    if args.transitions:
        seen = set(points)
        extra = [point for point in clipped_transitions(precision) if point not in seen]
        if args.oracle == "maple":
            transition_folder = output/"transitions"
            transition_folder.mkdir(exist_ok=True)
            reference.extend(reference_points(extra, args.regime, args.maple, transition_folder))
        else:
            reference.extend(reference_moments(extra, args.regime))
        points.extend(extra)
    *kernels,shared=KERNELS[args.regime]
    evaluations=tuple((name+args.regime.capitalize(),kernel,1) for name,kernel in zip(QUANTITIES,kernels,strict=True))
    failures=check(points,reference,evaluations,shared,device,output,precision,args.regime)
    if device.is_cuda:
        rng=random.Random(SEED)
        count=max(args.sizes)
        inputs=wp.array([(typed(1-rng.random(),precision),typed(1-rng.random(),precision)) for _ in range(count)],
                        dtype=scalar_t,device=device)
        time_evaluations(inputs,device,args.sizes,args.repeats,output,evaluations)
        shared_folder=output/"shared"
        shared_folder.mkdir(exist_ok=True)
        time_evaluations(inputs,device,args.sizes,args.repeats,shared_folder,(("AppellShared",shared,3),))
        work = mean_operations(inputs, args.regime, min(count, 65_536), [name for name, _, _ in evaluations])
        (output/"benchmark-work.json").write_text(json.dumps(work, separators=(",", ":"))+"\n")
    (output/"run.json").write_text(json.dumps({
        "device":str(device),"device_name":device.name,"precision":precision,"warp":wp.__version__,
        "repeats":args.repeats,"accuracy_limit":{"metric":"ulp","value":ULP_LIMIT},
        "workload":"Uniform independent normalized geometry ratios in (0, 1)","random_seed":SEED,
        "charts":charts,"reference_method":("Maple Appell F₃ and exact geometry limits" if args.oracle=="maple" else
                                             "Maple identities and high-precision analytic moments"),
    },separators=(",",":"))+"\n")
    if failures:
        raise SystemExit(f"{failures} accuracy violations in {output/'accuracy.csv'}")


if __name__=="__main__":
    main()
