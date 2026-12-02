"""Check real Gauss values against Maple and time mixed randomized CUDA batches."""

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
from warpSPHBoundaries.fluxbridge.math.hypergeometric import hyp2f1

from benchmark_special_functions import time_evaluations
from check_straight_moments import ROOT, adjacent, typed
from special_function_metrics import binary_format, error_ratio, ulp_width


SEED = 104729
ULP_LIMIT = 16


@wp.kernel(enable_backward=False)
def evaluate(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = hyp2f1(chart[i, 0], chart[i, 1], chart[i, 2], chart[i, 3])


def validation_grid(precision, stress_near_one=False):
    indices = {}

    def add(a, b, c, z):
        values = tuple(typed(value, precision) for value in (a, b, c, z))
        return indices.setdefault(values, len(indices))

    charts = {}
    z_values = [-4., -3., -2., -1.5, -1., -.875, -.75, -.5, -.25, -.125, -.0625,
                0., .0625, .125, .25, .375, .5, .625, .75, .875, .9375, .984375, 1.]
    specifications = (
        ("general", "General · a = ¾, c = 5/2", .75, 2.5, range(-12, 21, 2)),
        ("unit", "Unit numerator · a = 1, c = 3", 1., 3., range(1, 24, 2)),
        ("quadratic", "Quadratic chart · a = ¾, c = 3/2", .75, 1.5, range(-8, 25, 2)),
        ("terminating", "Terminating · a = −3, c = 3/2", -3., 1.5, range(-8, 25, 2)),
    )
    for key, label, a, c, numerators in specifications:
        z_levels = z_values + ([1.25, 1.5, 2.] if key == "terminating" else [])
        b_levels = [number/8 for number in numerators]
        charts[key] = {
            "label": label, "shape": "rect", "x": z_levels, "y": b_levels,
            "parameters": {"a": a, "c": c},
            "vertices": [[add(a,b,c,z) for z in z_levels] for b in b_levels],
        }
    last_exponent = 24 if precision == "float32" else 53
    gaps = sorted({2.**-last_exponent, *(2.**-i for i in range(3, last_exponent, 2))})
    b_levels = [n/8 for n in range(-12, 21)]
    charts["near-one"] = {
        "label": "Near 1 · log₂ (1 − z), b · a = ¾, c = 5/2",
        "shape": "rect", "x_log": True, "reflect_x": True, "x": gaps, "y": b_levels,
        "parameters": {"a": .75, "c": 2.5},
        "vertices": [[add(.75,b,2.5,1-gap) for gap in gaps] for b in b_levels],
    }
    b_levels = [1.75+n/128 for n in range(-16, 17)]
    charts["near-zero-gap"] = {
        "label": "Near zero balance · log₂ (1 − z), b · a = ¾, c = 5/2",
        "shape": "rect", "x_log": True, "reflect_x": True, "x": gaps, "y": b_levels,
        "parameters": {"a": .75, "c": 2.5},
        "vertices": [[add(.75,b,2.5,1-gap) for gap in gaps] for b in b_levels],
    }
    controls = {
        add(a,b,c,z) for a,b,c in ((.5,.5,1.), (-.5,.5,1.), (1.,1.,2.), (.5,1.,1.5),
                                  (.5,.5,1.5), (1.,1.,1.5), (.5,1.5,.5))
        for z in (-16., -1., -.25, -2.**-30, 0., 2.**-30, .25, .875, adjacent(1.,-1,precision), 1.)
    }
    controls.update(add(*point) for point in (
        (1., 2., 4., .5), (1., 2., 4., -4.), (1., .25, 2., -.875),
        (1., .25, 2., 1.), (1., 2., 3., 1.), (-3., .5, 1.5, -1.),
        (-2., 3., -3., 1.5), (.2, .7, 1.3, .01), (.75, 1.25, 1.5, -.75),
    ))
    controls.update(add(.75,b,2.5,z) for b,z in ((-.5,-2.), (.25,-3.), (.5,.5), (-.25,.75)))
    controls.update(add(*point) for point in (
        (.75, .5, 2.5, .984375), (.75, 2.25, 2.5, adjacent(1.,-1,precision)),
        (.75, -.25, 2.5, 1.), (.75, 2.25, 2.5, 1.),
        (.75, 1.75, adjacent(2.5,1,precision), 1.), (.75, 1.75, adjacent(2.5,-1,precision), 1.),
        (-2.75, 2.5, adjacent(.5,1,precision), 1.),
    ))
    for b in (-.25, .75, 1.75, 2.75):
        for c in (adjacent(2.5,-1,precision), 2.5, adjacent(2.5,1,precision)):
            controls.add(add(.75,b,c,adjacent(1.,-1,precision)))
    controls.update(add(.75,b,2.5,.984375) for b in (1.75-2.**-8, 1.75, 1.75+2.**-8))
    controls.update(add(.75,b,2.5,1-2.**-11) for b in (1.625, 1.875))
    c_above_one = adjacent(1.,1,precision)
    controls.add(add(1.,(c_above_one-1)/2,c_above_one,1.))
    for point in ((1.,1.,0.,.5), (-2.,3.,-1.,.5), (1.,-.5,2.,1.25), (1.,1.,-1.,0.),
                  (1.,-10.5,12.5,-1.), (1.,-20.5,22.5,-1.), (1.,1.,-.75,.01),
                  (1.,adjacent(2.,-1,precision),2.,adjacent(1.,-1,precision))):
        add(*point)
    rng = random.Random(SEED)
    for _ in range(500):
        add(*random_point(rng))
    if stress_near_one:
        rng = random.Random(34783)
        for i in range(4096):
            c = rng.uniform(.25, 16.)
            a, b = rng.uniform(-4., 8.), rng.uniform(-4., 8.)
            if i % 4 == 1:
                a, b = rng.uniform(.0625, c), rng.uniform(.0625, c)
            if i % 4 == 2:
                b = c-a-rng.randint(-5, 7)-rng.uniform(-.3, .3)
            z = 1-2**-rng.uniform(3, last_exponent-1)
            add(a,b,c,1. if i % 4 == 3 else z)
        for i in range(256):
            order = rng.randrange(-5, 7)
            # Dyadic numerators make the exact integer and one-ULP offsets unambiguous.
            floor = max(12, 32-order*32)
            a, b = rng.randrange(floor, 256)/64, rng.randrange(floor, 256)/64
            c = a+b+order
            mode = i % 4
            if mode in (1, 2):
                c = adjacent(c, 1 if mode == 1 else -1, precision)
            elif mode == 3:
                c += rng.choice((-1,1))*2.**-rng.randrange(4, last_exponent-2)
            z = 1-2**-rng.uniform(3, last_exponent-1)
            add(a,b,c,z)
    return list(indices), charts, controls


def random_point(rng):
    mode = rng.randrange(4)
    z = rng.uniform(-2., 1.)
    c = rng.uniform(.5, 16.)
    if mode == 0:
        return 1., rng.uniform(.05,.95)*c, c, z
    if mode == 1:
        return rng.uniform(-4.,4.), rng.uniform(-4.,4.), c, z
    if mode == 2:
        return c/2, rng.uniform(-4.,4.), c, z
    return -rng.randrange(1,10), rng.uniform(-4.,4.), c, z


def maple_reference(points, maple, output):
    program = output/"reference.mpl"
    body = r'''
Digits:=75:
row:=proc(a,b,c,z)
    local f;
    if z=1 and a>0 and b>0 and c>0 and c-a-b<=0 then
        printf("ROW Infinity\n"); return
    end if;
    try
        f:=evalf(hypergeom([a,b],[c],z));
        if f=infinity then printf("ROW Infinity\n")
        elif f=-infinity then printf("ROW -Infinity\n")
        elif type(f,realcons) then printf("ROW %.56e\n",f)
        else printf("ROW NaN\n") end if;
    catch:
        printf("ROW NaN\n")
    end try;
end proc:
'''
    calls = ["row("+",".join(map(str, map(Fraction, point)))+"):" for point in points]
    program.write_text("\n".join([body,*calls,"quit:",""]))
    with (output/"maple.log").open("w") as log:
        subprocess.run([maple,"-q",str(program.resolve())], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    lines = (output/"maple.log").read_text().splitlines()
    checked = [Decimal(line.removeprefix("ROW ")) for line in lines if line.startswith("ROW ")]
    if len(checked) != len(points):
        raise ValueError(f"Incomplete Maple reference in {output/'maple.log'}")
    with (output/"maple-values.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("a","b","c","z","maple"))
        writer.writerows((*point,value) for point,value in zip(points,checked,strict=True))
    return checked


def measure(points, device, kernel=evaluate):
    inputs = wp.array(points, dtype=scalar_t, device=device)
    results = wp.empty((len(points),1), dtype=scalar_t, device=device)
    wp.launch(kernel, len(points), inputs=[inputs], outputs=[results], device=device)
    return results.list()


def validate(points, expected, controls, device, precision, output, kernel=evaluate):
    result = measure(points, device, kernel)
    binary = binary_format(precision)
    failures = accepted = 0
    errors = []
    with (output/"accuracy.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("function","x","y","a","c","actual","maple","relative_error","ulp_error","status"))
        for i, ((a,b,c,z), actual, reference) in enumerate(zip(points,result,expected,strict=True)):
            relative = ulps = None
            if math.isnan(actual):
                status = "missing required value" if i in controls else "unsupported" if not reference.is_nan() else "outside real domain"
            elif reference.is_infinite() and actual == float(reference):
                status = "expected singularity"
                accepted += 1
            elif not math.isfinite(actual) or not reference.is_finite():
                status = "unexpected nonfinite value"
            else:
                accepted += 1
                target = Fraction(reference)
                error = abs(Fraction(actual)-target)
                relative = error_ratio(error, abs(target)) if target else None
                ulps = error_ratio(error, ulp_width(abs(target), *binary))
                errors.append(ulps)
                status = "pass" if ulps <= ULP_LIMIT else "over ULP limit"
            failures += status not in ("pass","expected singularity","unsupported","outside real domain")
            writer.writerow(("Hyp2F1",z,b,a,c,actual,reference,relative,ulps,status))
    print(f"{accepted} evaluated of {len(points)} sampled inputs · peak finite error {max(errors,default=0):.4f} ULP")
    return failures


def load_reference(points, path):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if [tuple(float(row[key]) for key in ("a","b","c","z")) for row in rows] != points:
        raise ValueError("The saved Maple reference has different representable inputs")
    return [Decimal(row["maple"]) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN","maple"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--stress-near-one", action="store_true",
                        help="Add randomized near-one, endpoint and integer-gap checks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=tuple(2**n for n in range(21)))
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(args.repeats,*args.sizes) < 1:
        parser.error("Repetitions and batch sizes must be positive")
    device = wp.get_device(args.device)
    precision = {wp.float32:"float32",wp.float64:"float64"}[scalar_t]
    output = args.output or ROOT/"results"/"gauss-hypergeometric"/f"{str(device).replace(':','-')}-{precision}"
    output.mkdir(parents=True,exist_ok=True)
    points, charts, controls = validation_grid(precision, args.stress_near_one)
    if args.reference:
        expected = load_reference(points, args.reference)
    else:
        expected = maple_reference(points,args.maple,output)
    failures = validate(points,expected,controls,device,precision,output)
    if device.is_cuda:
        rng = random.Random(SEED)
        cases = [tuple(typed(v,precision) for v in random_point(rng)) for _ in range(max(args.sizes))]
        inputs = wp.array(cases, dtype=scalar_t, device=device)
        time_evaluations(inputs,device,args.sizes,args.repeats,output,(("Hyp2F1",evaluate,1),))
        sample = measure(cases[:65_536],device)
        work = {"sample_count":len(sample),"mean":{"accepted percent":100*sum(not math.isnan(v) for v in sample)/len(sample)}}
        (output/"benchmark-work.json").write_text(json.dumps(work)+"\n")
    metadata = {
        "device":str(device), "device_name":device.name, "precision":precision, "warp":wp.__version__,
        "repeats":args.repeats, "random_seed":SEED, "accuracy_limit":{"metric":"ulp","value":ULP_LIMIT}, "charts":charts,
        "workload":"Random unit-numerator, general, quadratic and terminating inputs · attempts per second",
        "reference_method":"Maple hypergeom on the exact binary inputs",
    }
    (output/"run.json").write_text(json.dumps(metadata,separators=(",",":"))+"\n")
    if failures:
        raise SystemExit(f"{failures} accuracy or required coverage violations in {output/'accuracy.csv'}")


if __name__ == "__main__":
    main()
