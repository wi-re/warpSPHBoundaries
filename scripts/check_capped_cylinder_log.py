"""Compare the Warp capped logarithm with Maple and time finite mixed CUDA inputs."""

import argparse
import csv
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
import random
import subprocess

import mpmath as mp
import warp as wp
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.capped_cylinder_log import capped_cylinder_log

from benchmark_special_functions import time_evaluations
from check_capped_log_period import evaluate as euler_values, load_controls
from check_straight_moments import ROOT, adjacent, typed
from special_function_metrics import binary_format, error_ratio, ulp_width
from straight_moments.edge_resources import capture


NAME = "CappedCylinderLog"
SEED = 104729
ULP_LIMIT = 16
OUT = ROOT / "results" / "capped-cylinder-log-warp"


@wp.kernel(enable_backward=False)
def evaluate(points: wp.array2d(dtype=scalar_t), values: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    values[i, 0] = capped_cylinder_log(points[i, 0], points[i, 1], points[i, 2])


def mixed_point(rng, precision):
    while True:
        g, q, z = (typed(value, precision) for value in
                   (rng.uniform(-.625,.625), rng.uniform(.408,.565), rng.uniform(.45,.875)))
        b = ((1-q)/q)**2
        if g*g+z*z < 1 < b+z*z:
            return g, q, z if rng.getrandbits(1) else -z


def validation_grid(precision):
    indices = {}

    def index(g, q, z):
        point = tuple(typed(value, precision) for value in (g, q, z))
        return indices.setdefault(point, len(indices))

    g_levels = [i/8 for i in range(-6, 7)]
    z_levels = [0., 1/16, 1/8, 1/4, 3/8, 7/16, 1/2, 9/16, 5/8, 11/16, 3/4, 7/8, 1.]
    charts = {}
    for key, q, label in (("mixed", 4/9, "Clipped ring · q = 4/9"),
                          ("tangency", .5, "Far tangency · q = 1/2"),
                          ("whole", 9/16, "Whole ring · q = 9/16")):
        charts[key] = {"label": label, "shape": "rect", "x": g_levels, "y": z_levels,
                       "parameters": {"q": typed(q, precision)},
                       "vertices": [[index(g,q,z) for g in g_levels] for z in z_levels]}
    required = {index(*point) for point in (
        (.25,4/9,.5), (-.25,4/9,-.5), (0.,4/9,.5), (.25,.5,.5),
        (.25,adjacent(.5,-1,precision),.5), (.25,adjacent(.5,1,precision),.5),
        (.125,8/11,.375), (.25,4/9,1.), (1.,1/3,.5), (0.,.5,0.),
    )}
    rng = random.Random(SEED+1)
    for _ in range(64):
        index(*mixed_point(rng, precision))
    for g in (.875, 1-2.**-8, 1-2.**-12):
        for q in (.475, .5):
            for ratio in (1/16, 1/2, 7/8):
                index(g, q, ratio*math.sqrt((1-g)*(1+g)))
    return list(indices), charts, required


def maple_reference(points, executable, folder):
    source = folder / "reference.mpl"
    calls = [f'emit("grid{i}",{",".join(str(Fraction(value)) for value in point)}):'
             for i, point in enumerate(points)]
    source.write_text("\n".join(['read "maple/capped_log_period.mpl":', *calls, "quit:", ""]))
    receipt = folder / "maple.log"
    with receipt.open("w") as stream:
        subprocess.run([executable, "-q", str(source)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    inputs, panels, exact, *_ = load_controls(receipt)
    names = [f"grid{i}" for i in range(len(points))]
    inputs = {name: inputs[name] for name in names}
    panels = {name: panels[name] for name in names if name in panels}
    exact = {name: exact[name] for name in names if name in exact}
    lower = euler_values(inputs, panels, exact, 32)
    values = euler_values(inputs, panels, exact, 48)
    with mp.workdps(48):
        if any(abs(lower[name]-values[name]) > mp.mpf("1e-25") for name in names):
            raise ArithmeticError("Maple Euler reference did not converge on the typed grid")
        return [Decimal(mp.nstr(values[name], 43)) for name in names]


def measure(points, device, kernel=evaluate):
    inputs = wp.array(points, dtype=scalar_t, device=device)
    out = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    wp.launch(kernel, len(points), inputs=[inputs], outputs=[out], device=device)
    return out.list()


def validate(points, values, required, device, precision, output, kernel=evaluate, name=NAME):
    binary = binary_format(precision)
    results = measure(points, device, kernel)
    peak, count, failures = 0., 0, 0
    with (output / "accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("function", "x", "y", "q", "actual", "maple", "relative_error", "ulp_error", "status"))
        for i, ((g,q,z), actual, expected) in enumerate(zip(points,results,values,strict=True)):
            ulps = relative = None
            if math.isnan(actual):
                status = "missing required value" if i in required else "unsupported"
            elif not math.isfinite(actual):
                status = "unexpected nonfinite value"
            else:
                count += 1
                target = Fraction(expected)
                error = abs(Fraction(actual)-target)
                relative = error_ratio(error, abs(target)) if target else None
                ulps = error_ratio(error, ulp_width(abs(target), *binary))
                peak = max(peak, ulps)
                status = "pass" if ulps <= ULP_LIMIT else "over ULP limit"
            failures += status not in ("pass", "unsupported")
            writer.writerow((name,g,z,q,actual,expected,relative,ulps,status))
    print(f"{count} finite of {len(points)} samples · peak {peak:.3f} ULP · {failures} failures")
    if failures:
        raise ArithmeticError(f"Failed capped-cylinder log checks in {output/'accuracy.csv'}")


def benchmark_points(capacity, device, precision, sample=mixed_point, kernel=evaluate, require_all=False):
    rng = random.Random(SEED)
    selected, pool = [], 0
    block = min(capacity, 65_536)
    while len(selected) < capacity and pool < 32*capacity:
        candidates = [sample(rng, precision) for _ in range(block)]
        selected.extend(point for point, value in zip(candidates,measure(candidates, device, kernel),strict=True)
                        if math.isfinite(value))
        pool += block
        if require_all and len(selected) != pool:
            raise ArithmeticError(f"{pool-len(selected):,} nonfinite values among {pool:,} randomized inputs")
    if len(selected) < capacity:
        raise ArithmeticError(f"Only {len(selected):,} finite points in a pool of {pool:,}")
    print(f"{len(selected):,} finite values in a randomized pool of {pool:,}")
    return wp.array(selected[:capacity], dtype=scalar_t, device=device), len(selected), pool


def run(name, root, grid, oracle, sample, kernel, workload, new_only=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    parser.add_argument("--reuse-reference", action="store_true")
    parser.add_argument("--ptxas", help="Offline CUDA assembler for spill and stack statistics")
    parser.add_argument("--sizes", type=int, nargs="+", default=tuple(2**n for n in range(19)))
    parser.add_argument("--repeats", type=int, default=7)
    if new_only is not None:
        parser.add_argument("--new-only", action="store_true",
                            help="Time the newly supported inputs in a separate cohort")
    args = parser.parse_args()
    if min(args.repeats, *args.sizes) < 1:
        parser.error("Repetitions and batch sizes must be positive")
    precision = {wp.float32:"float32", wp.float64:"float64"}[scalar_t]
    device = wp.get_device(args.device)
    output = root / f"{str(device).replace(':','-')}-{precision}"
    if new_only is not None and args.new_only:
        if not device.is_cuda:
            parser.error("--new-only requires a CUDA device")
        output /= "new-only"
        sample, workload = new_only
    output.mkdir(parents=True, exist_ok=True)
    points, charts, required = grid(precision)
    cpu_reference = root / f"cpu-{precision}" / "maple-values.csv"
    if device.is_cuda or args.reuse_reference:
        with cpu_reference.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [tuple(float(row[k]) for k in ("g", "q", "z")) for row in rows] != points:
            raise ValueError("Reference does not match the exact typed grid")
        values = [Decimal(row["maple"]) for row in rows]
    else:
        values = oracle(points, args.maple, output)
        with cpu_reference.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("g", "q", "z", "maple"))
            writer.writerows((*point,value) for point,value in zip(points,values,strict=True))
    validate(points, values, required, device, precision, output, kernel, name)
    if device.is_cuda:
        inputs, finite, pool = benchmark_points(max(args.sizes), device, precision, sample, kernel,
                                                require_all=len(required) == len(points))
        time_evaluations(inputs, device, args.sizes, args.repeats, output, ((name, kernel, 1),))
        allocation = output / "allocation"
        allocation.mkdir(exist_ok=True)
        capture(kernel, device, 256, allocation, ptxas=args.ptxas)
        resources = json.loads((allocation / "inventory-resources.json").read_text())
        resources.update({f"offline_{key}": value for key, value in resources.get("offline_ptxas", {}).items()})
        (output / "resources.json").write_text(json.dumps({name: resources}, indent=2)+"\n")
        workload += f" · {finite:,} of {pool:,} candidates returned a finite value"
    meta = {"device": str(device), "device_name": device.name, "precision": precision, "warp": wp.__version__,
            "repeats": args.repeats, "random_seed": SEED, "accuracy_limit": {"metric": "ulp", "value": ULP_LIMIT},
            "charts": charts, "workload": workload,
            "reference_method": "Independent Maple Euler panels on exact binary inputs"}
    if device.is_cuda and new_only is not None and not args.new_only:
        meta["coverage_benchmark"] = True
    (output / "run.json").write_text(json.dumps(meta, indent=2)+"\n")


def main():
    run(NAME, OUT, validation_grid, maple_reference, mixed_point, evaluate,
        "Finite randomized mixed cap–sphere prefixes")


if __name__ == "__main__":
    main()
