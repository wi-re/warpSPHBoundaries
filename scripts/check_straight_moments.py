"""Compare straight-sided Warp primitives with exact Maple moments on typed geometry.

The reference subcommand runs independently of candidate code. Measure runs a
single candidate on saved inputs. Compare joins those measurements against Maple.
See docs/validation.md for adapter details.
"""

import argparse
import csv
from contextlib import contextmanager
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
KERNELS = ("Wendland2", "Wendland4", "Wendland6", "CubicSpline",
           "QuarticSpline", "QuinticSpline", "B7")
COMPONENTS = ("mass", "Cxx", "Cxy", "Cyy", "L", "Bxx", "Byy")


def typed(value, precision):
    if precision == "float64":
        return float(value)
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def adjacent(value, direction, precision):
    if precision == "float64":
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    bits, = struct.unpack("I", struct.pack("f", value))
    return struct.unpack("f", struct.pack("I", bits + direction))[0]


def sweep_cases(precision, samples, seed):
    cases = []

    def add(label, vertices, q=(0, 0), h=1, base=None):
        def point(p):
            return [typed(v, precision) for v in p]

        case = dict(id=label, query=point(q), h=typed(h, precision))
        if base is None:
            case["triangle"] = [point(v) for v in vertices]
        else:
            case.update(loops=[[point(v) for v in loop] for loop in vertices], base=base)
        cases.append(case)

    # The long base cuts a full chord. Place it exactly on and on either
    # side of every distinct internal knot of the seven simulation kernels.
    def cap(d):
        return [(-4, d), (4, d), (0, d+4)]

    for label, d in (("centre", 0), ("near-centre", 2**-12), ("inside", -.5),
                     ("near-rim", 1-2**-8), ("grazing", 1-2**-16),
                     ("tangent", 1), ("miss", 1+2**-8)):
        add(label, cap(d))
    for num, den in ((1, 7), (1, 5), (1, 3), (3, 7), (1, 2), (3, 5), (2, 3), (5, 7), (1, 1)):
        knot = typed(num/den, precision)
        for label, d in (("lo", adjacent(knot, -1, precision)), ("on", knot),
                         ("hi", adjacent(knot, 1, precision))):
            add(f"knot-{num}-{den}-{label}", cap(d))

    square = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
    for label, q in (("corner", (.3125, .5625)), ("grazing-cap", (.265625, .859375)),
                     ("edge", (.0625, .5)), ("vertex", (.5, .5)), ("contained", (0, 0))):
        add(label+"-triangle-a", square[:3], q, .375)
        add(label+"-triangle-b", [square[0], square[2], square[3]], q, .375)
        angle = {"edge": .5, "vertex": .25, "contained": 1}.get(label, 0)
        add(label+"-polygon", [square], q, .375, angle)

    hole = [(-.25, -.25), (-.25, .25), (.25, .25), (.25, -.25)]
    for label, q, fraction in (("interior", (0, 0), 0), ("near", (.1875, 0), 0),
                               ("edge", (.25, 0), .5), ("vertex", (.25, .25), .75)):
        add("hole-"+label, [square, hole], q, .25, fraction)

    # Establish orientation and h scaling on the same shape, then round
    # the physical coordinates at the target precision before normalization.
    tri = [(-.75, -.375), (.875, -.125), (.1875, .6875)]
    for h in (2**-8, 1, 2**8):
        for shift in (0, 128):
            for reverse in (False, True):
                vertices = [[(x+shift)*h, (y-shift)*h] for x, y in tri]
                add(f"scale-{h}-{shift}-{int(reverse)}", vertices[::-1] if reverse else vertices,
                    (h*shift, -h*shift), h)
    for h, shift in ((.37, 0), (.37, 1103.25), (3.7, -19.75)):
        loop = [[shift + h*x, -shift + h*y] for x, y in tri]
        add(f"translated-polygon-{shift}", [loop], (shift, -shift), h, 1)
    # Both probes lie above the query. Give the polygon the same physical
    # area as the triangle, with its outer loop in positive orientation.
    short = [(.25, .5), (.25+2**-19, .5), (-.375, .25)]
    sliver = [(0, .25), (.75, .5), (.75, .5+2**-16)]
    add("short-edge", short)
    add("short-edge-loop", [short[::-1]], base=0)
    add("thin-sliver", sliver)
    add("thin-sliver-loop", [sliver], base=0)

    # A thin closed strip can be split either along its diagonal into two
    # triangles or at the midpoint of one long edge in the directed loop.
    a, b, c = sliver
    d = (0, .25+2**-16)
    add("strip-triangle-a", [a, b, c])
    add("strip-triangle-b", [a, c, d])
    add("strip-loop", [[a, b, c, d]], base=0)
    add("strip-split-loop", [[a, (.375, .375), b, c, d]], base=0)

    # Nearly equal chord fluxes can cancel at the outer rim, at an
    # internal spline knot, or against the winding contribution near zero.
    for label, left, right, height, width in (
        ("grazing", -4, 4, 1-2**-8, 2**-20),
        ("grazing-thinner", -4, 4, 1-2**-16, 2**-22),
        ("partial-grazing", 2**-5, 2, 1-2**-8, 2**-19),
        ("below-knot", -4, 4, .5-2**-12, 2**-16),
        ("across-knot", -4, 4, .5-2**-20, 2**-17),
        ("near-origin", -4, 4, 2**-12, 2**-22),
        ("across-origin", -4, 4, -2**-21, 2**-18),
    ):
        a, b = (left, height), (right, height)
        c, d = (right, height+width), (left, height+width)
        add(f"chord-strip-{label}-loop", [[a, b, c, d]], base=int(height < 0 < height+width))
        add(f"chord-strip-{label}-triangle-a", [a, b, c])
        add(f"chord-strip-{label}-triangle-b", [a, c, d])
        if label in ("below-knot", "partial-grazing", "across-origin"):
            # An oblique line through a narrow strip subtracts nearly equal
            # products for its signed height. Transform exactly, then round
            # each world vertex once at the requested Core precision.
            for frame, co, si, scale, qx, qy in (
                ("quarter", 0, 1, 2, 0, 0),
                ("oblique", Fraction(3, 5), Fraction(4, 5), 1, 0, 0),
                ("placed", Fraction(-4, 5), Fraction(3, 5), 4, Fraction(1, 2), -1),
            ):
                vertices = []
                for x, y in (a, b, c, d):
                    x, y = Fraction(x), Fraction(y)
                    vertices.append((qx+scale*(co*x-si*y), qy+scale*(si*x+co*y)))
                a1, b1, c1, d1 = vertices
                prefix = f"chord-strip-{label}"
                add(f"{prefix}-loop-{frame}", [vertices], (qx, qy), scale,
                    base=int(height < 0 < height+width))
                add(f"{prefix}-triangle-a-{frame}", [c1, b1, a1], (qx, qy), scale)
                add(f"{prefix}-triangle-b-{frame}", [d1, c1, a1], (qx, qy), scale)

    add("collinear", [(0, .25), (.25, .5), (.5, .75)])
    add("repeated-vertex", [(0, .25), (0, .25), (.75, 0)])

    # Seeded binary coordinates also give oblique edges and partial chords.
    rng = random.Random(seed)
    for i in range(samples):
        vertices = [[rng.randint(-96, 96)/64 for _ in range(2)] for _ in range(3)]
        q = [rng.randint(-16, 16)/64 for _ in range(2)]
        add(f"oblique-{i}", vertices, q)
    # One-sided intersections whose perpendicular foot lies outside the
    # clipped segment. These exercise endpoint differences at the rim.
    for deficit in (2**-4, 2**-10, 2**-16):
        tip = 1 - deficit
        add(f"corner-cap-{deficit}", [(tip, 0), (1.25, 0), (tip, .5)])
        add(f"offset-cap-{deficit}", [(tip, deficit), (1.25, .0625), (tip, .5)])
    return cases


def normalized_geometry(case):
    q = list(map(Fraction, case["query"]))
    h = Fraction(case["h"])

    def coords(vertices):
        return [[(Fraction(x)-q[j])/h for j, x in enumerate(p)] for p in vertices]

    if "triangle" in case:
        kind, shape = "triangle", coords(case["triangle"])
    else:
        kind, shape = "polygon", [coords(loop) for loop in case["loops"]]

    def maple(v):
        if isinstance(v, list):
            return "[" + ",".join(maple(x) for x in v) + "]"
        return str(v)
    return f'["{kind}",{maple(shape)}]'


def maple_reference(cases, maple, digits):
    # Equivalent translations/scalings have identical *exact* normalized
    # coordinates only if rounding the physical inputs preserved the shape.
    domains = [normalized_geometry(case) for case in cases]
    unique = list(dict.fromkeys(domains))
    source = ['read "maple/moment_reference.mpl":', f'Digits:={digits}:',
              'wall := proc(g,k) local a; return [MomentReference:-Moment(g,[0,0],1,k,"W",[0,0]),'
              'seq(MomentReference:-Moment(g,[0,0],1,k,"K1",a),a in [[2,0],[1,1],[0,2]]),'
              'MomentReference:-Laplacian(g,[0,0],1,k)]; end proc:']
    for i, dom in enumerate(unique):
        source += [f'g:={dom}:', 'for k in kernelNames do',
                   f'  v:=wall(g,k): printf("ROW {i} %s",k):',
                   '  for a in [op(v),v[2]-v[1],v[4]-v[1]] do printf(" %.40e",evalf(a)) end do: printf("\\n"): end do:']
    # Maple can exit successfully on symbolic input errors. Reject incomplete
    # output in addition to inspecting its diagnostics.
    with TemporaryDirectory() as tmp:
        script = Path(tmp)/"reference.mpl"
        script.write_text("\n".join(source)+"\nquit:\n")
        proc = subprocess.run([maple, "-q", str(script)], cwd=ROOT, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    values = {}
    for line in (proc.stdout+"\n"+proc.stderr).splitlines():
        if "Error," in line:
            raise RuntimeError(line)
        if line.startswith("ROW "):
            _, idx, kernel, *numbers = line.split()
            key = unique[int(idx)], kernel
            if key in values or len(numbers) != len(COMPONENTS) or not all(Decimal(x).is_finite() for x in numbers):
                raise ValueError(f"Malformed Maple output: {line}")
            values[key] = dict(zip(COMPONENTS, numbers))
    if len(values) != len(unique)*len(KERNELS):
        raise ValueError(f"Incomplete Maple output ({len(values)} rows): {proc.stderr[-500:]}")
    return {case["id"]: {k: values[dom, k] for k in KERNELS} for case, dom in zip(cases, domains)}


def create_reference(args):
    cases = sweep_cases(args.precision, args.samples, args.seed)
    def point(p):
        return [typed(v, args.precision) for v in p]

    for path in args.input:
        record = json.loads(path.read_text())
        if record.get("precision", args.precision) != args.precision:
            raise ValueError(f"{path}: use the matching precision capture")
        common = dict(query=point(record["q"]), h=typed(record["h"], args.precision))
        for idx, tri in enumerate(record["triangles"]):
            cases.append(dict(id=f"{path.stem}-triangle-{idx}", triangle=[point(v) for v in tri], **common))
        if "polygon_base" in record:
            cases.append(dict(id=f"{path.stem}-polygon", base=record["polygon_base"],
                              loops=[[point(v) for v in record["polygon"]]], **common))
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case names must be distinct")
    low = maple_reference(cases, args.maple, args.digits)
    high = maple_reference(cases, args.maple, args.digits+40)
    # Record the observed precision difference for each component. The Decimal
    # output is in unit-support coordinates. Tiny symbolic cancellation on a
    # zero component remains visible in the absolute error.
    refs = {}
    for case, ks in high.items():
        refs[case] = {}
        for kernel, row in ks.items():
            refs[case][kernel] = {c: [v, str(abs(Decimal(v) - Decimal(low[case][kernel][c])))]
                                  for c, v in row.items()}
    args.output.write_text(json.dumps(dict(precision=args.precision, digits=args.digits+40,
                                          cases=cases, reference=refs), allow_nan=False)+"\n")
    print(f"{len(cases)} geometries, {len(KERNELS)} kernels, {len(cases)*len(KERNELS)} reference rows")


@contextmanager
def load_adapter(path):
    # A candidate may import sibling Warp functions from its own folder.
    path = path.resolve()
    spec = importlib.util.spec_from_file_location(f"{path.parent.name.replace('-', '_')}_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path.pop(0)


def evaluate(path, cases, device):
    import warp as wp

    with load_adapter(path) as mod:
        result = {}
        for shape, fn in (("triangle", "evaluate"), ("loops", "evaluate_polygons")):
            subset = [case for case in cases if shape in case]
            if subset:
                with wp.ScopedTimer(fn, print=False, cuda_filter=wp.TIMING_KERNEL if device.is_cuda else 0) as timer:
                    vals = getattr(mod, fn)(subset, list(KERNELS))
                if device.is_cuda and {str(event.device) for event in timer.timing_results} != {str(device)}:
                    raise ValueError(f"{fn} must launch its Warp kernels on {device}")
                if set(vals) != {(c["id"], k) for c in subset for k in KERNELS}:
                    raise ValueError(f"Incomplete {shape} candidate output in {path}")
                result.update(vals)
        return result


WIDTH = {"occupancy": 1, "affine": 4, "laplacian": 1}


def signature(data):
    inputs = [data["precision"], KERNELS, data["cases"]]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def measure(args):
    data = json.loads(args.reference.read_text())
    precision = data["precision"]
    os.environ["warpSPHCore_PRECISION"] = precision
    from warpSPHCore.wp_type_config import scalar_t

    if scalar_t.__name__ != precision:
        raise ValueError(f"Core configured for {scalar_t}, expected {precision}")
    import warp as wp

    device = wp.get_device(args.device)
    with wp.ScopedDevice(device):
        observed = evaluate(args.adapter, data["cases"], device)
    values = {}
    for (case, kernel), row in observed.items():
        if len(row) != WIDTH[args.family]:
            raise ValueError(f"Wrong {args.family} component count for {case}, {kernel}")
        # Strings retain nonfinite results without nonstandard JSON tokens.
        values.setdefault(case, {})[kernel] = [repr(float(x)) for x in row]
    record = dict(family=args.family, device=str(device), inputs=signature(data), values=values)
    args.output.write_text(json.dumps(record, allow_nan=False) + "\n")


def compare(args):
    data = json.loads(args.reference.read_text())
    precision = data["precision"]
    runs = {}
    devices = set()
    for family in WIDTH:
        path = getattr(args, family)
        if path is None:
            continue
        record = json.loads(path.read_text())
        if record["inputs"] != signature(data) or record["family"] != family:
            raise ValueError(f"Input corpus or term family mismatch for {path}")
        devices.add(record.get("device", "cpu"))  # Earlier measurements were CPU-only.
        runs[family] = record["values"]
    if len(devices) > 1:
        raise ValueError(f"Cannot assemble measurements across devices: {sorted(devices)}")
    if not runs:
        raise ValueError("Supply at least one measurement")

    device, = devices
    counts = {}
    worst = {}
    minimum = Decimal(2) ** (-149 if precision == "float32" else -1074)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["case", "kernel", "term", "observed_unit", "maple_unit", "maple_delta",
                         "abs_error_unit", "relative_error", "classification", "geometry", "device", "precision"])
        for case in data["cases"]:
            label = case["id"]
            geometry = "triangle" if "triangle" in case else "polygon"
            h_squared = Decimal.from_float(case["h"]) ** 2
            for kernel in KERNELS:
                reference = data["reference"][label][kernel]
                expected = {term: tuple(map(Decimal, numbers)) for term, numbers in reference.items()}
                obs = {}
                if "occupancy" in runs:
                    mass, = runs["occupancy"][label][kernel]
                    obs["mass"] = Decimal.from_float(float(mass))
                if "laplacian" in runs:
                    lap, = runs["laplacian"][label][kernel]
                    obs["L"] = Decimal.from_float(float(lap)) * h_squared
                if "affine" in runs:
                    # In 2D the off-diagonals equal the same direct K1 moment.
                    expected["Bxy"] = expected["Byx"] = expected["Cyx"] = expected["Cxy"]
                    matrix = runs["affine"][label][kernel]
                    for axes, element in zip(("xx", "xy", "yx", "yy"), matrix, strict=True):
                        value = float(element)
                        obs["B" + axes] = Decimal.from_float(value)
                        if "mass" in obs:
                            if axes in ("xx", "yy"):
                                value = typed(value + float(obs["mass"]), precision)
                            obs["C" + axes] = Decimal.from_float(value)
                for term, value in obs.items():
                    target, delta = expected[term]
                    error = abs(value - target)
                    relative = None
                    if target and abs(target) > 10 * delta:
                        relative = error / abs(target)
                    status = "measured" if relative is not None else "zero-or-unresolved"
                    unit = h_squared if term == "L" else 1
                    if relative is not None and abs(target) <= minimum * unit / 2:
                        status = "rounds-to-zero" if value == 0 else "spurious-nonzero"
                    if not value.is_finite():
                        status = "nonfinite"
                    elif term == "mass" and not 0 <= value <= 1:
                        status = "out-of-range"
                    counts[status] = counts.get(status, 0) + 1
                    writer.writerow([label, kernel, term, value, target, delta, error, relative, status,
                                     geometry, device, precision])
                    for metric, number in (("abs", error), ("rel", relative)):
                        if number is None or not number.is_finite() or status == "rounds-to-zero":
                            continue
                        key = term, metric
                        if key not in worst or number > worst[key][0]:
                            worst[key] = number, label, kernel
    print(counts)
    for (term, metric), (error, label, kernel) in sorted(worst.items()):
        print(f"{term} max {metric} {error:.5E} on {label}, {kernel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference")
    ref.add_argument("--precision", choices=("float32", "float64"), required=True)
    ref.add_argument("--seed", type=int, default=1729)
    ref.add_argument("--samples", type=int, default=8, help="additional seeded oblique triangles")
    ref.add_argument("--digits", type=int, default=180, help="lower Maple working precision")
    ref.add_argument("--maple", default=os.getenv("MAPLE_BIN", "maple"))
    ref.add_argument("--input", type=Path, action="append", default=[], help="additional typed case capture")
    ref.add_argument("--output", type=Path, required=True)
    measured = commands.add_parser("measure", help="run one adapter in an isolated Core process")
    measured.add_argument("--reference", type=Path, required=True)
    measured.add_argument("--device", default="cpu", help="Warp device used by the adapter, e.g. cuda:0")
    measured.add_argument("--family", choices=WIDTH, required=True)
    measured.add_argument("--adapter", type=Path, required=True)
    measured.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("compare")
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    for name in ("occupancy", "affine", "laplacian"):
        run.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 55
        if args.command == "reference":
            if args.samples<0 or args.digits<60:
                parser.error("Use nonnegative sample count and at least 60 reference digits")
            create_reference(args)
        elif args.command == "measure":
            measure(args)
        else:
            compare(args)


if __name__ == "__main__":
    main()
