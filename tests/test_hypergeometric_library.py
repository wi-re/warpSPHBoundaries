"""Real Gauss hypergeometric function against Maple (dimensionless).

Every input is an exact binary value at Core precision. Maple evaluates
hypergeom([a,b],[c],z) on the same rationals together with the absolute
first-order condition sum S = sum |x dF/dx| (maple/hypergeometric_reference.mpl),
so |F| kappa = S.

The tests check sampled accuracy and coverage against the following targets.

* a finite result is within 64 u (|F| + S), i.e. 64 u (1 + kappa) relative,
  for every input, inside or outside the declared domain;
* singular, non-real and out-of-range references give a non-finite result;
* finite values are required for inputs with kappa <= 64 in the target domain
  |a|, |b|, |c| <= 2, and terminating F(-m, b; c; z) with m <= 16 and
  |b|, |c| <= 2 on the whole real axis;
* the former straight-edge parameter families remain required regression cases.

Unresolved results and accuracy failures are reported by region.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import math
import os
from pathlib import Path
import random
from shutil import which
import struct
import subprocess

import mpmath as mp
import pytest
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.hypergeometric import hyp2f1

pytestmark = pytest.mark.xdist_group("gauss_reference")

_ROOT = Path(__file__).resolve().parents[1]
_SINGLE = scalar_t == wp.float32
_BITS = 24 if _SINGLE else 53
_U = 2.0**-_BITS
_LARGEST = float.fromhex("0x1.fffffep+127") if _SINGLE else 1.7976931348623157e308
# Smallest |F| whose finite value is required. Results scaled below the
# normal range may be rejected by the transforms.
_SMALLEST = 2.0**(-126 if _SINGLE else -1022) / _U
# Relative error limit in units of u(1+kappa).
_K = 64
# Declared domain: parameter box and largest relative condition number.
_BOX = 2.0
_KAPPA = 64.0
# Terminating polynomials F(-m,b;c;z) with |b|,|c| <= 2 are declared up to
# this degree on the whole real axis.
_DEGREE = 16
_SESSIONS = 8


def _maple_path():
    return os.environ.get("MAPLE_BIN") or which("maple")


@pytest.fixture(scope="module")
def maple():
    path = _maple_path()
    if path is None:
        pytest.skip("Maple is required for the independent special-function references")
    return path


def _typed(value):
    if not _SINGLE:
        return float(value)
    return struct.unpack("f", struct.pack("f", value))[0]


def _next(value, direction):
    if not _SINGLE:
        return math.nextafter(value, math.inf if direction > 0 else -math.inf)
    bits, = struct.unpack("I", struct.pack("f", value))
    step = direction if value > 0 else -direction
    return struct.unpack("f", struct.pack("I", bits + step))[0]


def _random_z(rng):
    """One argument per real region: z < -1, [-1, 0), [0, 1/2], (1/2, 7/8), [7/8, 1), 1."""
    region = rng.randrange(7)
    if region == 0:
        return -2.0**rng.uniform(0, 20)
    if region == 1:
        return -rng.random()
    if region == 2:
        return 0.5*rng.random()
    if region == 3:
        return rng.uniform(0.5, 0.875)
    if region == 4:
        return 1 - 2.0**-rng.uniform(3, _BITS)
    if region == 5:
        return 1.0
    return rng.uniform(-8, 1)


def _tiny(rng):
    """A small signed parameter with a full mantissa: sums such as 1+b round."""
    return rng.choice((-1, 1))*rng.uniform(1, 2)*2.0**-rng.randrange(4, _BITS)


def _random_parameters(rng, low, high):
    """(a, b, c) with max(|a|, |b|, |c|) uniform in [low, high]."""
    values = [rng.uniform(-1, 1) for _ in range(3)]
    largest = max(abs(v) for v in values)
    scale = rng.uniform(low, high)/largest
    return [v*scale for v in values]


def _inputs():
    """Labelled exact inputs for the declared domain, its transitions and the former wall families."""
    rows = []

    def add(label, a, b, c, z):
        rows.append((label, *(_typed(v) for v in (a, b, c, z))))

    rng = random.Random(104729)
    # Declared box over the whole real axis.
    for _ in range(1200):
        add("box", *_random_parameters(rng, 0, _BOX), _random_z(rng))
    # Terminating polynomials up to degree 16, including z > 1 across the
    # branch cut and large |z|, where the four exact forms differ.
    for _ in range(400):
        m = rng.randrange(0, _DEGREE + 1)
        b, c = rng.uniform(-_BOX, _BOX), rng.uniform(-_BOX, _BOX)
        if rng.randrange(4) == 0:
            # A small b keeps kappa small at large |z|, where the shifted
            # parameters 1-b-m and 1-c-m of the 1/z form must keep b.
            b = _tiny(rng)
        z = rng.choice((rng.uniform(1, 16), -2.0**rng.uniform(0, 12), 2.0**rng.uniform(0, 12), _random_z(rng)))
        add("terminating", -m, b, c, z)
    # Near-integer balance c-a-b at z near one, exact and one ulp away.
    for _ in range(240):
        a, b = rng.uniform(-1, 1), rng.uniform(-1, 1)
        order = rng.randrange(-1, 2)
        c = _typed(a + b + order)
        mode = rng.randrange(4)
        if mode == 1:
            c = _next(c, rng.choice((-1, 1)))
        elif mode == 2:
            c = _typed(c + rng.choice((-1, 1))*2.0**-rng.randrange(4, _BITS - 2))
        z = 1.0 if mode == 3 else 1 - 2.0**-rng.uniform(3, _BITS)
        add("gap", a, b, c, z)
    # One parameter much smaller than the others, where transformed
    # parameters such as c-(c-b) must keep the small value. Both signs of
    # the small parameter, so that it is either numerator after ordering.
    # Parameters up to 4 reach the near-one route for z < -1 after the
    # other charts decline; outside the box only accuracy is required.
    for i in range(320):
        a, b, c = _random_parameters(rng, 1, 2*_BOX)
        b = _tiny(rng)
        z = -2.0**rng.uniform(1, 16) if i % 2 else _random_z(rng)
        add("small", a, b, c, z)
    # For z < -1 the near-one route recovers b from c-(c-b): b a few ulps
    # of c above zero, after the rational and Pfaff charts decline.
    for a in (-3.5, -2.5, -1.03):
        for c in (-2.9, -2.8, 2.2):
            for k in (_BITS - 1, _BITS - 3, _BITS - 8):
                for z in (-24.7, -1619.2, -28896.7):
                    add("small", a, 1.37*2.0**-k, c, z)
    # Pfaff maps equal numerators to zero balance. A small parameter
    # approaches a zero of reciprocal gamma in the paired continuation.
    for k in (19, 21, 22):
        for sign in (-1, 1):
            a = sign*2.0**-k
            for b in (a, 1.5*a):
                add("balanced", a, b, -0.5, -1024.0)
    # Both numerator orders and the immediate neighbours of a former
    # CPU/CUDA disagreement in the quadratic transformation.
    for z in (_next(0.875, -1), 0.875, _next(0.875, 1)):
        add("quadratic", 0.75, 1.0, 1.5, z)
        add("quadratic", 1.0, 0.75, 1.5, z)
    # Straddle the Gauss chart boundaries at representable arguments.
    for a, b, c in ((0.25, 0.75, 1.625), (0.25, 1.125, 0.875),
                    (-1.25, 1.125, 1.375), (-0.8125, -0.3125, -1.375)):
        for boundary in (-1.0, -0.5, 0.5):
            for z in (_next(boundary, -1), boundary, _next(boundary, 1)):
                add("chart_boundary", a, b, c, z)
    # Both sides of the integral-gap overlap, with and without the
    # Euler transform of the negative gap.
    for integer in (-2, -1, 0, 1):
        for offset in (-0.125, 0.125):
            boundary = 1.0 + integer + offset
            for c in (_next(boundary, -1), boundary, _next(boundary, 1)):
                for z in (0.875, _next(1.0, -1)):
                    add("gap_boundary", 0.625, 0.375, c, z)
    # The zero-gap continuation resolves this cancelling short series.
    # Choose z so the rounded w=1-z straddles exp(-EulerGamma).
    center = _typed(0.43854051643311483)
    for side in (-1, 1):
        z = _next(_next(center, side), side)
        add("gap_log_root", -3.0844268798828125, 5.7406768798828125, 2.65625, z)
    # Here the transformed argument rounds to one. Retain exact binary
    # values well beyond the random grid's negative range.
    tail_exponents = (12, _BITS, 2*_BITS, 4*_BITS, 120 if _SINGLE else 1016)
    for a, b, c in ((0.25, 0.75, 1.625), (-1.25, 1.125, 1.375),
                    (-0.25, -0.75, -1.625), (-0.125, 0.1875, -0.5),
                    (2**-10, 2**-11, 1.125), (2**-10, -2**-11, -1.25),
                    (-0.25, 0.75, 1.5)):
        for exponent in tail_exponents:
            add("negative_tail", a, b, c, -2.0**exponent)
    a, b, c, z = -11941605/67108864, -13150131/67108864, 7236277/4194304, -2656891/8192
    for adjacent_z in (_next(z, -1), z, _next(z, 1)):
        add("negative_overlap", a, b, c, adjacent_z)
    # Terminating polynomials whose |z|^m alone overflows while F is
    # representable.
    largest_exponent = 128 if _SINGLE else 1024
    for offset in (-0.5, -0.2, -0.05, 0.05, 0.2):
        for b, c in ((-1.6, 1.75), (0.6, -1.3), (1.9, 0.45)):
            z = -2.0**(largest_exponent/16 + offset)
            add("terminating", -16, b, c, z)
            add("terminating", -16, b, c, -z)
    # F(-1,1;c;1/2)=1-1/(2c) has kappa=64 at c=67/128.
    add("condition_inside", -1, 1, _next(67/128, 1), 0.5)
    add("condition_outside", -1, 1, _next(67/128, -1), 0.5)
    # Closed forms and quadratic charts.
    for z in (-16.0, -1.0, -0.25, 2.0**-30, 0.25, 0.875, _next(1.0, -1), 1.0):
        for a, b, c in ((0.5, 0.5, 1.0), (-0.5, 0.5, 1.0), (1.0, 1.0, 2.0), (0.5, 1.0, 1.5),
                        (0.5, 0.5, 1.5), (1.0, 1.0, 1.5), (0.75, 1.25, 0.75), (0.75, 1.25, 1.5)):
            add("closed", a, b, c, z)
    # Poles of c and divergence at z = 1.
    for c in (-1.0, -2.0, 0.0):
        add("pole", 0.5, 0.25, c, 0.5)
    for c in (-1.0, -2.0):
        for a in (c + 1, c, c - 1):
            for z in (-2.0, 0.5, 1.0, 1.5):
                add("pole_termination", a, 0.5, c, z)
                add("pole_termination", 0.5, a, c, z)
        for adjacent in (_next(c, -1), _next(c, 1)):
            for z in (-2.0, 0.5, _next(1.0, -1)):
                add("near_pole", 0.3125, 0.625, adjacent, z)
    for a, b, c in ((1.0, 1.0, 2.0), (1.5, 1.0, 2.0), (0.625, 0.375, 1.0), (0.5, 0.5, -1.5)):
        add("positive_divergence", a, b, c, 1.0)
    # The sign of the logarithmic or power divergence depends on Gamma
    # factors, including when one or both numerator parameters are negative.
    for a, b, c in ((-0.625, -0.875, -1.5), (-0.75, 0.25, -0.5), (-0.75, 1.0, -0.5),
                    (-0.125, -0.375, -0.5), (-0.25, 0.75, 0.5), (-0.25, 1.0, 0.5)):
        add("signed_divergence", a, b, c, 1.0)
    for c in (_next(-0.5, -1), -0.5, _next(-0.5, 1)):
        add("negative_divergence", 0.5, 0.5, c, 1.0)
    for a, b, c in ((0.25, -1.25, -1.0), (0.25, 0.25, -1.0), (0.25, 0.25, 0.0)):
        add("pole", a, b, c, 1.0)
    for a, b, c in ((0.5, 0.5, 1.0), (-0.5, 0.5, 1.0), (-0.5, 0.125, 0.75)):
        add("nonreal_cut", a, b, c, 1.5)
    for a, b, c in ((-1.5, 0.5, 0.125), (-1.25, 0.25, -0.75), (0.25, 0.5, 1.75)):
        for z in (_next(1.0, -1), 1.0):
            add("near_limit", a, b, c, z)
    if _SINGLE:
        numerator, denominator = 2**-25, 2**-137
    else:
        numerator, denominator = 2**-500, 2**-1040
    add("subnormal_c", -2, numerator, denominator, 0.5)
    add("subnormal_c", -2, numerator, -denominator, _next(1.0, -1))
    add("subnormal_c", -2, -numerator, denominator, _next(1.0, -1))
    add("subnormal_c", -0.75, numerator, denominator, 0.25)
    add("subnormal_c", -2, numerator, 2*denominator, 0.5)
    add("subnormal_c", -0.75, numerator, _next(denominator, 1), 0.25)
    # Outside the declared box, finite values must still be accurate.
    for _ in range(600):
        add("outside", *_random_parameters(rng, _BOX, 16), _random_z(rng))
    for a, b, c, z in ((-9.586955153508494, 9.861544047563598, 13.613051885368987, 0.35564465317602584),
                       (3.0945563316345215, 0.34620901942253113, 4.860626220703125, 0.5219416618347168)):
        add("outside_transition", a, b, c, z)
    # Former wall parameters exercise larger arguments without running a wall kernel.
    zs = [i/64 for i in range(57)] + [_typed(rng.uniform(0, 0.875)) for _ in range(8)]
    for i in range(22):
        for z in zs:
            add("former_wall", 0.5, 42 - i, 42.5, z)
    zetas = [225/289*i/48 for i in range(49)] + [225/289]
    for a in (41.0, 42.0):
        for zeta in zetas:
            add("former_wall", a - 41.5, a, 42.5, zeta)
    return list(dict.fromkeys(rows))


def _parse(line):
    words = line.split()[1:]
    if len(words) == 1:
        return words[0], None
    return mp.mpf(words[0]), (mp.inf if words[1] == "Infinity" else mp.mpf(words[1]))


def _maple_rows(maple, source, procedure, inputs, parse=_parse):
    lines = [f'read "{source}":']
    lines += [f"{procedure}({','.join(str(Fraction(v)) for v in row)}):" for row in inputs]
    out = subprocess.run([maple, "-q"], input="\n".join(lines) + "\nquit:\n", stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, cwd=_ROOT, text=True, check=True, timeout=3600).stdout
    output = out.splitlines()
    errors = [output[i:i+2] for i, line in enumerate(output) if "Error," in line]
    assert not errors, errors[:8]
    rows = [line for line in output if line.startswith("ROW")]
    assert len(rows) == len(inputs), out[-2000:]
    return list(map(parse, rows))


@pytest.fixture(scope="module")
def references(maple):
    mp.mp.dps = 60
    rows = _inputs()
    chunks = [rows[i::_SESSIONS] for i in range(_SESSIONS)]

    def session(chunk):
        return _maple_rows(maple, "maple/hypergeometric_reference.mpl", "Gauss2F1Row", [row[1:] for row in chunk])

    # Run the Maple sessions concurrently.
    with ThreadPoolExecutor(_SESSIONS) as pool:
        outputs = list(pool.map(session, chunks))
    values = {}
    for chunk, results in zip(chunks, outputs, strict=True):
        values.update(zip(chunk, results, strict=True))
    return rows, [values[row] for row in rows]


def _evaluate_gauss(chart: wp.array2d(dtype=scalar_t), out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    out[i] = hyp2f1(chart[i, 0], chart[i, 1], chart[i, 2], chart[i, 3])


_evaluate = wp.kernel(_evaluate_gauss, enable_backward=False)
# The focused test can run after the main test has switched its module
# from CPU to CUDA, so compile its entry point in a separate module.
_evaluate_tiny = wp.kernel(_evaluate_gauss, enable_backward=False, module="unique")


def _device(name):
    if name.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    return wp.get_device(name)


def _region(label, a, b, c, z):
    if z < -1:
        zone = "z<-1"
    elif z < 0:
        zone = "-1<=z<0"
    elif z <= 0.5:
        zone = "0<=z<=1/2"
    elif z < 0.875:
        zone = "1/2<z<7/8"
    elif z < 1:
        zone = "7/8<=z<1"
    elif z == 1:
        zone = "z=1"
    else:
        zone = "z>1"
    size = max(abs(a), abs(b), abs(c))
    return label, zone, next(f"|p|<={edge}" for edge in (2, 4, 8, 16, math.inf) if size <= edge)


def _terminating_in_box(a, b, c):
    return abs(c) <= _BOX and (
        -_DEGREE <= a <= 0 and a.is_integer() and abs(b) <= _BOX
        or -_DEGREE <= b <= 0 and b.is_integer() and abs(a) <= _BOX
    )


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"], ids=["cpu", "cuda"])
def test_hyp2f1(references, device_name):
    """Accuracy of finite values, non-finite singular values and required coverage."""
    device = _device(device_name)
    rows, values = references
    chart = wp.array([row[1:] for row in rows], dtype=scalar_t, device=device)
    out = wp.empty(len(rows), dtype=scalar_t, device=device)
    wp.launch(_evaluate, len(rows), inputs=[chart], outputs=[out], device=device)
    worst = defaultdict(float)
    coverage = defaultdict(Counter)
    failures = defaultdict(list)
    required = 0
    for row, got, (want, condition) in zip(rows, out.numpy().tolist(), values, strict=True):
        label, a, b, c, z = row
        region = _region(*row)
        if label in ("balanced", "quadratic", "negative_overlap", "subnormal_c"):
            assert not isinstance(want, str) and _SMALLEST <= abs(want) <= _LARGEST, (row, want)
            assert condition <= _KAPPA*abs(want), (row, want, condition)
        if label == "negative_divergence":
            assert want == "NegativeDivergence", (row, want)
        if label == "positive_divergence":
            assert want == "PositiveDivergence", (row, want)
        if isinstance(want, str):
            coverage[region][want] += 1
            if want == "NoReference":
                failures["missing Maple value"].append(row)
            elif want in {"Pole", "NonReal"}:
                if not math.isnan(got):
                    failures["pole/non-real reference did not return NaN"].append((row, got, want))
            elif want == "PositiveDivergence":
                if got != math.inf and (label == "positive_divergence" or not math.isnan(got)):
                    failures["positive divergent limit"].append((row, got, want))
            elif want == "NegativeDivergence":
                if got != -math.inf and not math.isnan(got):
                    failures["negative divergent limit"].append((row, got, want))
            else:
                failures["unknown Maple status"].append((row, want))
            continue
        out_of_range = abs(want) > _LARGEST
        if out_of_range:
            coverage[region]["out_of_range"] += 1
            if not math.isfinite(got):
                continue
            failures["finite above largest representable magnitude"].append((row, got, want))
        if not mp.isfinite(condition):
            coverage[region]["missing_condition"] += 1
            failures["missing Maple condition"].append((row, want))
            continue
        kappa = condition/abs(want) if want else mp.inf
        if label == "condition_inside":
            assert kappa < _KAPPA, (row, want, condition)
        if label == "condition_outside":
            assert kappa > _KAPPA, (row, want, condition)
        box = max(abs(a), abs(b), abs(c)) <= _BOX or _terminating_in_box(a, b, c)
        inside = box and kappa <= _KAPPA and _SMALLEST <= abs(want) <= _LARGEST
        needs_value = label == "former_wall" or inside
        if needs_value:
            required += 1
        if not math.isfinite(got):
            if needs_value:
                coverage[region]["required_unresolved"] += 1
                failures["required finite value"].append((row, got, want, float(kappa)))
            else:
                coverage[region]["unresolved"] += 1
            continue
        coverage[region]["finite"] += 1
        error = abs(mp.mpf(got) - want)
        if error > _K*_U*(abs(want) + condition):
            coverage[region]["inaccurate"] += 1
            failures["finite result exceeds accuracy bound"].append((row, got, want, float(kappa)))
        if want:
            worst[label] = max(worst[label], float(error/(_U*(abs(want) + condition))))
    print({k: f"{v:.2f} u(1+kappa)" for k, v in sorted(worst.items())})
    print(f"{required} required of {len(rows)} total")
    for region in sorted(coverage):
        print(region, dict(coverage[region]))
    if failures:
        summary = [f"{kind}: {len(examples)} rows\n" + "\n".join(map(str, examples[:8]))
                   for kind, examples in failures.items()]
        pytest.fail("\n".join(summary), pytrace=False)
    assert required > len(rows)//2
    assert {"box", "gap", "small", "former_wall"} <= worst.keys()


@pytest.fixture(scope="module")
def tiny_numerator_references(maple):
    if _SINGLE:
        positive = [(2.0**-67, 2.0**-110, _next(1.0, -1)), (2.0**-80, 2.0**-140, 1-2.0**-24)]
        negative = [
            (2.0**-67, 2.0**-68, 2.0**-110, -2.0**30), (2.0**-80, 2.0**-81, 2.0**-140, -2.0**24),
            (2.0**-28, 2.0**-29, 2.0**-120, -2.0**24), (2.0**-28, 2.0**-29, 2.0**-140, -2.0**24),
        ]
        exponent = 80
        high_numerator, minimum_c = -2.0**-21, 2.0**-149
    else:
        positive = [(2.0**-527, 2.0**-1000, _next(1.0, -1)), (2.0**-555, 2.0**-1060, 1-2.0**-49)]
        negative = [
            (2.0**-527, 2.0**-528, 2.0**-1000, -2.0**60), (2.0**-555, 2.0**-556, 2.0**-1060, -2.0**50),
            (2.0**-40, 2.0**-41, 2.0**-980, -2.0**60), (2.0**-40, 2.0**-41, 2.0**-1060, -2.0**60),
            (2.0**-58, 2.0**-59, 2.0**-980, -2.0**60), (2.0**-58, 2.0**-59, 2.0**-1060, -2.0**60),
        ]
        exponent = 600
        high_numerator, minimum_c = -2.0**-50, 2.0**-1074
    # The z=1 gamma ratio remains normal after both unscaled products
    # underflow. Maple encloses the neighbouring z<1 references with a
    # harmonic sum.
    small_denominators = [2.0**-exponent, 2.0**(-exponent-1)]
    limit = [(c/4, c/8, c, 1.0) for c in small_denominators]
    below = [(a, b, c, _next(1.0, -1)) for a, b, c, _ in limit]
    # The other end of the same gamma-ratio range, with F near half of
    # the largest finite magnitude and c at the smallest subnormal.
    adjacent = _next(high_numerator, 1)
    limit += [(high_numerator, high_numerator, c, 1.0) for c in (minimum_c, -minimum_c, 2*minimum_c)]
    limit.append((adjacent, adjacent, minimum_c, 1.0))
    source = "maple/hypergeometric_reference.mpl"

    def enclosure(line):
        return tuple(map(mp.mpf, line.split()[1:]))

    with mp.workdps(80):
        bounds = _maple_rows(maple, source, "GaussTinyPositiveRow", positive, parse=enclosure)
        bounds += _maple_rows(maple, source, "GaussTinyDominatedRow", below, parse=enclosure)
        for want, condition in _maple_rows(maple, source, "Gauss2F1Row", limit + negative):
            assert not isinstance(want, str) and mp.isfinite(condition), (want, condition)
            bounds.append((want, want, condition, condition))
    return [(t, t, c, z) for t, c, z in positive] + below + limit + negative, bounds


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"], ids=["cpu", "cuda"])
def test_tiny_numerators_at_chart_limits(tiny_numerator_references, device_name):
    device = _device(device_name)
    rows, bounds = tiny_numerator_references
    chart = wp.array(rows, dtype=scalar_t, device=device)
    out = wp.empty(len(rows), dtype=scalar_t, device=device)
    wp.launch(_evaluate_tiny, len(rows), inputs=[chart], outputs=[out], device=device)
    with mp.workdps(80):
        for row, got, (lo, hi, s_lo, s_hi) in zip(rows, out.numpy().tolist(), bounds, strict=True):
            scale = min(abs(lo), abs(hi))
            assert lo*hi > 0 and _SMALLEST <= scale and max(abs(lo), abs(hi)) <= _LARGEST, (row, lo, hi)
            assert hi-lo < _U*scale, (row, lo, hi)
            assert 0 <= s_lo <= s_hi <= _KAPPA*scale, (row, s_lo, s_hi)
            assert math.isfinite(got), (row, got, lo, hi)
            error = max(abs(mp.mpf(got)-lo), abs(mp.mpf(got)-hi))
            assert error <= _K*_U*(scale+s_lo), (row, got, lo, hi, float(error/(_U*(scale+s_lo))))


if __name__ == "__main__":
    # Standalone arithmetic diagnostic beside the public Gauss tests.
    from warpSPHBoundaries.fluxbridge.math.hypergeometric import _gamma_pair, _reciprocal_gamma

    @wp.kernel(enable_backward=False)
    def _gamma_arithmetic(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        a, residual, order, e = chart[i, 0], chart[i, 1], int(chart[i, 2]), chart[i, 3]
        value, divided = _gamma_pair(a, residual, order, e)
        out[i, 0] = _reciprocal_gamma(a, residual)
        out[i, 1] = value
        out[i, 2] = divided

    def _gamma_inputs():
        # Shifts and residuals exercise the Gamma recurrence at its zeros
        # and the divided difference across the reduced-argument endpoints.
        epsilons = (-0.125, -0.0625, -2.0**(-_BITS-8), 0.0, 2.0**(-_BITS-8), 0.0625, 0.125)
        for integer in range(-16, 17):
            for fraction in (-0.5, -0.4375, -0.125, 0, 0.125, 0.4375):
                a = integer + fraction
                for order in (0, 1, 2, 4, 8, 15):
                    if -16 <= a <= a + order <= 16:
                        for e in epsilons:
                            yield a, 0.0, order, e
        for a in (-16.0, -8.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 4.0, 8.0, 15.0):
            delta = 2.0**(-_BITS-8)*max(1, abs(a))
            for residual in (-delta, delta):
                for order in (0, 1):
                    for e in epsilons:
                        yield a, residual, order, e
        # The reciprocal-gamma derivative is nearly zero at x≈1.461632.
        for a in (-1.0, 0.5, 1.4375, 1.4616321449683623, 1.5625):
            for side in (-1, 1):
                for e in epsilons:
                    yield _next(_typed(a), side), 0.0, 0, e

    def _run_gamma_arithmetic():
        maple = _maple_path()
        if maple is None:
            raise SystemExit("Set MAPLE_BIN to the Maple executable")
        mp.mp.dps = 75
        rows = list(dict.fromkeys(_gamma_inputs()))
        references = _maple_rows(maple, "maple/75_reciprocal_gamma.mpl", "GammaArithmeticRow", rows)
        devices = ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]
        for device in devices:
            chart = wp.array(rows, dtype=scalar_t, device=device)
            out = wp.empty((len(rows), 3), dtype=scalar_t, device=device)
            wp.launch(_gamma_arithmetic, len(rows), inputs=[chart], outputs=[out], device=device)
            worst = {}
            failures = Counter()
            for row, (direct, paired, divided), (value, difference) in zip(
                    rows, out.numpy().tolist(), references, strict=True):
                probes = (
                    ("gamma relative", direct, value, abs(value)),
                    ("paired gamma relative", paired, value, abs(value)),
                    ("divided difference scaled", divided, difference, abs(value)+abs(difference)),
                    ("divided difference relative", divided, difference, abs(difference)),
                )
                for name, got, want, scale in probes:
                    error = abs(mp.mpf(got)-want)
                    units = error/(_U*scale) if scale else (mp.inf if error else 0)
                    if not mp.isfinite(units):
                        failures[name] += 1
                    if name not in worst or units > worst[name][0]:
                        worst[name] = (float(units), row)
            print(f"{device}: {len(rows)} rows")
            for name, (units, row) in worst.items():
                print(f"{name}: {units:.6g} u at {row}, {failures[name]} non-finite errors")

    _run_gamma_arithmetic()
