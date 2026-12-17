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

Coverage outside the target domain is printed by region.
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


@pytest.fixture(scope="module")
def maple():
    path = os.environ.get("MAPLE_BIN") or which("maple")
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
    # Terminating polynomials whose |z|^m alone overflows while F is
    # representable.
    largest_exponent = 128 if _SINGLE else 1024
    for offset in (-0.5, -0.2, -0.05, 0.05, 0.2):
        for b, c in ((-1.6, 1.75), (0.6, -1.3), (1.9, 0.45)):
            z = -2.0**(largest_exponent/16 + offset)
            add("terminating", -16, b, c, z)
            add("terminating", -16, b, c, -z)
    # Closed forms and quadratic charts.
    for z in (-16.0, -1.0, -0.25, 2.0**-30, 0.25, 0.875, _next(1.0, -1), 1.0):
        for a, b, c in ((0.5, 0.5, 1.0), (-0.5, 0.5, 1.0), (1.0, 1.0, 2.0), (0.5, 1.0, 1.5),
                        (0.5, 0.5, 1.5), (1.0, 1.0, 1.5), (0.75, 1.25, 0.75), (0.75, 1.25, 1.5)):
            add("closed", a, b, c, z)
    # Poles of c and divergence at z = 1.
    for c in (-1.0, -2.0, 0.0):
        add("pole", 0.5, 0.25, c, 0.5)
    add("pole", 1.0, 1.0, 2.0, 1.0)
    add("pole", 1.5, 1.0, 2.0, 1.0)
    # Outside the declared box, finite values must still be accurate.
    for _ in range(600):
        add("outside", *_random_parameters(rng, _BOX, 16), _random_z(rng))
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


@pytest.fixture(scope="module")
def references(maple):
    mp.mp.dps = 60
    rows = _inputs()
    chunks = [rows[i::_SESSIONS] for i in range(_SESSIONS)]

    def session(chunk):
        lines = ['read "maple/hypergeometric_reference.mpl":']
        lines += [f"Gauss2F1Row({','.join(str(Fraction(v)) for v in row[1:])}):" for row in chunk]
        return subprocess.run([maple, "-q"], input="\n".join(lines) + "\nquit:\n", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, cwd=_ROOT, text=True, timeout=3600).stdout

    # Run the Maple sessions concurrently.
    with ThreadPoolExecutor(_SESSIONS) as pool:
        outputs = list(pool.map(session, chunks))
    values = {}
    for chunk, out in zip(chunks, outputs, strict=True):
        assert "Error," not in out, out[-2000:]
        lines = [line for line in out.splitlines() if line.startswith("ROW")]
        assert len(lines) == len(chunk), out[-2000:]
        values.update(zip(chunk, map(_parse, lines)))
    return rows, [values[row] for row in rows]


@wp.kernel(enable_backward=False)
def _evaluate(chart: wp.array2d(dtype=scalar_t), out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    out[i] = hyp2f1(chart[i, 0], chart[i, 1], chart[i, 2], chart[i, 3])


def _device(name):
    if name.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    return wp.get_device(name)


def _region(label, a, b, c, z):
    zone = ("z<-1" if z < -1 else "z<0" if z < 0 else "z<=1/2" if z <= 0.5 else "z<7/8" if z < 0.875
            else "z<1" if z < 1 else "z=1" if z == 1 else "z>1")
    size = max(abs(a), abs(b), abs(c))
    return label, zone, next(f"|p|<={edge}" for edge in (2, 4, 8, 16, math.inf) if size <= edge)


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
    required = 0
    for row, got, (want, condition) in zip(rows, out.numpy().tolist(), values, strict=True):
        label, a, b, c, z = row
        region = _region(*row)
        if label in ("balanced", "quadratic"):
            assert not isinstance(want, str) and _SMALLEST <= abs(want) <= _LARGEST, (row, want)
            assert condition <= _KAPPA*abs(want), (row, want, condition)
        if isinstance(want, str) or abs(want) > _LARGEST:
            assert not math.isfinite(got), (row, got, want)
            coverage[region]["singular"] += 1
            continue
        assert mp.isfinite(condition), (row, want, condition)
        kappa = condition/abs(want) if want else mp.inf
        box = max(abs(a), abs(b), abs(c)) <= _BOX or (label == "terminating" and max(abs(b), abs(c)) <= _BOX)
        inside = box and kappa <= _KAPPA and abs(want) >= _SMALLEST
        if label == "former_wall" or inside:
            required += 1
            assert math.isfinite(got), (row, got, want, float(kappa))
        if not math.isfinite(got):
            coverage[region]["unresolved"] += 1
            continue
        coverage[region]["finite"] += 1
        error = abs(mp.mpf(got) - want)
        assert error <= _K*_U*(abs(want) + condition), (row, got, want, float(kappa))
        if want:
            worst[label] = max(worst[label], float(error/(_U*(abs(want) + condition))))
    print({k: f"{v:.2f} u(1+kappa)" for k, v in sorted(worst.items())})
    for region in sorted(coverage):
        counts = coverage[region]
        if counts["unresolved"] or region[0] == "outside":
            print(region, dict(counts))
    assert required > len(rows)//2
    assert all(worst[label] > 0 for label in ("box", "gap", "small", "former_wall"))
