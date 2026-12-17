"""Carlson and Legendre library functions against Maple (dimensionless).

Every input is an exact binary value at Core precision. Maple evaluates the
Legendre identities in maple/carlson_reference.mpl and
maple/carlson_third_reference.mpl on the same rationals. The error ceilings
are recorded in docs/derivations/carlson-qualification.md. Singular inputs
must return infinity.
"""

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

from warpSPHBoundaries.fluxbridge.math.elliptic import (
    carlson_rc_roots, carlson_rf_rd, carlson_rj_cap, carlson_rj_cylinder, legendre_fe,
)

pytestmark = pytest.mark.xdist_group("carlson_reference")

_ROOT = Path(__file__).resolve().parents[1]
_SINGLE = scalar_t == wp.float32
_U = 2.0**-24 if _SINGLE else 2.0**-53
# Duplication caps of math/elliptic.py: R_F/R_D and R_J.
_N = 14 if _SINGLE else 22
_NJ = 36 if _SINGLE else 48
# Sampled acceptance ceilings in units of u (carlson-qualification.md).
_BOUND = {
    "RF": 3*_N + 7, "RD": 10*_N + 17, "F": 3*_N + 8, "E": 30*_N + 59,
    "cylinder": 10*_NJ + 40, "cap": 10*_NJ + 40, "rc": 15,
}
_LARGEST = float.fromhex("0x1.fffffep+127" if _SINGLE else "0x1.fffffffffffffp+1023")
_TOP_EXP = 128 if _SINGLE else 1024
_MIN_SUBNORMAL = 2.0**(-149 if _SINGLE else -1074)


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
    return struct.unpack("f", struct.pack("I", bits + direction))[0]


def _levels():
    powers = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 126]
    powers += [140, 149] if _SINGLE else [192, 320, 512, 768, 1022, 1060, 1074]
    return sorted(2.0**-k for k in powers)


def _spread_threshold():
    return 2.0**(-5 if _SINGLE else -10)


def _digits(values):
    # Resolve the smallest positive coordinate and every complement 1-v.
    scales = [v for v in values if v > 0] + [1 - v for v in values if 0 < v < 1]
    return 45 - math.floor(math.log10(min([1.0, *scales])))


def _first_second_inputs():
    """(x, y, sine) with 0 <= x <= y <= 1 and sine the rounded sqrt(1-x)."""
    linear = [i/16 for i in range(17)]
    cases = [(x, y) for j, y in enumerate(linear) for x in linear[:j+1]]
    for y in (_next(0.5, -1), _next(0.5, 1), _next(1.0, -1)):
        cases += [(0.0, y), (y/2, y), (y, y)]
    levels = _levels()
    cases += [(x, y) for j, y in enumerate(levels) for x in [0.0, *levels[:j+1]]]
    rng = random.Random(104729)
    for _ in range(256):
        x, y = sorted(_typed(1 - rng.random()) for _ in range(2))
        cases.append((x, y))
    # Spreads near the duplication stopping threshold, where the tail
    # carries the whole value and its truncation is largest.
    threshold = _spread_threshold()
    for spread in (threshold*f for f in (0.99, 0.75, 0.5, 1.01, 1.5, 3.0)):
        cases += [(1 - spread, 1 - spread), (1 - spread, 1.0), (1 - spread/2, 1.0)]
    edge = 1 - threshold
    for x in (_next(edge, -1), edge, _next(edge, 1)):
        cases += [(x, x), (x, 1.0)]
    rows = [(_typed(x), _typed(y)) for x, y in cases]
    rows = [(x, y, _typed(math.sqrt(1 - x))) for x, y in rows]
    # These sines all have complementary arguments that round to one.
    rows += [(1.0, 1.0, sine) for sine in (0.0, _MIN_SUBNORMAL, 2.0**(-20 if _SINGLE else -40))]
    return list(dict.fromkeys(rows))


def _third_inputs(kind):
    """Cylinder (q, r, 0), cap (P, Y, X) and circular (a, b, 0) charts."""
    linear = [_typed(i/16) for i in range(17)]
    levels = _levels()
    cases = []
    if kind == "cylinder":
        for axis in (linear, levels):
            cases += [(q, r, 0.0) for q in [0.0, *axis] for r in axis]
        small = 2.0**(-26 if _SINGLE else -55)
        for q in levels:
            cases += [(q, small, 0.0), (q, _next(small, -1), 0.0), (q, _next(small, 1), 0.0)]
            cases += [(_next(1.0, -1), q, 0.0), (q, 0.0, 0.0)]
            cases += [(q, r, 0.0) for r in (_next(0.5, -1), _next(0.5, 1), _next(1.0, -1))]
    elif kind == "cap":
        for fraction in (0.0, 0.125, 0.5, 0.875, 1.0):
            for axis in (linear, levels):
                cases += [(p, y, _typed(fraction*p)) for j, y in enumerate(axis) for p in axis[:j+1]]
        cases.append((_next(1.0, -1), 1.0, _next(1.0, -1)))
        # For X=P and Y=1 the exact spread after the first duplication is
        # (1-sqrt(X))/2. The tuples sent to Maple have order (P, Y, X).
        threshold = _spread_threshold()
        for factor in (0.99, 0.75, 0.5, 1.01, 1.5, 3.0):
            spread = threshold*factor
            cases += [(_typed(1 - spread/2), 1.0, _typed(1 - spread)),
                      (1.0, 1.0, _typed(1 - spread))]
        edge = (1 - 2*threshold)**2
        for x in (_next(edge, -1), edge, _next(edge, 1)):
            cases.append((x, 1.0, x))
        # The adjacent inputs can round to the same duplicated arguments.
        for factor in (0.99, 1.01):
            x = _typed((1 - 2*threshold*factor)**2)
            cases.append((x, 1.0, x))
        # P and Y of order reciprocal max put finite and overflowing R_J
        # beside one another. Y=1 keeps the same P in the finite regime.
        for factor in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0):
            p = factor*2.0**(-_TOP_EXP)
            for pole in (_next(p, -1), p, _next(p, 1)):
                cases += [(pole, y, x) for y in (pole, 1.0) for x in (0.0, pole)]
    else:
        for axis in (linear, levels):
            cases += [(a, b, 0.0) for j, b in enumerate(axis) for a in [0.0, *axis[:j+1]]]
        for b in levels[:-1]:
            cases += [(b, _next(b, 1), 0.0), (_next(b, -1), b, 0.0)]
        # The full root chart has no upper bound of one. Near max the
        # result is subnormal. Near reciprocal max it can overflow.
        for b in (2.0**(_TOP_EXP - 2), 2.0**(_TOP_EXP - 1), _LARGEST,
                  *(factor*2.0**(-_TOP_EXP) for factor in (0.5, 1.0, 1.5, 2.0))):
            for root in (_next(b, -1), b):
                cases += [(a, root, 0.0) for a in (0.0, _typed(root/2), _next(root, -1), root)]
    rng = random.Random(7919)
    for _ in range(256):
        values = sorted(_typed(1 - rng.random()) for _ in range(3))
        if kind == "cylinder":
            cases.append((values[0], values[2], 0.0))
        elif kind == "cap":
            x, p, y = values
            cases.append((p, y, x))
        else:
            cases.append((values[0], values[1], 0.0))
    return list(dict.fromkeys(cases))


# Maple's elliptic functions can return a zero imaginary part of the working
# size; accept it only below the working precision and print the real part.
_REAL = """realValue := proc(v) local w; w := evalf(v);
    if w = infinity then return "Infinity" end if;
    if abs(Im(w)) > 10^(-Digits+12)*abs(Re(w)) then error "complex reference %1", w end if;
    sprintf("%.40e", Re(w)) end proc:"""


@pytest.fixture(scope="module")
def references(maple):
    mp.mp.dps = 60
    inputs = {"first": _first_second_inputs(), **{k: _third_inputs(k) for k in ("cylinder", "cap", "rc")}}
    assert all(0 <= x <= y <= 1 and 0 <= sine <= 1 for x, y, sine in inputs["first"])
    assert all(0 <= q <= 1 and 0 <= r <= 1 for q, r, _ in inputs["cylinder"])
    assert all(0 <= x <= p <= y <= 1 for p, y, x in inputs["cap"])
    assert all(0 <= a <= b <= _LARGEST for a, b, _ in inputs["rc"])
    assert all(v == _typed(v) for points in inputs.values() for point in points for v in point)
    sources = {}
    lines = ['read "maple/carlson_reference.mpl":', _REAL]
    for x, y, sine in inputs["first"]:
        args = ",".join(str(Fraction(v)) for v in (x, y, sine))
        lines.append(f"Digits:={_digits((x, y))}: v:=CarlsonEndpoint({args}): "
                     'printf("ROW %s\\n",StringTools:-Join(map(realValue,v)," ")):')
    sources["first"] = "\n".join(lines)
    calls = {"cylinder": "CylinderRJ({0},{1})", "cap": "CapRJ({0},{1},{2})", "rc": "RootRC({0},{1})"}
    for kind in ("cylinder", "cap", "rc"):
        lines = ['read "maple/carlson_third_reference.mpl":', _REAL]
        for point in inputs[kind]:
            used = point if kind == "cap" else point[:2]
            if kind == "rc" and 0 < point[0] < point[1]:
                a, b = used
                used = (*used, (b - a)/b)
            call = calls[kind].format(*(str(Fraction(v)) for v in point))
            lines.append(f'Digits:={_digits(used)}: printf("ROW %s\\n",realValue({call})):')
        sources[kind] = "\n".join(lines)

    def session(kind):
        return subprocess.run([maple, "-q"], input=sources[kind] + "\nquit:\n", stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, cwd=_ROOT, text=True, timeout=3600, check=True).stdout

    # Run the four Maple sessions concurrently.
    with ThreadPoolExecutor(len(sources)) as pool:
        outputs = dict(zip(sources, pool.map(session, sources)))
    values = {}
    for kind, out in outputs.items():
        assert "Error," not in out, out[-2000:]
        rows = [line.split()[1:] for line in out.splitlines() if line.startswith("ROW")]
        assert len(rows) == len(inputs[kind]), out[-2000:]
        values[kind] = [[mp.inf if v == "Infinity" else mp.mpf(v) for v in row] for row in rows]
    return inputs, values


@wp.kernel(enable_backward=False)
def _first_second(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    rf, rd = carlson_rf_rd(chart[i, 0], chart[i, 1])
    f, e = legendre_fe(chart[i, 2], chart[i, 0], chart[i, 1])
    out[i, 0] = rf
    out[i, 1] = rd
    out[i, 2] = f
    out[i, 3] = e


@wp.kernel(enable_backward=False)
def _third(kind: int, chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    if kind == 0:
        out[i, 0] = carlson_rj_cylinder(chart[i, 0], chart[i, 1])
    elif kind == 1:
        out[i, 0] = carlson_rj_cap(chart[i, 2], chart[i, 1], chart[i, 0])
    else:
        out[i, 0] = carlson_rc_roots(chart[i, 0], chart[i, 1])


def _device(name):
    if name.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA is unavailable")
    return wp.get_device(name)


def _compare(names, points, actual, expected):
    """Check every output and report the largest finite error in units of u."""
    worst = {name: 0.0 for name in names}
    finite = 0
    singular = 0
    overflowed = 0
    overflow = (mp.mpf(_LARGEST) + mp.ldexp(1, _TOP_EXP))/2
    for point, got_row, want_row in zip(points, actual, expected, strict=True):
        for name, got, want in zip(names, got_row, want_row, strict=True):
            if want == mp.inf:
                assert got == math.inf, (name, point, got, want)
                singular += 1
                continue
            if want >= overflow:
                assert got == math.inf, (name, point, got, want)
                overflowed += 1
                continue
            assert math.isfinite(got), (name, point, got, want)
            if want == 0:
                assert got == 0, (name, point, got)
                continue
            error = abs(mp.mpf(got) - want)/abs(want)
            assert error <= _BOUND[name]*_U, (name, point, got, want, f"{float(error/_U):.1f} u")
            worst[name] = max(worst[name], float(error/_U))
            finite += 1
    print(f"{len(points)} rows, {finite} positive finite outputs, {singular} singular, {overflowed} overflowed")
    return worst, finite


@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"], ids=["cpu", "cuda"])
def test_first_second_kind(references, device_name):
    """R_F(x,y,1), R_D(x,y,1), F and E on the ordered unit chart."""
    device = _device(device_name)
    inputs, values = references
    points = inputs["first"]
    chart = wp.array(points, dtype=scalar_t, device=device)
    out = wp.empty((len(points), 4), dtype=scalar_t, device=device)
    wp.launch(_first_second, len(points), inputs=[chart], outputs=[out], device=device)
    worst, finite = _compare(("RF", "RD", "F", "E"), points, out.numpy().tolist(), values["first"])
    print({k: f"{v:.2f} u (bound {_BOUND[k]} u)" for k, v in worst.items()})
    assert finite > 3*len(points)


@pytest.mark.parametrize("kind", ["cylinder", "cap", "rc"])
@pytest.mark.parametrize("device_name", ["cpu", "cuda:0"], ids=["cpu", "cuda"])
def test_third_kind(references, device_name, kind):
    """R_J(0,rq,r,1), R_J(X,Y,1,P) and R_C(a^2,b^2) on their charts."""
    device = _device(device_name)
    inputs, values = references
    points = inputs[kind]
    chart = wp.array(points, dtype=scalar_t, device=device)
    out = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    wp.launch(_third, len(points), inputs=[("cylinder", "cap", "rc").index(kind), chart],
              outputs=[out], device=device)
    worst, finite = _compare((kind,), points, out.numpy().tolist(), values[kind])
    print(f"{kind}: {worst[kind]:.2f} u (bound {_BOUND[kind]} u) on {finite} finite values")
    assert finite > len(points)//2
