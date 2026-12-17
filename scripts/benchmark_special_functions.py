"""CUDA throughput of the special-function library at Core precision.

Each function runs on a seeded random workload over its declared chart.
The batch sizes form a scaling sweep; the largest batches are the
throughput reference and the small ones measure latency. Gauss 2F1 runs
per region of the real axis inside its declared box |a|,|b|,|c| <= 2 and
on the former straight-edge tensile parameters. Accuracy is qualified by
tests/test_carlson_library.py and tests/test_hypergeometric_library.py,
not here.
"""

import argparse
from datetime import date
import math
from pathlib import Path
import random

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.elliptic import (
    carlson_rc_roots, carlson_rf_rd, carlson_rj_cap, carlson_rj_cylinder, legendre_fe,
)
from warpSPHBoundaries.fluxbridge.math.hypergeometric import hyp2f1

from driver_support import ROOT, time_evaluations, typed


@wp.kernel(enable_backward=False)
def carlson_pair(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    rf, rd = carlson_rf_rd(chart[i, 0], chart[i, 1])
    out[i, 0] = rf
    out[i, 1] = rd


@wp.kernel(enable_backward=False)
def legendre_pair(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    f, e = legendre_fe(chart[i, 2], chart[i, 0], chart[i, 1])
    out[i, 0] = f
    out[i, 1] = e


@wp.kernel(enable_backward=False)
def rj_cylinder(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rj_cylinder(chart[i, 0], chart[i, 1])


@wp.kernel(enable_backward=False)
def rj_cap(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rj_cap(chart[i, 2], chart[i, 1], chart[i, 0])


@wp.kernel(enable_backward=False)
def rc_roots(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = carlson_rc_roots(chart[i, 0], chart[i, 1])


@wp.kernel(enable_backward=False)
def gauss(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = hyp2f1(chart[i, 0], chart[i, 1], chart[i, 2], chart[i, 3])


# Argument samplers for the 2F1 regions of the real axis.
_GAUSS_REGIONS = {
    "local": lambda rng, bits: rng.uniform(-.5, .5),
    "negative": lambda rng, bits: rng.uniform(-1, -.5),
    "far": lambda rng, bits: -2.0**rng.uniform(0, 20),
    "middle": lambda rng, bits: rng.uniform(.5, .875),
    "near_one": lambda rng, bits: 1 - 2.0**-rng.uniform(3, bits),
}


def gauss_box(count, precision, region, seed):
    """Parameters uniform in [-2, 2] and z from one region."""
    rng = random.Random(seed)
    bits = 24 if precision == "float32" else 53
    sample = _GAUSS_REGIONS[region]
    return [tuple(typed(v, precision) for v in (rng.uniform(-2, 2), rng.uniform(-2, 2),
                                                 rng.uniform(-2, 2), sample(rng, bits)))
            for _ in range(count)]


def gauss_former_wall(count, precision, seed):
    """Alternate the two former wall families as a standalone regression workload."""
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        if i % 2:
            a = 41 + rng.randrange(2)
            rows.append((a - 41.5, a, 42.5, rng.uniform(0, 225/289)))
        else:
            rows.append((.5, 42 - rng.randrange(22), 42.5, rng.uniform(0, .875)))
    return [tuple(typed(v, precision) for v in row) for row in rows]


def ordered_unit(count, precision, seed):
    """Rows of three sorted uniform values in (0, 1]."""
    rng = random.Random(seed)
    return [sorted(typed(1 - rng.random(), precision) for _ in range(3)) for _ in range(count)]


def workloads(count, precision):
    """(label, row builder, kernel, width); rows are built one workload at a time."""
    def first():
        return [(x, y, typed(math.sqrt(1 - x), precision)) for x, y, _ in ordered_unit(count, precision, 1)]
    return (
        ("carlson_pair", first, carlson_pair, 2),
        ("legendre_pair", first, legendre_pair, 2),
        ("rj_cylinder", lambda: [(q, r, 0.) for q, _, r in ordered_unit(count, precision, 2)], rj_cylinder, 1),
        ("rj_cap", lambda: [(p, y, x) for x, p, y in ordered_unit(count, precision, 3)], rj_cap, 1),
        ("rc_roots", lambda: [(a, b, 0.) for a, b, _ in ordered_unit(count, precision, 4)], rc_roots, 1),
        *((f"hyp2f1_{region}", lambda region=region, seed=5+i: gauss_box(count, precision, region, seed), gauss, 1)
          for i, region in enumerate(_GAUSS_REGIONS)),
        ("hyp2f1_former_wall", lambda: gauss_former_wall(count, precision, 10), gauss, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2**n for n in range(14, 24)])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--only", help="Run only workloads whose label starts with this prefix")
    args = parser.parse_args()
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    device = wp.get_device(args.device)
    folder = args.output or ROOT / "results" / f"special-functions-{date.today():%Y%m%d}" / precision
    for label, build, kernel, width in workloads(max(args.sizes), precision):
        if args.only and not label.startswith(args.only):
            continue
        out = folder / label
        out.mkdir(parents=True, exist_ok=True)
        chart = wp.array(build(), dtype=scalar_t, device=device)
        time_evaluations(chart, device, args.sizes, args.repeats, out, ((label, kernel, width),))


if __name__ == "__main__":
    main()
