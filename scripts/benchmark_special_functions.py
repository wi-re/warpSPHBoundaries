"""CUDA throughput of the special-function library at Core precision.

Each function runs on a seeded random workload over its declared chart.
The batch sizes form a scaling sweep; the largest batches are the
throughput reference and the small ones measure latency. Accuracy is
qualified by tests/test_carlson_library.py, not here.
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


def ordered_unit(count, precision, seed):
    """Rows of three sorted uniform values in (0, 1]."""
    rng = random.Random(seed)
    return [sorted(typed(1 - rng.random(), precision) for _ in range(3)) for _ in range(count)]


def workloads(count, precision):
    first = [(x, y, typed(math.sqrt(1 - x), precision)) for x, y, _ in ordered_unit(count, precision, 1)]
    cylinder = [(q, r, 0.) for q, _, r in ordered_unit(count, precision, 2)]
    cap = [(p, y, x) for x, p, y in ordered_unit(count, precision, 3)]
    rc = [(a, b, 0.) for a, b, _ in ordered_unit(count, precision, 4)]
    return (
        ("carlson_pair", first, carlson_pair, 2),
        ("legendre_pair", first, legendre_pair, 2),
        ("rj_cylinder", cylinder, rj_cylinder, 1),
        ("rj_cap", cap, rj_cap, 1),
        ("rc_roots", rc, rc_roots, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2**n for n in range(14, 24)])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    precision = {wp.float32: "float32", wp.float64: "float64"}[scalar_t]
    device = wp.get_device(args.device)
    folder = args.output or ROOT / "results" / f"special-functions-{date.today():%Y%m%d}" / precision
    for label, rows, kernel, width in workloads(max(args.sizes), precision):
        out = folder / label
        out.mkdir(parents=True, exist_ok=True)
        chart = wp.array(rows, dtype=scalar_t, device=device)
        time_evaluations(chart, device, args.sizes, args.repeats, out, ((label, kernel, width),))


if __name__ == "__main__":
    main()
