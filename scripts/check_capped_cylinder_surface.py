"""Check and measure scalar finite-cylinder surface requests at unit support."""

import argparse
import csv

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_capped_cylinder_rim import HALF_LENGTH, OFFSETS, POSITIONS, RADIUS
from check_cylinder_axis import KERNELS
from check_straight_moments import ROOT
from cylinder_moments.capped_surface import cap_normal_z, capped_cap, capped_side
from straight_moments.edge_resources import capture


OUT = ROOT / "results/capped-cylinder-surface"
SIDE = ("side-area", "side-normal-x", "side-first-x", "side-first-z")
CAP = ("area", "first-x", "first-z", "W", "xW", "zW")
TERMS = (*SIDE, *("lower-cap-" + term for term in CAP), *("upper-cap-" + term for term in CAP),
         "lower-cap-normal-z", "upper-cap-normal-z")


@wp.kernel(enable_backward=False)
def surface_query(inputs: wp.array2d(dtype=scalar_t), request: int, kernel: int,
                  result: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    radius, distance = inputs[i, 0], inputs[i, 1]
    lower, upper = inputs[i, 2], inputs[i, 3]
    if request < 4:
        value = capped_side(radius, distance, lower, upper, request)
    elif request < 10:
        value = capped_cap(radius, distance, lower, kernel, request - 4)
    elif request < 16:
        value = capped_cap(radius, distance, upper, kernel, request - 10)
    elif request == 16:
        value = cap_normal_z(radius, distance, lower, scalar_t(-1))
    else:
        value = cap_normal_z(radius, distance, upper, scalar_t(1))
    result[i, 0] = value


def controls():
    receipt = (OUT / "maple.log").read_text()
    if "PASS finite-cylinder lateral and end-cap surface controls" not in receipt or "Error," in receipt:
        raise ValueError("Incomplete Maple surface controls")
    return [line.split()[1:] for line in receipt.splitlines() if line.startswith("CONTROL ")]


def verify(device, directory):
    selected = controls()
    worst = {}
    peaks = dict.fromkeys(TERMS, 0.)
    with (directory / "controls.csv").open("w") as stream:
        table = csv.writer(stream)
        table.writerow(("kernel", "term", "case", "radius", "distance", "lower", "upper", "maple", "value"))
        for name in KERNELS:
            cases = [row for row in selected if row[0] == name]
            if len(cases) != 16 or any(len(row) != 6 + len(TERMS) for row in cases):
                raise ValueError(f"Incomplete scalar reference fields for {name}")
            inputs = wp.array([[float(v) for v in row[2:6]] for row in cases], dtype=scalar_t, device=device)
            result = wp.empty((len(cases), 1), dtype=scalar_t, device=device)
            kernel = KernelFunctions[name].value
            values = {}
            for request, term in enumerate(TERMS):
                wp.launch(surface_query, len(cases), inputs=[inputs, request, kernel], outputs=[result], device=device)
                actual = result.list()
                if not np.isfinite(actual).all():
                    raise ValueError(f"Nonfinite {name}/{term} surface")
                values[term] = dict(zip((row[1] for row in cases), actual, strict=True))
                for row, v in zip(cases, actual, strict=True):
                    reference = row[6 + request]
                    table.writerow([name, term, *row[1:6], reference, v])
                    error = abs(v - float(reference))
                    peaks[term] = max(peaks[term], abs(float(reference)))
                    if term not in worst or error > worst[term][0]:
                        worst[term] = (error, name, row[1])
            # The two reflected geometries exchange their independent cap moments.
            for field in CAP:
                a = values["lower-cap-" + field]["mirror"]
                b = values["upper-cap-" + field]["upper-only"]
                assert a == (-b if field in ("first-z", "zW") else b)
            assert values["side-area"]["mirror"] == values["side-area"]["upper-only"]
            assert values["side-first-z"]["mirror"] == -values["side-first-z"]["upper-only"]
            assert values["side-normal-x"]["coaxial"] == 0
            assert values["side-first-x"]["coaxial"] == 0
            assert values["side-first-z"]["symmetric"] == 0
            for case in (row[1] for row in cases):
                assert values["lower-cap-normal-z"][case] == -values["lower-cap-area"][case]
                assert values["upper-cap-normal-z"][case] == values["upper-cap-area"][case]
    tolerance = 5.e-5 if scalar_t == wp.float32 else 2.e-12
    for term, (error, name, control) in worst.items():
        peak = peaks[term]
        if peak == 0. or error > tolerance*peak:
            raise ValueError(f"{term} misses the nonzero Maple surface scale at {name}/{control}: {error}/{peak}")
        print(f"{term:19} maximum absolute error {error:.9g} ({100*error/peak:.3g}% of sampled peak) at {name}/{control}")


def benchmark(device, directory, profiles, only_term=None):
    # Dyadic interacting configurations, with both caps and the side in reach.
    radius, distance, position = np.meshgrid(np.arange(10, 34) / 32, np.arange(1, 41) / 32,
                                             np.arange(-12, 13) / 64, indexing="ij")
    lower, upper = -5/8 - position, 5/8 - position
    side = (distance-radius)**2 < 1
    cap = np.maximum(distance-radius, 0)**2 + np.maximum(lower**2, upper**2) < 1
    mask = side & cap
    pool = np.column_stack((radius[mask], distance[mask], lower[mask], upper[mask]))
    sizes = [4096, 65536, 1048576] if device.is_cuda else [2048, 8192]
    ids = np.random.default_rng(2717).integers(len(pool), size=max(sizes))
    inputs = wp.array(pool[ids], dtype=scalar_t, device=device)
    for name in profiles:
        kernel = KernelFunctions[name].value
        # Upper and lower caps use the same scalar operation at a signed height.
        for request in (*range(len(SIDE)), *range(len(SIDE) + len(CAP), len(TERMS) - 2), len(TERMS)-1):
            label = TERMS[request]
            if only_term is not None and label != only_term:
                continue
            target = directory / name / label
            target.mkdir(parents=True, exist_ok=True)
            time_evaluations(inputs, device, sizes, 3, target,
                             [(label, surface_query, 1)], (request, kernel))


def fields(device, directory):
    distance, position = np.meshgrid(OFFSETS, POSITIONS, indexing="ij")
    points = np.column_stack((np.full(distance.size, RADIUS), distance.ravel(),
                              (-HALF_LENGTH-position).ravel(), (HALF_LENGTH-position).ravel()))
    inputs = wp.array(points, dtype=scalar_t, device=device)
    result = wp.empty((len(points), 1), dtype=scalar_t, device=device)
    for name in KERNELS:
        kernel = KernelFunctions[name].value
        columns = []
        for request in range(len(TERMS)):
            wp.launch(surface_query, len(points), inputs=[inputs, request, kernel], outputs=[result], device=device)
            columns.append(result.numpy().reshape(distance.shape))
        target = directory / name
        target.mkdir(parents=True, exist_ok=True)
        values = np.stack(columns,axis=-1)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name} surface chart")
        np.savez_compressed(target / "field.npz", values=values, terms=TERMS,
                            offsets=OFFSETS, positions=POSITIONS, radius=RADIUS, half_length=HALF_LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bench", nargs="+", choices=KERNELS, default=())
    parser.add_argument("--only-term", choices=(*SIDE, *TERMS[10:16], TERMS[-1]))
    parser.add_argument("--fields", action="store_true", help="capture the shared capped-cylinder meridional chart")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    directory = OUT / str(device).replace(":", "-") / scalar_t.__name__
    directory.mkdir(parents=True, exist_ok=True)
    verify(device, directory)
    if args.fields:
        fields(device, directory)
    if args.bench:
        benchmark(device, directory, args.bench, args.only_term)
        if device.is_cuda:
            capture(surface_query, device, 256, directory)
