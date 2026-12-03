"""Check and time the finite-cylinder constant-stress surface tensor."""

import argparse
import csv

import numpy as np
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_capped_cylinder_rim import HALF_LENGTH, OFFSETS, POSITIONS, RADIUS
from check_straight_moments import ROOT
from cylinder_moments.capped_surface import capped_cap_stress, capped_side_stress
from straight_moments.edge_resources import capture


OUT = ROOT / "results/capped-cylinder-stress"
TERMS = ("side-xx", "side-yy", "side-zx", "lower-xz", "lower-zz", "upper-xz", "upper-zz")


@wp.kernel(enable_backward=False)
def stress_side(points: wp.array2d(dtype=scalar_t), output: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    xx, yy, zx = capped_side_stress(points[i, 0], points[i, 1], points[i, 2], points[i, 3])
    output[i, 0] = xx
    output[i, 1] = yy
    output[i, 2] = zx


@wp.kernel(enable_backward=False)
def stress_cap(points: wp.array2d(dtype=scalar_t), index: int, outward: scalar_t,
               output: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    xz, zz = capped_cap_stress(points[i, 0], points[i, 1], points[i, index], outward)
    output[i, 0] = xz
    output[i, 1] = zz


def assembled_tensor(row):
    xx, yy, zx, lower_xz, lower_zz, upper_xz, upper_zz = row
    return np.array([[xx, 0, lower_xz + upper_xz], [0, yy, 0], [zx, 0, lower_zz + upper_zz]])


def shear_torque(tensor):
    # Test all columns with a non-diagonal symmetric Cartesian stress.
    stress = np.array([[2, -1, 3], [-1, 4, 2], [3, 2, -2]])
    return np.cross(tensor.T, stress.T).sum(axis=0)


def evaluate(points, device):
    count = len(points)
    inputs = wp.array(points, dtype=scalar_t, device=device)
    side = wp.empty((count, 3), dtype=scalar_t, device=device)
    lower = wp.empty((count, 2), dtype=scalar_t, device=device)
    upper = wp.empty_like(lower)
    wp.launch(stress_side, count, inputs=[inputs], outputs=[side], device=device)
    wp.launch(stress_cap, count, inputs=[inputs, 2, scalar_t(-1)], outputs=[lower], device=device)
    wp.launch(stress_cap, count, inputs=[inputs, 3, scalar_t(1)], outputs=[upper], device=device)
    return np.column_stack((side.numpy(), lower.numpy(), upper.numpy()))


def verify(device, directory):
    text = (OUT / "maple.log").read_text()
    rows = [line.split()[1:] for line in text.splitlines() if line.startswith("CONTROL ")]
    if ("PASS finite-cylinder constant-stress tensor controls" not in text or "Error," in text
            or len(rows) != 19 or any(len(row) != 5 + len(TERMS) for row in rows)):
        raise ValueError("incomplete Maple stress tensor reference")
    actual = evaluate([[float(v) for v in row[1:5]] for row in rows], device)
    expected = np.array([[float(v) for v in row[5:]] for row in rows])
    if not np.isfinite(actual).all():
        raise ArithmeticError("nonfinite stress tensor")
    with (directory / "controls.csv").open("w") as stream:
        table = csv.writer(stream)
        table.writerow(("kernel", "term", "case", "radius", "distance", "lower", "upper", "maple", "value"))
        for row, values in zip(rows, actual, strict=True):
            for term, ref, value in zip(TERMS, row[5:], values, strict=True):
                table.writerow(("geometry", term, *row[:5], ref, value))

    tol = 5.0e-5 if scalar_t == wp.float32 else 2.0e-12
    error = abs(actual - expected)
    peak = np.max(abs(expected), axis=0)
    for j, term in enumerate(TERMS):
        i = np.argmax(error[:, j])
        rate = error[i, j] / peak[j]
        print(f"{term} maximum absolute error {error[i, j]:.9g} ({100*rate:.6g}% of sampled peak) at {rows[i][0]}")
        if rate > tol:
            raise ArithmeticError(f"{term} misses its physical scale at {rows[i][0]}")

    by_case = {row[0]: assembled_tensor(values) for row, values in zip(rows, actual, strict=True)}
    low, high = by_case["lower-mirror"], by_case["upper-mirror"]
    reflection = np.diag([1, 1, -1])
    np.testing.assert_array_equal(low, reflection @ high @ reflection)
    turn = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    axis = by_case["coaxial"]
    np.testing.assert_allclose(turn @ axis @ turn.T, axis, rtol=0, atol=tol * np.linalg.norm(axis))
    full = by_case["full-surface"]
    full_volume = np.pi * (1 / 8)**2 * (3 / 8)
    np.testing.assert_allclose(full, full_volume * np.eye(3), rtol=0, atol=tol * full_volume)
    np.testing.assert_allclose(shear_torque(full), 0, rtol=0, atol=tol * full_volume)
    torque = np.stack([shear_torque(assembled_tensor(row)) for row in actual])
    target = np.stack([shear_torque(assembled_tensor(row)) for row in expected])
    scale = abs(target).max()
    np.testing.assert_allclose(torque, target, rtol=0, atol=tol * scale)
    print(f"Maximum constant-shear torque residual {abs(torque-target).max():.9g}")


def fields(device, directory):
    distance, position = np.meshgrid(OFFSETS, POSITIONS, indexing="ij")
    points = np.column_stack((np.full(distance.size, RADIUS), distance.ravel(),
                              (-HALF_LENGTH-position).ravel(), (HALF_LENGTH-position).ravel()))
    values = evaluate(points, device).reshape(*distance.shape, len(TERMS))
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite stress tensor field")
    np.savez_compressed(directory / "field.npz", values=values, terms=TERMS,
                        offsets=OFFSETS, positions=POSITIONS, radius=RADIUS, half_length=HALF_LENGTH)


def benchmark(device, directory):
    # Same dyadic, support-interacting population as the surface moment sweep.
    radius, distance, position = np.meshgrid(np.arange(10, 34) / 32, np.arange(1, 41) / 32,
                                             np.arange(-12, 13) / 64, indexing="ij")
    lower, upper = -5 / 8 - position, 5 / 8 - position
    side = (distance-radius)**2 < 1
    caps = np.maximum(distance-radius, 0)**2 + np.maximum(lower**2, upper**2) < 1
    mask = side & caps
    pool = np.column_stack((radius[mask], distance[mask], lower[mask], upper[mask]))
    sizes = [4096, 65536, 1048576] if device.is_cuda else [2048, 8192]
    ids = np.random.default_rng(2717).integers(len(pool), size=1048576)
    points = wp.array(pool[ids[:max(sizes)]], dtype=scalar_t, device=device)
    for label, kernel, width, extra in (
        ("side-stress-tensor", stress_side, 3, ()),
        ("cap-stress-tensor", stress_cap, 2, (3, scalar_t(1))),
    ):
        path = directory / label
        path.mkdir(exist_ok=True)
        time_evaluations(points, device, sizes, 3, path, [(label, kernel, width)], extra)
        if device.is_cuda:
            capture(kernel, device, 256, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bench", action="store_true", help="capture timing and CUDA device resources")
    parser.add_argument("--fields", action="store_true", help="capture the shared meridional field grid")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    directory = OUT / str(device).replace(":", "-") / scalar_t.__name__
    directory.mkdir(parents=True, exist_ok=True)
    if args.fields:
        fields(device, directory)
    else:
        verify(device, directory)
    if args.bench:
        benchmark(device, directory)


if __name__ == "__main__":
    main()
