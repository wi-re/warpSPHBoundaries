"""Apply independent closed-form Maple controls to the three closed-geometry diagnostics."""
import argparse
import csv
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/closed-moment-controls"
sys.path.insert(0, str(ROOT / "notebooks"))


def planar(profile, device):
    from polygon_fields import evaluate

    origin = np.array([0])
    for shape, vertices in (("triangle", [[0, 0], [0, 3], [-3, 0]]),
                            ("square", [[0, 0], [0, 2], [-2, 2], [-2, 0]])):
        for label, term, component in (("Pxx", 10, 0), ("Pxy", 10, 1), ("Pyy", 10, 2), ("M", 11, 0)):
            value = evaluate(np.array(vertices), origin, origin, profile, term, component, device)
            yield shape, label, value.item()


def disc(profile, device):
    from check_disc_world_moments import world_measurement
    from disc_moments.volume import measurement_kernel
    from warpSPHBoundaries.fluxbridge.discs.volume import LAPLACIAN_XX, LAPLACIAN_YY, LAPLACIAN_TRACE

    chart = wp.array([[0.625, 0.625]], dtype=scalar_t, device=device)
    output = wp.empty((1, 1), dtype=scalar_t, device=device)
    for label, term in (("parallel", LAPLACIAN_XX), ("perpendicular", LAPLACIAN_YY), ("trace", LAPLACIAN_TRACE)):
        wp.launch(measurement_kernel(profile, term), 1, inputs=[chart, output], device=device)
        yield "disc", label, output.numpy().item()

    world = wp.array([[0.625, 0.375, -0.5, 1.0]], dtype=scalar_t, device=device)
    rotated = wp.empty((1, 7), dtype=scalar_t, device=device)
    wp.launch(world_measurement(KernelFunctions[profile].value), 1, [world, rotated], device=device)
    for label, value in zip(("world xx", "world xy", "world yy"), rotated.numpy()[0, :3], strict=True):
        yield "disc", label, float(value)


def cube():
    corners = list(product(range(2), repeat=3))
    points = np.array(corners) * 2 - [2, 0, 0]
    cells = []
    for order in permutations(range(3)):
        corner = [0, 0, 0]
        tet = [0]
        for axis in order:
            corner[axis] = 1
            tet.append(corners.index(tuple(corner)))
        cells.append(tet)

    faces = []
    for axis, side in product(range(3), range(2)):
        a, b, c, d = [i for i, corner in enumerate(corners) if corner[axis] == side]
        for i, j, k in ((a, b, d), (a, d, c)):
            normal = np.cross(points[j]-points[i], points[k]-points[i])
            faces.append([i, j, k] if normal[axis] * (2*side-1) > 0 else [i, k, j])
    return points, cells, faces


def polyhedron(profile, device):
    from polyhedral.face_traces import moment_values, oriented_faces_grid, vec3
    from polyhedral.tetrahedron import tetrahedron_grid

    points, cells, faces = cube()
    labels = (["occupancy"] + [p+str(j) for p in ("G", "m") for j in range(3)]
              + [f"C{j}{k}" for j, k in product(range(3), repeat=2)] + ["L0"]
              + [f"L1_{j}" for j in range(3)] + [f"L2_{j}{k}" for j in range(3) for k in range(j, 3)]
              + ["trace"])
    with wp.ScopedDevice(device):
        vertices = wp.array(points, dtype=vec3)
        query = wp.array([[0, 0, 0]], dtype=vec3)
        output = wp.empty(1, dtype=moment_values)
        for geometry, kernel, connectivity, dtype in (("six tets", tetrahedron_grid, cells, wp.vec4i),
                                                     ("twelve faces", oriented_faces_grid, faces, wp.vec3i)):
            wp.launch(kernel, 1, [vertices, wp.array(connectivity, dtype=dtype), query,
                                  KernelFunctions[profile].value, output])
            for label, value in zip(labels, output.numpy()[0], strict=True):
                yield geometry, label, float(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=("planar", "disc", "polyhedron"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", type=Path, default=OUT / "reference.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    reference = {}
    with args.reference.open() as stream:
        for shape, name, label, exact in csv.reader(stream):
            reference.setdefault((shape, name), {})[label] = float(exact)
    control, evaluate = {"planar": ("quadrant", planar), "disc": ("contact-disc", disc),
                         "polyhedron": ("octant", polyhedron)}[args.geometry]
    precision = scalar_t.__name__
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / f"{args.geometry}-{args.device.replace(':', '-')}-{precision}.csv"
    rows = []
    for (shape, profile), expected in reference.items():
        if shape != control:
            continue
        for geometry, label, value in evaluate(profile, args.device):
            exact = expected[label]
            rows.append((geometry, profile, label, value, exact, abs(value-exact)))
    expected_count = {"planar": 56, "disc": 42, "polyhedron": 378}[args.geometry]
    if len(rows) != expected_count or not all(np.isfinite(row[-1]) for row in rows):
        raise ValueError("Incomplete or nonfinite control output")
    if any(exact != 0 and np.sign(value) != np.sign(exact) for _, _, _, value, exact, _ in rows):
        raise ValueError("A resolved control has the wrong sign")
    with dest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("geometry", "kernel", "component", "measured", "maple", "absolute_error"))
        writer.writerows(rows)
    print(f"{dest}: {len(rows)} comparisons; largest absolute error {max(rows, key=lambda row: row[-1])}")


if __name__ == "__main__":
    main()
