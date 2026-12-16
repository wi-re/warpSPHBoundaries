"""Compare incomplete rows of local 3D facets with Maple integrals over the complete solid."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/support-local-controls"
from plot_polyhedral_face import KERNELS

SPATIAL = ("occupancy", "Gx", "Gy", "Gz", "mx", "my", "mz",
           *(f"C{a}{b}" for a in "xyz" for b in "xyz"), "L0", "Lx", "Ly", "Lz",
           "Lxx", "Lxy", "Lxz", "Lyy", "Lyz", "Lzz", "trace")

# Only the listed local facets are supplied to Warp. Maple always receives the closed shape.
TET = [(0, 0, 0), (8, 0, 0), (0, 8, 0), (0, 0, 8)]
SKEW = [(0, 0, 0), (8, 2, 0), (0, 8, 2), (2, 0, 8)]
# Outward winding for the three coordinate faces of a positive tetrahedron.
FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2)]


def cases():
    heights = ((-1, "outer-tangent"), (-.25, "outside"), (0, "on"),
               (.25, "inside"), (1, "inner-tangent"))
    for height, loc in heights:
        yield f"face-{loc}", TET, FACES[:1], (2, 2, height)
    for point, loc in (((2, 0, 0), "on"), ((2, .25, .25), "inside"),
                       ((2, -.25, -.25), "outside")):
        yield f"edge-{loc}", TET, [FACES[1], FACES[0]], point
    for point, loc in (((0, 0, 0), "on"), ((.25, .25, .25), "inside"),
                       ((-.25, -.25, -.25), "outside"), ((0, -.25, .25), "along-extension")):
        yield f"vertex-{loc}", TET, FACES, point
    yield "padded-miss", TET, FACES[:1], (-2, 2, 1)
    yield "oblique-vertex", SKEW, FACES[::-1], (0, 0, 0)
    yield "oblique-edge", SKEW, FACES[:2], (2, .5, 0)
    yield "contained-volume", [(0, 0, 0), (16, 0, 0), (0, 16, 0), (0, 0, 16)], [], (3, 3, 3)


def maple_list(values):
    return "[" + ",".join(maple_list(x) if isinstance(x, (tuple, list)) else str(Fraction(x)) for x in values) + "]"


def reference(profile):
    from os import environ
    lines = ['read "maple/moment_reference.mpl":', 'read "maple/polyhedral_reference.mpl":', 'Digits := 80:']
    for case, vertices, _, q in cases():
        shape, point = maple_list(vertices), maple_list(q)
        lines.append(f'partMoments := PolyhedralReference:-TetMatrix({shape},{point},1,"{profile}"):')
        # Full unit support from integration by parts: C=I, L2=2I.
        lines.append('whole := [1,0$6,1,0,0,0,1,0,0,0,1,0$4,2,0,0,2,0,2,6]:')
        for orient, expr in (("solid", "partMoments"), ("cavity", "(whole -~ partMoments)")):
            lines.append(f'for V in {expr} do printf("REF 3 {case} {orient} %.35e\\n",evalf(V)) end do:')
    lines.extend(['printf("PASS local reference\\n"):', 'quit:'])
    source = OUT / f"{profile}.mpl"
    source.write_text("\n".join(lines))
    maple = environ.get("MAPLE") or shutil.which("maple") or Path.home() / "maple2026/bin/maple"
    proc = subprocess.run([maple, "-q", source], cwd=ROOT, text=True, capture_output=True, check=True)
    log = proc.stdout + proc.stderr
    (OUT / f"{profile}.log").write_text(log)
    if "PASS local reference" not in log or "Error," in log:
        raise ValueError(f"Incomplete Maple result for {profile}")


def local_values(profile, vertices, facets, query, device, filled):
    import warp as wp
    from polyhedral.face_traces import oriented_faces_grid, vec3, moment_values
    from warpSPHCore.enumTypes import KernelFunctions
    # Independent triangles also exercise incidence across geometrically shared, non-indexed vertices.
    if filled:
        from polyhedral.tetrahedron import tetrahedron_grid
        entry, indices, index_type = tetrahedron_grid, [[0, 1, 2, 3]], wp.vec4i
    else:
        vertices = np.asarray(vertices)[np.asarray(facets, dtype=int).reshape(-1, 3)].reshape(-1, 3)
        entry, indices, index_type = oriented_faces_grid, np.arange(len(vertices)).reshape(-1, 3), wp.vec3i
    with wp.ScopedDevice(device):
        output = wp.empty(1, dtype=moment_values)
        wp.launch(entry, 1, [wp.array(vertices, dtype=vec3), wp.array(indices, dtype=index_type),
                             wp.array([query], dtype=vec3), KernelFunctions[profile].value, output])
        return output.numpy()[0]


def measure(profiles, device):
    from warpSPHCore.wp_type_config import scalar_t
    rows = []
    for profile in profiles:
        ref = {}
        for line in (OUT / f"{profile}.log").read_text().splitlines():
            if line.startswith("REF 3 "):
                _, _, case, orientation, value = line.split()
                ref.setdefault((case, orientation), []).append(float(value))
        for case, vertices, facets, query in cases():
            # A padded miss provides no information about a distant surrounding body.
            orientations = ("solid",) if case == "padded-miss" else ("solid", "cavity")
            for orientation in orientations:
                oriented = facets if orientation == "solid" else [f[::-1] for f in facets]
                filled = case == "contained-volume" and orientation == "solid"
                values = local_values(profile, vertices, oriented, query, device, filled)
                for label, actual, exact in zip(SPATIAL, values, ref[case, orientation], strict=True):
                    rows.append((profile, case, orientation, len(facets), label, float(actual), exact))
    dest = OUT / f"local-3d-{device.replace(':','-')}-{scalar_t.__name__}.csv"
    peaks = {}
    for p, _, _, _, field, _, exact in rows:
        peaks[p, field] = max(peaks.get((p, field), 0), abs(exact))
    outliers = []
    with dest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel", "case", "orientation", "facet_count", "field", "actual", "maple",
                         "absolute_error", "percent_of_control_peak"))
        for row in rows:
            err = abs(row[-2]-row[-1])
            peak = peaks[row[0], row[4]]
            percent = 100*err/peak if peak else None
            writer.writerow((*row, err, percent if peak else ""))
            if percent is not None and percent > 0.1:
                outliers.append((percent, row[:5]))
    if not all(np.isfinite(r[-2:]).all() for r in rows):
        raise ValueError(f"Nonfinite values in {dest}")
    if outliers:
        raise ValueError(f"{len(outliers)} probes exceed 0.1% of their control peak in {dest}; largest {max(outliers)}")
    print(dest, len(rows), "signed comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference", "measure"))
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.action == "reference":
        for profile in args.kernels:
            reference(profile)
    else:
        measure(args.kernels, args.device)
