"""Measure endpoint spacing and phase in the registered CRK trajectory archives.

Replay mode consumes the original export JSON plus Maple 92 CSV and verified Maple 94 log files.
Live mode reads the existing dense accepted-step HDF5 export. It has endpoint
geometries but no saved RHS face count. The output is one CSV row per face/step.
No kernel terms or solver state are recomputed.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def ratio(pair):
    num, den = pair
    return num / den


def geometry(rows, face, normal, target):
    ordered = sorted(((normal * (face - x), h, rho, mass, normal * v)
                      for x, h, rho, mass, v in rows))
    if len(ordered) < 4 or ordered[0][0] <= 0:
        raise ValueError("Expected a contained gas and at least four rows")
    if not all(math.isfinite(v) for row in ordered for v in row):
        raise ValueError("Non-finite particle state")
    nearest = ordered[:4]
    d, support, density, mass, velocity = map(list, zip(*nearest, strict=True))
    gaps = [right - left for left, right in zip(d, d[1:])]
    if min(gaps) <= 0 or min(support + density + mass) <= 0:
        raise ValueError("Invalid gas spacing, support, density or mass")
    geometric_spacing = median(gaps)
    result = dict(
        nearest=d[0], gap01=gaps[0], gap12=gaps[1], gap23=gaps[2],
        gap_median=geometric_spacing, gap_max_over_min=max(gaps) / min(gaps),
        phase_gap01=d[0] / gaps[0], phase_gap_median=d[0] / geometric_spacing,
        support0=support[0], delta_support0=support[0] / target,
        delta_mass_density0=mass[0] / density[0], density0=density[0],
        mass0=mass[0], mass_max_over_min=max(mass) / min(mass),
        outward_velocity0=velocity[0],
        scatter_donors=sum(di < hi for di, hi, *_ in ordered),
    )
    return result, ordered


def replay(path):
    case, precision, raw_faces, frames = json.loads(path.read_text())
    if case not in {"closedBox", "shockReflection"}:
        raise ValueError("Need an archived registered CRK column")
    faces = list(map(ratio, raw_faces))
    properties = {}
    with path.with_name(path.stem + "-92.csv").open() as table:
        for row in csv.DictReader(table):
            if row["branch"] not in {"count", "density"}:
                continue
            key = (int(row["frame"]), int(row["normal"]))
            entry = properties.setdefault(key, {})
            branch = row["branch"]
            values = float(row["time"]), float(row["Hb"]), float(row["nb"]), float(row["mb"])
            if entry.setdefault(branch, values) != values:
                raise ValueError("Inconsistent Maple 92 face observation")
    forces = {}
    with path.with_name(path.stem + "-94.log").open() as table:
        lines = table.read().splitlines()
        if not lines[-1].startswith("PASS simplex bound"):
            raise ValueError("Missing verified Maple 94 footer")
        for row in csv.DictReader(lines[1:-1]):
            if row["branch"] == "count":
                forces[int(row["frame"]), int(row["normal"])] = (
                    float(row["time"]), float(row["peak"]), float(row["max_share"])
                )
    for frame, (time_pair, raw_rows) in enumerate(frames):
        time = ratio(time_pair)
        rows = [[ratio(field) for field in row[1:6]] for row in raw_rows]
        for face, normal in zip(faces, (-1, 1), strict=True):
            result, ordered = geometry(rows, face, normal, target=4.0)
            key = frame, normal
            tc, hb, nb, mb = properties[key]["count"]
            td, hbd, density_number, mbd = properties[key]["density"]
            tf, peak, share = forces[key]
            if (not all(math.isclose(t, time, rel_tol=1e-12) for t in (tc, td, tf))
                    or hb != hbd or mb != mbd):
                raise ValueError("Mismatched Maple face export")
            delta = 1.0 / nb
            result.update(
                Hb=hb, nb=nb, mb=mb, delta_count=delta, delta_face_support=hb / 4,
                delta_face_mass_density=1.0 / density_number,
                phase_count=result["nearest"] / delta,
                face_gather_donors=sum(row[0] < hb for row in ordered),
                force_peak=peak, force_max_share=share,
            )
            yield dict(case=case, precision=precision, frame=frame, time=time,
                       normal=normal, **result)


def live(folder):
    import h5py
    from report_crk_live import accepted_frames

    resolved = json.loads((folder / "resolved.json").read_text())
    spec = resolved["spec"]
    case = resolved["case"]
    if (resolved["integrator"]["name"] != "Midpoint"
            or case not in {"closedBox", "shockReflection"} or spec["scheme"] != "CRKSPH"
            or spec["kernel"] != "B7" or spec["dim"] != 1 or spec["periodic"]
            or spec["params"]["wallRepresentation"] not in ("intervals", "reflected")):
        raise ValueError("Need a registered interval CRK column")
    # The archive supplies the nominal geometry, without per-stage face data.
    wall = spec["L"] * (0.5 - spec["params"]["wallLayers"] / spec["nx"])
    if spec["precision"] == "float32":
        import struct
        wall = struct.unpack("f", struct.pack("f", wall))[0]
    trajectory, = folder.glob("*/trajectory.h5")
    with h5py.File(trajectory) as data:
        frames, mass = accepted_frames(folder, data, spec)
        previous_time = 0.0
        for frame, key in enumerate(frames):
            time = float(data["times"][key][0])
            if not time > previous_time or mass != data["frameData"][key]["gasMass"][...].tolist():
                raise ValueError("Mismatched accepted time or conserved gas mass")
            previous_time = time
            x = data["positions"][key][:, 0].tolist()
            h = data["supports"][key][...].tolist()
            rho = data["densities"][key][...].tolist()
            v = data["velocities"][key][:, 0].tolist()
            rows = tuple(zip(x, h, rho, mass, v, strict=True))
            for normal in (-1, 1):
                result, _ = geometry(rows, normal * wall, normal, spec["n_h"])
                yield dict(case=case, precision=spec["precision"], frame=frame,
                           time=time, normal=normal, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Maple 92 replay basename .json or dense live folder")
    args = parser.parse_args()
    rows = live(args.source) if args.source.is_dir() else replay(args.source)
    first = next(rows)
    output = csv.DictWriter(sys.stdout, fieldnames=list(first))
    output.writeheader()
    output.writerow(first)
    output.writerows(rows)


if __name__ == "__main__":
    main()
