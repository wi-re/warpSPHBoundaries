"""Reconstruct reflected midpoint loads and bracket changes in face donors."""

import argparse
import json
import math
from pathlib import Path

import h5py

from export_crk_reflection import exact
from report_crk_live import accepted_frames, measure


def midpoint_rows(archive, before, after, half_dt):
    # dx/dt = v. CompSPH finalization copies the last RHS support.
    x = archive["positions"][before][:, 0].tolist()
    v = archive["velocities"][before][:, 0].tolist()
    h = archive["supports"][after][...].tolist()
    a = archive["frameData"][after]["meanWallAcceleration"][...].tolist()
    return [y + half_dt * u for y, u in zip(x, v, strict=True)], h, a


def export(folder):
    config = json.loads((folder / "resolved.json").read_text())
    spec = config["spec"]
    if (config["case"] != "shockReflection" or spec["params"]["wallRepresentation"] != "reflected"
            or spec["precision"] != "float64" or spec["nx"] != 400 or spec["params"]["wallLayers"] != 16
            or spec["L"] != 2 or spec["scheme"] != "CRKSPH"):
        raise ValueError("Expected the reflected FP64 Mach-two column at registered resolution")
    # The report checks the gas order, mass jump, accepted clock, and midpoint rule.
    measurements = measure(folder)
    edge = spec["L"] / 2
    face = edge - spec["params"]["wallLayers"] * spec["L"] / spec["nx"]
    events = []
    trajectory, = folder.glob("*/trajectory.h5")
    with h5py.File(trajectory) as f:
        frames, mass = accepted_frames(folder, f, spec)
        times = [float(f["times"][k][0]) for k in frames]
        for index, (side, name) in enumerate(((-1, "left"), (1, "right"))):
            _, t = measurements[f"max_{name}_share"]
            step = times.index(t)
            if step == 0:
                raise ValueError("Missing pre-step state at peak load")
            before, after = frames[step - 1], frames[step]
            half_dt = (t - times[step - 1]) / 2
            x, h, a = midpoint_rows(f, before, after, half_dt)
            data = f["frameData"][after]
            reaction = side * float(data["lastStageReaction"][index])
            if reaction <= 0:
                raise ValueError("Unresolved face reaction")
            rows = [[exact(y), exact(radius), exact(m), exact(acc), exact(reaction)]
                    for y, radius, m, acc in zip(x, h, mass, a, strict=True)]
            events.append([side, exact(side * face), exact(side * edge), rows])
    return events


def donor_changes(folder):
    config = json.loads((folder / "resolved.json").read_text())
    case, spec = config["case"], config["spec"]
    params = spec["params"]
    nx, layers, length = spec["nx"], params["wallLayers"], spec["L"]
    if (case not in ("shockReflection", "piston") or params["wallRepresentation"] != "reflected"
            or (nx, layers, length, spec["dim"]) != (400, 16, 2, 1)
            or (spec["scheme"], spec["kernel"], spec["precision"]) != ("CRKSPH", "B7", "float64")
            or spec["particleOrder"] != "input" or config["integrator"]["name"] != "Midpoint"):
        raise ValueError("Expected a registered reflected FP64 midpoint CRKSPH column")
    piston = case == "piston"
    if piston:
        if abs(params["pistonSpeed"]) != 1:
            raise ValueError("Expected the registered push or withdrawal speed")
    else:
        measure(folder)
    face = length / 2 - layers * length / nx
    events = []
    trajectory, = folder.glob("*/trajectory.h5")
    with h5py.File(trajectory) as archive:
        gas_count = len(archive["fluidUIDs"])
        max_gas_count = nx - 2 * layers
        if (not 0 < gas_count <= max_gas_count
                or (not piston or params["pistonSpeed"] > 0) and gas_count != max_gas_count
                or archive.attrs["time"] != 0 or archive.attrs["initialCompletedStep"] != 0):
            raise ValueError("Unexpected initial gas roster or clock")
        uids = list(range(gas_count))
        if (archive["fluidUIDs"][...].tolist() != uids
                or archive["combinedUIDs"][...].tolist() != uids
                or archive["combinedKinds"][...].tolist() != [0] * gas_count):
            raise ValueError("Expected gas rows in registered input order")
        frames, mass = accepted_frames(folder, archive, spec, gas_count=gas_count)
        if len(frames) < 3 or not all(math.isfinite(m) and m > 0 for m in mass):
            raise ValueError("Expected valid masses and at least two reconstructible midpoints")
        times = [float(archive["times"][key][0]) for key in frames]
        if (not all(map(math.isfinite, times)) or times[0] <= 0 or times[-1] < spec["tLimit"]
                or any(t1 <= t0 for t0, t1 in zip(times, times[1:]))):
            raise ValueError("Expected a complete increasing accepted clock")
        previous = {}
        for step, (before, after) in enumerate(zip(frames, frames[1:]), start=2):
            half_dt = (times[step - 1] - times[step - 2]) / 2
            time = times[step - 2] + half_dt
            x, h, a = midpoint_rows(archive, before, after, half_dt)
            data = archive["frameData"][after]
            if data["gasMass"][...].tolist() != mass:
                raise ValueError(f"Changed gas masses in {after}")
            rows = list(zip(x, h, mass, a, strict=True))
            if min(h) <= 0 or not all(map(math.isfinite, (*x, *h, *a))):
                raise ValueError(f"Invalid midpoint fields in {after}")
            left, right = -face, face
            if piston:
                left, right = [(y0 + y1) / 2 for y0, y1 in zip(
                    archive["frameData"][before]["facePositions"][...].tolist(),
                    data["facePositions"][...].tolist(), strict=True)]
                if not all(map(math.isfinite, (left, right))) or not left < right:
                    raise ValueError(f"Invalid midpoint faces in {after}")
            for side, wall, reaction in zip((-1, 1), (left, right),
                                           data["lastStageReaction"][...].tolist(), strict=True):
                load = side * reaction
                if not math.isfinite(load) or load <= 0:
                    raise ValueError(f"Unresolved reaction in {after}")
                donors = {i for i, (y, radius) in enumerate(zip(x, h, strict=True))
                          if 0 <= side * (wall - y) < radius}
                if any(acc * side < 0 and i not in donors for i, acc in enumerate(a)):
                    raise ValueError(f"Load outside reconstructed face donors in {after}")
                sample = (time, left, right, load, rows)
                if side in previous:
                    old_donors, old_sample = previous[side]
                    if old_donors != donors:
                        brackets = [[exact(t), exact(l), exact(r), exact(force),
                                     [list(map(exact, row)) for row in gas]]
                                    for t, l, r, force, gas in (old_sample, sample)]
                        events.append([step - 1, side, *brackets])
                previous[side] = (donors, sample)
    return [case, nx, layers, exact(length), len(frames) - 1, events]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Dense reflected run folder")
    parser.add_argument("output", type=Path)
    parser.add_argument("--donor-changes", action="store_true", help="Export exact midpoint brackets")
    args = parser.parse_args()
    result = donor_changes(args.folder) if args.donor_changes else export(args.folder)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
