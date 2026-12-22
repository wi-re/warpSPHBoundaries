"""Reconstruct the two most concentrated midpoint loads for Maple 106."""

import argparse
import json
from pathlib import Path

import h5py

from export_crk_reflection import exact
from report_crk_live import accepted_frames, measure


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
            # dx/dt = v. CompSPH finalization copies the last RHS support.
            half_dt = (t - times[step - 1]) / 2
            x = f["positions"][before][:, 0].tolist()
            v = f["velocities"][before][:, 0].tolist()
            h = f["supports"][after][...].tolist()
            data = f["frameData"][after]
            a = data["meanWallAcceleration"][...].tolist()
            reaction = side * float(data["lastStageReaction"][index])
            if reaction <= 0:
                raise ValueError("Unresolved face reaction")
            rows = [[exact(y + half_dt * u), exact(radius), exact(m), exact(acc), exact(reaction)]
                    for y, u, radius, m, acc in zip(x, v, h, mass, a, strict=True)]
            events.append([side, exact(side * face), exact(side * edge), rows])
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Dense reflected shock run folder")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.folder), separators=(",", ":")) + "\n")
