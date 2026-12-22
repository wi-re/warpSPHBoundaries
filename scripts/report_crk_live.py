"""Budget and concentration checks for dense, registered midpoint CRK columns.

Use the solver's probe_crkWallControl.py with --wallRepresentation intervals
and --exportInterval 1e-8. The first saved state follows the first step.
"""
import argparse
import json
import math
import re
from pathlib import Path
import statistics

import h5py


def accepted_frames(folder, f, spec):
    match = re.search(r"^  steps +([0-9,]+) \|", (folder / "run.log").read_text(), re.MULTILINE)
    if not match:
        raise ValueError("No completed step count in run.log")
    steps = int(match.group(1).replace(",", ""))
    frames = sorted(f["times"])
    if not frames or frames != [f"frame_{i:05d}" for i in range(steps)] or set(frames) != set(f["frameData"]):
        raise ValueError("Need one load record per consecutive accepted step")
    mass = f["frameData"][frames[0]]["gasMass"][...].tolist()
    if len(mass) != spec["nx"] - 2 * spec["params"]["wallLayers"]:
        raise ValueError("Unexpected gas count")
    return frames, mass


def measure(folder):
    config = json.loads((folder / "resolved.json").read_text())
    spec = config["spec"]
    if (config["integrator"]["name"] != "Midpoint"
            or spec["params"]["wallRepresentation"] != "intervals"
            or config["case"] not in ("closedBox", "shockReflection")):
        raise ValueError("Requires the registered stationary midpoint interval comparison")
    shock = config["case"] == "shockReflection"
    gamma = spec["params"]["gamma"]
    wall = spec["L"] * (0.5 - spec["params"]["wallLayers"] / spec["nx"])
    if shock and (spec["params"]["mach"], gamma, spec["params"]["shockStart"],
                  spec["params"]["rho0"], spec["params"]["p0"]) != (2, 1.4, 0.2, 1, 1):
        raise ValueError("The plateau band assumes the registered Mach-two initial data")
    trajectory, = folder.glob("*/trajectory.h5")
    samples = []
    with h5py.File(trajectory) as f:
        frames, mass = accepted_frames(folder, f, spec)
        previous_time = 0.0
        for key in frames:
            t = float(f["times"][key][0])
            data = f["frameData"][key]
            left, right = data["lastStageReaction"][...].tolist()
            if data["gasMass"][...].tolist() != mass or not t > previous_time:
                raise ValueError(f"Invalid mass or time in {key}")
            x = f["positions"][key][:, 0].tolist()
            v = f["velocities"][key][:, 0].tolist()
            u = f["internalEnergies"][key][...].tolist()
            rho = f["densities"][key][...].tolist()
            a = data["meanWallAcceleration"][...].tolist()
            if not all(math.isfinite(y) for field in (x, v, u, rho, a, [left, right]) for y in field):
                raise ValueError(f"Non-finite field in {key}")
            if min(rho) <= 0 or min(u) <= 0 or left > 0 or right < 0:
                raise ValueError(f"Nonphysical gas state or wall load in {key}")
            force = [m * acc for m, acc in zip(mass, a, strict=True)]
            # These two patches are disjoint. Gas force points into the column.
            west = [z for z, pos in zip(force, x, strict=True) if pos < 0]
            east = [-z for z, pos in zip(force, x, strict=True) if pos >= 0]
            if min(west + east) < 0:
                raise ValueError(f"Outward row force in {key}")
            scale = max(-left, right)
            if not scale > 0:
                raise ValueError(f"Both reactions vanished in {key}")
            pressure = [(gamma - 1) * r * e for r, e in zip(rho, u, strict=True)]
            energy = math.fsum(m * (e + 0.5 * speed**2) for m, e, speed in zip(mass, u, v, strict=True))
            momentum = math.fsum(m * speed for m, speed in zip(mass, v, strict=True))
            entropy = math.fsum(m * math.log(p / r**gamma) for m, p, r in zip(mass, pressure, rho, strict=True))
            samples.append(dict(t=t, energy=energy, momentum=momentum, entropy=entropy,
                                impulse=(t - previous_time) * (left + right), left=-left, right=right,
                                left_share=max(west, default=0) / -left if left else 0.0,
                                right_share=max(east, default=0) / right if right else 0.0,
                                force_error=max(abs(math.fsum(west) + left), abs(math.fsum(east) - right)) / scale,
                                clearance=wall - max(map(abs, x)), min_rho=min(rho), min_p=min(pressure),
                                min_u=min(u), peak_p=max(pressure), speed=max(map(abs, v))))
            previous_time = t
    first, last = samples[0], samples[-1]
    if last["t"] < spec["tLimit"]:
        raise ValueError("Trajectory did not finish")
    # The archived masses are full precision. Integrate against the saved
    # accepted clock, whose rounding may differ from each solver timestep.
    momentum_change = last["momentum"] - first["momentum"]
    wall_impulse = math.fsum(row["impulse"] for row in samples[1:])
    result = dict(case=config["case"], precision=spec["precision"], frames=len(samples),
                  first=first, last=last, energy_change=(last["energy"] - first["energy"]) / first["energy"],
                  peak_relative_energy_drift=max(abs(s["energy"] / first["energy"] - 1) for s in samples),
                  entropy_change_per_mass_cv=(last["entropy"] - first["entropy"]) / math.fsum(mass),
                  momentum_change=momentum_change, wall_impulse=wall_impulse,
                  momentum_residual=momentum_change + wall_impulse)
    for field in ("left_share", "right_share", "peak_p", "speed", "force_error", "left", "right"):
        row = max(samples, key=lambda s: s[field])
        result["max_" + field] = (row[field], row["t"])
    for field in ("clearance", "min_rho", "min_p", "min_u"):
        result[field] = min(s[field] for s in samples)
    if shock:
        # Mach two with gamma 1.4, x_s(0) = 0.2 and unit unshocked gas.
        travel = math.sqrt(1.4) * last["t"] - (wall - 0.2) / 2
        band = [i for i, pos in enumerate(x) if wall - travel / 2 < pos < wall - 0.03]
        result["plateau"] = {name: statistics.median(field[i] for i in band)
                             for name, field in (("pressure", pressure), ("rho", rho), ("velocity", v))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Run folder holding resolved.json and one trajectory")
    print(json.dumps(measure(parser.parse_args().folder), indent=2, allow_nan=False))
