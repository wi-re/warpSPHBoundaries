"""Budget and concentration checks for registered gas-wall runs.

Use the solver's probe_crkWallControl.py with --wallRepresentation intervals or reflected
and --exportInterval 1e-8 for columns. For 2D Sedov and moving disc runs supply the
folder with contact.csv and resolved.json. Include the initial state.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import statistics
import struct

import h5py
import numpy as np


MESHLESS_INTEGRATORS = {"MFM": "Conserved Lagrangian ssprk", "MFV": "Conserved Lagrangian hancock"}
REFLECTED_MOVING_SCHEMES = ("CRKSPH", "CompSPH", "Monaghan", "PESPH", "GSPH", *MESHLESS_INTEGRATORS)


def planar_frame_mass(archive, key, initial_mass, scheme):
    """Use fixed MFM row masses or verify the accepted MFV mass budget."""
    if scheme == "MFM":
        return initial_mass
    data = archive.get("frameData")
    if data is None or key not in data or "gasMass" not in data[key]:
        raise ValueError(f"{archive.filename}: missing accepted gas masses in {key}")
    raw = data[key]["gasMass"][...]
    if (raw.shape != initial_mass.shape or raw.dtype.kind != "f"
            or not np.isfinite(raw).all() or np.any(raw <= 0)):
        raise ValueError(f"{archive.filename}: invalid accepted gas masses in {key}")
    if not math.isclose(raw.sum(dtype=np.float64), initial_mass.sum(dtype=np.float64),
                        rel_tol=64 * np.finfo(raw.dtype).eps):
        raise ValueError(f"{archive.filename}: MFV total gas mass changed in {key}")
    return raw.astype(np.float64)


def planar_mass_summary(initial_mass, frames, scheme):
    total = float(initial_mass.sum(dtype=np.float64))
    source = "accepted MFV cell masses" if scheme == "MFV" else "fixed initial MFM row masses"
    summary = dict(mass_source=source, initial_gas_mass=total, final_saved_gas_mass=frames[-1]["gas_mass"],
                   min_gas_row_mass_saved=min(row["min_gas_row_mass"] for row in frames))
    if scheme == "MFV":
        summary["max_abs_mass_drift_saved"] = max(abs(row["gas_mass"] - total) for row in frames)
    return summary


def accepted_frames(folder, f, spec, *, gas_count=None):
    match = re.search(r"^  steps +([0-9,]+) \|", (folder / "run.log").read_text(), re.MULTILINE)
    if not match:
        raise ValueError("No completed step count in run.log")
    steps = int(match.group(1).replace(",", ""))
    frames = sorted(f["times"])
    if not frames or frames != [f"frame_{i:05d}" for i in range(steps)] or set(frames) != set(f["frameData"]):
        raise ValueError("Need one load record per consecutive accepted step")
    mass = f["frameData"][frames[0]]["gasMass"][...].tolist()
    if gas_count is None:
        gas_count = spec["nx"] - 2 * spec["params"]["wallLayers"]
    if len(mass) != gas_count:
        raise ValueError("Unexpected gas count")
    return frames, mass


def planar_history(folder, config):
    """Use the fixed Sedov step or recorded adaptive disc time increments.

    Only the translating disc does work. All bodies contribute to impulse.
    The log holds the weighted load for the accepted integrator step.
    Midpoint takes its single weighted stage. Adaptive increments inherit
    the rounding of each run's clock.
    """
    spec = config["spec"]
    moving = config["case"] == "bowShock"
    representation = spec["params"]["wallRepresentation"]
    meshless = spec["scheme"] in MESHLESS_INTEGRATORS
    if moving:
        supported = (representation == "reflected" and not spec["periodic"]
                     and spec["scheme"] in REFLECTED_MOVING_SCHEMES)
    else:
        supported = (config["case"] == "sedovWalls" and spec["scheme"] == "CRKSPH"
                     and representation in ("sampled", "reflected"))
    integrator = MESHLESS_INTEGRATORS.get(spec["scheme"], "Midpoint")
    if config["integrator"]["name"] != integrator or spec["dim"] != 2 or not supported:
        raise ValueError("Expected a registered planar wall comparison with an eligible integrator and measured reaction")
    dt = config["simulationConfig"]["dt"]
    clock = struct.Struct({"float32": "f", "float64": "d"}[spec["precision"]])
    with (folder / "contact.csv").open(newline="") as stream:
        rows = [{k: float(v) for k, v in row.items() if v} for row in csv.DictReader(stream)]
    steps = config["execution"]["acceptedSteps"]
    if not steps or len(rows) != steps + 1 or rows[0]["t"] != 0 or rows[0]["n"] != 0:
        raise ValueError("Need initial gas and one record per accepted step")
    initial = rows[0]
    total = fx = fy = work = disc_fx = 0.0
    peak_residual = peak_drift = 0.0
    transitions = []
    predictor = None
    load_fields = {"Fx", "Fy", "discFx", "discFy", "discGasPower"} if meshless else {"wallSum", "Fx", "Fy"}
    for step, (previous, row) in enumerate(zip(rows, rows[1:]), 1):
        if moving:
            dt = row["t"] - previous["t"]
            if dt <= 0 or "discGasPower" not in row:
                raise ValueError(f"Missing disc power or invalid time at {step}")
            work += dt * row["discGasPower"]
        elif clock.unpack(clock.pack(previous["t"] + dt))[0] != row["t"]:
            raise ValueError(f"Unexpected step size or missing observation at {step}")
        if not all(math.isfinite(v) for v in row.values()) or row["h"] <= 0:
            raise ValueError(f"Invalid state at {step}")
        if not load_fields <= row.keys():
            raise ValueError(f"Missing accepted load at {step}")
        if predictor is None and previous.get("predictorGap", 0) < 0:
            predictor = dict(step=step, t=previous["t"] + dt / 2,
                             gap=previous["predictorGap"], uid=int(previous["predictorUID"]),
                             count=int(previous["predictorN"]))
        if not moving:
            total += dt * row["wallSum"]
        fx += dt * row["Fx"]
        fy += dt * row["Fy"]
        balance = math.hypot(row["px"] - initial["px"] + fx, row["py"] - initial["py"] + fy)
        drift = row["energy"] - initial["energy"] - work
        peak_residual = max(peak_residual, balance)
        peak_drift = max(peak_drift, abs(drift))
        row.update(step=step, momentum_residual=balance, energy_drift=drift)
        if moving:
            row["disc_work"] = work
            disc_fx += dt * row["discFx"]
            row.update(gas_impulse_disc_x=-disc_fx, gas_impulse_box_x=disc_fx - fx)
        else:
            row["normal_impulse"] = total
        if bool(previous["n"]) != bool(row["n"]):
            transitions.append(row)
    if moving and work <= 0:
        raise ValueError("No resolved positive work from the advancing disc")
    if not moving and total <= 0:
        raise ValueError("No resolved compressive wall impulse")
    deepest = min(rows, key=lambda item: item["gap"])
    return rows, dict(scheme=spec["scheme"], initial_gas_energy=initial["energy"],
                first_reconstructed_midpoint=predictor, midpoint_recorded="predictorGap" in initial,
                transitions=transitions, minimum_gap=deepest, peak_count=max(row["n"] for row in rows),
                peak_density=max(row["maxRho"] for row in rows), last_record=rows[-1],
                min_internal_energy=min(row["minU"] for row in rows),
                max_momentum_residual=peak_residual, max_abs_energy_drift=peak_drift)


def measure(folder):
    config = json.loads((folder / "resolved.json").read_text())
    if config["case"] in ("sedovWalls", "bowShock"):
        _, output = planar_history(folder, config)
        scheme = config["spec"]["scheme"]
        if scheme in MESHLESS_INTEGRATORS:
            trajectory, = folder.glob("*/trajectory.h5")
            with h5py.File(trajectory, "r") as archive:
                initial_mass = archive["combinedMasses"][...][archive["combinedKinds"][...] == 0].astype(np.float64)
                frames = []
                keys = sorted(archive["times"], key=lambda key: int(key.split("_")[1]))
                if (not keys or not initial_mass.size or not np.isfinite(initial_mass).all()
                        or np.any(initial_mass <= 0)):
                    raise ValueError(f"{trajectory}: missing frames or invalid initial gas masses")
                for key in keys:
                    mass = planar_frame_mass(archive, key, initial_mass, scheme)
                    frames.append(dict(gas_mass=float(mass.sum()), min_gas_row_mass=float(mass.min())))
            output.update(planar_mass_summary(initial_mass, frames, scheme))
        return output
    spec = config["spec"]
    if (config["integrator"]["name"] != "Midpoint"
            or spec["params"]["wallRepresentation"] not in ("intervals", "reflected")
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
    events = {}
    peak_excess = None
    with h5py.File(trajectory) as f:
        frames, mass = accepted_frames(folder, f, spec)
        if shock:
            if spec["particleOrder"] != "input" or f["fluidUIDs"][...].tolist() != list(range(len(mass))):
                raise ValueError("Peak tracking requires the original registered gas order")
            dx = spec["L"] / spec["nx"]
            # The last heavy gas row was just behind the initial shock.
            contact = max(range(len(mass) - 1), key=lambda i: mass[i] - mass[i+1])
            margin, direct = math.inf, 0.0
            if not math.isclose(mass[contact] / mass[contact+1], 8/3, rel_tol=1e-6):
                raise ValueError("Missing initial mass jump")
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
            if shock:
                # Compare all rows with all *directly loaded* rows separately,
                # including frames where a larger peak exists in the interior.
                supports = f["supports"][key][...].tolist()
                if not all(math.isfinite(h) and h > 0 for h in supports):
                    raise ValueError(f"Invalid supports at {key}")
                margin = min(margin, wall - abs(x[contact]) - max(supports))
                direct = max(direct, abs(a[contact]))
                loaded = [i for i, acc in enumerate(a) if acc != 0]
                # Positive thermal excess over p3 = 15 at each row's
                # measured density, summed over the whole gas column.
                excess = [m * max(0.0, p - 15) / ((gamma - 1) * r)
                          for m, p, r in zip(mass, pressure, rho, strict=True)]
                total_excess = math.fsum(excess)
                if peak_excess is None or total_excess > peak_excess["column"]:
                    peak_excess = dict(time=t, column=total_excess, last_heavy=excess[contact])
                for region, candidates in (("global", range(len(x))), ("loaded", loaded)):
                    if not candidates:
                        continue
                    j = max(candidates, key=pressure.__getitem__)
                    if region in events and pressure[j] <= events[region]["pressure"]:
                        continue
                    c = math.sqrt(gamma)
                    front = min(0.2 + 2 * c * t, wall - c * t + (wall - 0.2) / 2)
                    gap = wall - abs(x[j])
                    events[region] = dict(time=t, uid=j, last_heavy_uid=contact,
                                          initial_x=(j + 0.5) * dx - wall, x=x[j], pressure=pressure[j],
                                          density=rho[j], entropy_over_cv=math.log(pressure[j] / rho[j]**gamma),
                                          row_thermal_excess=excess[j], column_thermal_excess=total_excess,
                                          wall_gap=gap, gap_over_support=gap / supports[j],
                                          max_support=max(supports), wall_acceleration=a[j],
                                          exact_front=front, front_offset=x[j] - front,
                                          mass=mass[j], next_mass=mass[j+1] if j+1 < len(mass) else None)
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
        result["max_thermal_excess"] = peak_excess
        result["pressure_peaks"] = events
        result["last_heavy"] = dict(uid=contact, min_gap_minus_max_support=margin,
                                    max_abs_wall_acceleration=direct)
        # Mach two with gamma 1.4, x_s(0) = 0.2 and unit unshocked gas.
        travel = math.sqrt(1.4) * last["t"] - (wall - 0.2) / 2
        band = [i for i, pos in enumerate(x) if wall - travel / 2 < pos < wall - 0.03]
        result["plateau"] = {name: statistics.median(field[i] for i in band)
                             for name, field in (("pressure", pressure), ("rho", rho), ("velocity", v))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Run folder holding resolved.json and a trajectory or contact.csv")
    print(json.dumps(measure(parser.parse_args().folder), indent=2, allow_nan=False))
