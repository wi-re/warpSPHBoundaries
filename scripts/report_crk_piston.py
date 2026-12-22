"""Measure a dense registered CRK piston trajectory and its wall budgets.

Run with the matching warpSPH source available. The archive must contain
every accepted midpoint step, including the first step after the start.
"""
import argparse
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import h5py

from report_crk_live import accepted_frames
from warpSPH.cases.compressibleWalls.piston import _faceStart, pistonStates


def frame_values(archive, key, gas_rows, mass, first_time, reference):
    data = archive["frameData"][key]
    t = float(archive["times"][key][0])
    left, right = map(float, data["facePositions"][...])
    if data["gasMass"][...].tolist() != mass or not t > first_time or not left < right:
        raise ValueError(f"Invalid mass, clock or face order at {key}")
    fields = {}
    for name in ("positions", "velocities", "internalEnergies", "densities", "supports"):
        values = archive[name][key][gas_rows]
        fields[name] = (values[:, 0] if name in ("positions", "velocities") else values).tolist()
    x, v, u, rho, supports = fields.values()
    if not all(math.isfinite(z) for field in (*fields.values(), [left, right, t]) for z in field):
        raise ValueError(f"Non-finite gas or face record at {key}")

    gamma, p0, rho0 = (reference[name] for name in ("gamma", "p0", "rho0"))
    pressure = [(gamma - 1) * r * e for r, e in zip(rho, u, strict=True)]
    eos_valid = min(pressure) > 0 and min(rho) > 0 and min(u) > 0
    entropy = None
    if eos_valid:
        entropy = [math.log(p / p0) - gamma * math.log(r / rho0)
                   for p, r in zip(pressure, rho, strict=True)]
    entropy_per_mass_cv = (math.fsum(m * s for m, s in zip(mass, entropy, strict=True))
                           / reference["gas_mass"] if entropy is not None else None)
    kinetic = math.fsum(0.5 * m * speed**2 for m, speed in zip(mass, v, strict=True))
    internal = math.fsum(m * e for m, e in zip(mass, u, strict=True))
    momentum = math.fsum(m * speed for m, speed in zip(mass, v, strict=True))
    exact_left = reference["left_start"] + reference["u"] * t
    exact_right = reference["right"]
    front, tail, mid = (reference["left_start"] + reference[name] * t
                        for name in ("front", "tail", "mid"))
    # Match the registered half-pressure criterion on the accepted EOS.
    moved = [abs(p - p0) > 0.5 * abs(reference["p"] - p0) for p in pressure]
    measured_mid = max((pos for pos, passes in zip(x, moved, strict=True) if passes), default=None)
    # Same physical band and minimum count as the registered case diagnostics.
    band = [i for i, pos in enumerate(x) if exact_left + 0.03 < pos < (exact_left + tail) / 2]
    plateau = None
    if len(band) > 4:
        row_fields = dict(pressure=pressure, density=rho, velocity=v)
        if entropy is not None:
            row_fields["entropy_over_cv_change_from_nominal"] = entropy
        plateau = {name: statistics.median(values[i] for i in band)
                   for name, values in row_fields.items()}
    return (dict(time=t, total_energy=kinetic + internal, kinetic_energy=kinetic,
                 internal_energy=internal, momentum=momentum,
                 entropy_over_cv_change_from_nominal=entropy_per_mass_cv,
                 min_row_entropy_over_cv_change_from_nominal=min(entropy) if entropy is not None else None,
                 max_row_entropy_over_cv_change_from_nominal=max(entropy) if entropy is not None else None,
                 min_density=min(rho), min_pressure=min(pressure), min_internal_energy=min(u),
                 max_pressure=max(pressure), max_abs_velocity=max(map(abs, v)),
                 eos_valid=eos_valid, min_support=min(supports),
                 left_face=left, right_face=right,
                 left_face_error=left - exact_left, right_face_error=right - exact_right,
                 left_clearance=min(x) - left, right_clearance=right - max(x),
                 left_penetration=sum(pos < left for pos in x),
                 right_penetration=sum(pos > right for pos in x),
                 exact_pressure_midpoint=mid, exact_wave_front=front, exact_wave_tail=tail,
                 measured_pressure_midpoint=measured_mid,
                 pressure_midpoint_error=measured_mid - mid if measured_mid is not None else None,
                 plateau_rows=len(band), plateau=plateau), x, v)


def wall_loads(data, mass, x, sample, reference):
    left, right = map(float, data["lastStageReaction"][...])
    acceleration = data["meanWallAcceleration"][...].tolist()
    force = [m * a for m, a in zip(mass, acceleration, strict=True)]
    if not all(map(math.isfinite, [left, right, *force])):
        raise ValueError(f"Non-finite load at t={sample['time']}")
    center = (sample["left_face"] + sample["right_face"]) / 2
    west = [f for f, pos in zip(force, x, strict=True) if pos < center]
    east = [f for f, pos in zip(force, x, strict=True) if pos >= center]
    return dict(left_reaction=left, right_reaction=right, power=-reference["u"] * left,
                left_row_force_residual=math.fsum(west) + left,
                right_row_force_residual=math.fsum(east) + right,
                left_max_inward_row_force=max(west, default=0.0),
                right_max_inward_row_force=-min(east, default=0.0),
                left_max_row_force_share=max(west, default=0.0) / -left if left < 0 else None,
                right_max_row_force_share=-min(east, default=0.0) / right if right > 0 else None,
                outward_rows=sum(f < 0 for f in west) + sum(f > 0 for f in east))


def left_clearance_events(archive, frames, samples, gas_rows, mass, dx, reference, first_is_nearest):
    """Compare the startup approach across resolution and timestep in cell units."""
    speed = abs(reference["u"])
    uid = archive["fluidUIDs"][:2].tolist()
    distances = [s["left_clearance"] for s in samples]
    closest = min(range(len(distances)), key=distances.__getitem__)
    turns = list(enumerate(zip(distances, distances[1:], distances[2:]), start=1))
    rebound = next((i for i, (before, here, after) in turns
                    if i > closest and before < here > after), None)
    later_minimum = (min(range(rebound + 1, len(distances)), key=distances.__getitem__)
                     if rebound is not None else None)
    local_minima = [i for i, (before, here, after) in turns if before > here < after]
    midpoint_minimum = (min(range(len(samples)), key=lambda i: samples[i]["predicted_midpoint_clearance"])
                        if "predicted_midpoint_clearance" in samples[0] else None)

    def event(i):
        if i is None or not 0 <= i < len(samples):
            return None
        key, sample = frames[i], samples[i]
        first_two = slice(gas_rows.start, gas_rows.start + len(uid))
        x = archive["positions"][key][first_two, 0].tolist()
        v = archive["velocities"][key][first_two, 0].tolist()
        rho = archive["densities"][key][first_two].tolist()
        u = archive["internalEnergies"][key][first_two].tolist()
        result = dict(time=sample["time"], cell_crossing_times=sample["time"] * speed / dx,
                      minimum_clearance_cells=distances[i] / dx, uid=uid,
                      row_clearance_cells=[(p - sample["left_face"]) / dx for p in x],
                      row_wall_relative_velocity=[v_i - reference["u"] for v_i in v],
                      row_pressure=[(reference["gamma"] - 1) * r * e for r, e in zip(rho, u, strict=True)])
        if "left_reaction" in sample:
            acceleration = archive["frameData"][key]["meanWallAcceleration"][:len(uid)].tolist()
            result.update(left_reaction=sample["left_reaction"],
                          predicted_midpoint_time=sample["predicted_midpoint_time"],
                          predicted_midpoint_clearance_cells=sample["predicted_midpoint_clearance"] / dx,
                          row_mean_wall_force=[m * a for m, a in zip(mass[:len(uid)], acceleration, strict=True)],
                          row_mean_wall_acceleration_in_cell_units=[a * dx / speed**2 for a in acceleration])
        return result

    return dict(spacing=dx, first_gas_row_is_always_nearest=first_is_nearest,
                previous_step=event(closest - 1), closest=event(closest), next_step=event(closest + 1),
                first_rebound=event(rebound), closest_after_rebound=event(later_minimum),
                lowest_predicted_midpoint=event(midpoint_minimum),
                first_local_minima_cell_units=[(samples[i]["time"] * speed / dx, distances[i] / dx)
                                               for i in local_minima[:4]])


def extreme(samples, key, *, abs_value=False, low=False):
    values = [(row[key], row["time"]) for row in samples if row[key] is not None]
    choose = min if low else max
    return choose(values, key=lambda item: abs(item[0]) if abs_value else item[0]) if values else None


def budget(samples, origin, reference, measured):
    last = samples[-1]
    span = last["time"] - origin["time"]
    exact_power = reference["p"] * reference["u"]
    exact_net_force = reference["p"] - reference["p0"]
    delta_energy = last["total_energy"] - origin["total_energy"]
    delta_momentum = last["momentum"] - origin["momentum"]
    result = dict(time_start=origin["time"], time_end=last["time"],
                  gas_energy_change=delta_energy, exact_wall_work=exact_power * span,
                  energy_error_vs_exact=delta_energy - exact_power * span,
                  gas_momentum_change=delta_momentum, exact_gas_impulse=exact_net_force * span,
                  momentum_error_vs_exact=delta_momentum - exact_net_force * span,
                  energy_change_over_exact_work=delta_energy / (exact_power * span) if span else None)
    if measured:
        def residual(row, quantity, transfer):
            return (row[quantity] - origin[quantity]) - (row[transfer] - origin.get(transfer, 0.0))

        for quantity, transfer in (("total_energy", "wall_work"), ("momentum", "wall_impulse_to_gas")):
            result[transfer] = last[transfer] - origin.get(transfer, 0.0)
            result[quantity + "_residual"] = residual(last, quantity, transfer)
            result["peak_abs_" + quantity + "_residual"] = max(
                abs(residual(row, quantity, transfer)) for row in samples)
        for side in ("left", "right"):
            field = side + "_reaction_impulse"
            result[field] = last[field] - origin.get(field, 0.0)
        result["wall_work_error_vs_exact"] = result["wall_work"] - result["exact_wall_work"]
    entropy_start, entropy_end = (row["entropy_over_cv_change_from_nominal"] for row in (origin, last))
    result["gas_entropy_change_per_mass_cv"] = (
        entropy_end - entropy_start if entropy_start is not None and entropy_end is not None else None)
    return result


def measure(folder):
    config = json.loads((folder / "resolved.json").read_text())
    spec, params = config["spec"], config["spec"]["params"]
    representation = params["wallRepresentation"]
    if (config["case"] != "piston" or spec["scheme"] != "CRKSPH"
            or config["integrator"]["name"] != "Midpoint" or spec["particleOrder"] != "input"
            or representation not in ("sampled", "reflected") or params["pistonSpeed"] == 0):
        raise ValueError("Requires a registered moving piston, midpoint CRKSPH and input row order")
    measured = representation == "reflected"
    trajectory, = folder.glob("*/trajectory.h5")
    # The resolved end time is at clock precision. Recover the setup's
    # actual cell count from the roster and verify both initial edges.
    with h5py.File(trajectory) as archive:
        gas_count = len(archive["fluidUIDs"])
    gap = spec["nx"] - 2 * params["wallLayers"] - gas_count
    ctx = SimpleNamespace(spec=SimpleNamespace(**spec), param=params.__getitem__, scratch={"pistonGap": gap})
    left_start = _faceStart(ctx)
    right = spec["L"] * (0.5 - params["wallLayers"] / spec["nx"])
    state = pistonStates(ctx)
    reference = dict(state, left_start=left_start, right=right, gamma=params["gamma"],
                     p0=params["p0"], rho0=params["rho0"],
                     plateau_entropy_over_cv_change_from_nominal=math.log(state["p"] / params["p0"])
                     - params["gamma"] * math.log(state["rho"] / params["rho0"]))
    samples = []
    impulses = [0.0, 0.0]
    previous_time = 0.0
    with h5py.File(trajectory) as archive:
        if archive.attrs["time"] != 0 or archive.attrs["initialCompletedStep"] != 0:
            raise ValueError("Requires a fresh run starting at zero")
        dx = spec["L"] / spec["nx"]
        initial_x = archive["fluidPositions"]
        tol = 4 * 2**(-23 if initial_x.dtype.itemsize == 4 else -52) * spec["L"]
        if (gap < 0 or (reference["u"] > 0 and gap != 0)
                or abs(initial_x[0, 0] - 0.5 * dx - left_start) > tol
                or abs(initial_x[-1, 0] + 0.5 * dx - right) > tol):
            raise ValueError("Inconsistent initial gas roster and piston geometry")
        frames, mass = accepted_frames(folder, archive, spec, gas_count=gas_count)
        offset = 0 if measured else params["wallLayers"]
        gas_rows = slice(offset, offset + gas_count)
        if (archive["combinedKinds"][gas_rows].tolist() != [0] * gas_count
                or archive["fluidUIDs"][...].tolist() != archive["combinedUIDs"][gas_rows].tolist()
                or any(archive["combinedVelocities"][gas_rows, 0].tolist())):
            raise ValueError("Unexpected gas order or initial motion")
        if any(m <= 0 or not math.isfinite(m) for m in mass):
            raise ValueError("Invalid gas mass")
        reference["gas_mass"] = math.fsum(mass)
        first_is_nearest = True
        previous_x, previous_v, previous_face = initial_x[:, 0].tolist(), [0.0] * gas_count, left_start
        for key in frames:
            sample, x, v = frame_values(archive, key, gas_rows, mass, previous_time, reference)
            if measured:
                sample.update(wall_loads(archive["frameData"][key], mass, x, sample, reference))
                dt = sample["time"] - previous_time
                # Explicit midpoint predictor from accepted state. The first
                # step uses the archive's initial positions and the nominal face.
                sample["predicted_midpoint_time"] = previous_time + 0.5 * dt
                sample["predicted_midpoint_clearance"] = min(
                    pos - previous_face + 0.5 * dt * (vel - reference["u"])
                    for pos, vel in zip(previous_x, previous_v, strict=True))
                previous_x, previous_v, previous_face = x, v, sample["left_face"]
                impulses[0] += dt * sample["left_reaction"]
                impulses[1] += dt * sample["right_reaction"]
                sample.update(left_reaction_impulse=impulses[0], right_reaction_impulse=impulses[1],
                              wall_impulse_to_gas=-math.fsum(impulses),
                              wall_work=-reference["u"] * impulses[0])
            first_is_nearest &= x[0] - sample["left_face"] == sample["left_clearance"]
            samples.append(sample)
            previous_time = sample["time"]
        clearance = left_clearance_events(archive, frames, samples, gas_rows, mass, dx, reference, first_is_nearest)
    first, last = samples[0], samples[-1]
    if last["exact_wave_front"] >= right:
        raise ValueError("Exact piston wave reached the fixed end within the recorded interval")
    nominal_u = params["p0"] / ((params["gamma"] - 1) * params["rho0"])
    initial = dict(time=0.0, total_energy=reference["gas_mass"] * nominal_u,
                   momentum=0.0, entropy_over_cv_change_from_nominal=0.0)
    summary = {}
    for key in ("left_clearance", "right_clearance", "min_density", "min_pressure",
                "min_internal_energy", "min_support", "min_row_entropy_over_cv_change_from_nominal"):
        summary["lowest_" + key] = extreme(samples, key, low=True)
    for key in ("left_penetration", "right_penetration", "max_pressure", "max_abs_velocity",
                "max_row_entropy_over_cv_change_from_nominal"):
        summary["highest_" + key] = extreme(samples, key)
    for key in ("left_face_error", "right_face_error", "pressure_midpoint_error"):
        summary["peak_abs_" + key] = extreme(samples, key, abs_value=True)
    summary["invalid_eos_frames"] = sum(not row["eos_valid"] for row in samples)
    if measured:
        for key in ("left_row_force_residual", "right_row_force_residual"):
            summary["peak_abs_" + key] = extreme(samples, key, abs_value=True)
        for key in ("left_reaction", "right_reaction", "power"):
            summary["lowest_" + key] = extreme(samples, key, low=True)
            summary["highest_" + key] = extreme(samples, key)
        for key in ("left_max_row_force_share", "right_max_row_force_share", "outward_rows"):
            summary["highest_" + key] = extreme(samples, key)
        summary["wrong_reaction_sign_frames"] = sum(
            row["left_reaction"] > 0 or row["right_reaction"] < 0 for row in samples)
    return dict(case="piston", precision=spec["precision"], representation=representation,
                frames=len(samples), completed_time_limit=last["time"] >= spec["tLimit"],
                reference=reference, nominal_initial=initial, first_saved=first, last_saved=last,
                budget_from_nominal_initial=budget(samples, initial, reference, measured),
                budget_from_first_saved=budget(samples, first, reference, measured),
                measured_wall_loads_available=measured, extrema_with_time=summary,
                left_clearance_events=clearance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Run folder holding resolved.json and one trajectory")
    print(json.dumps(measure(parser.parse_args().folder), indent=2, allow_nan=False))
