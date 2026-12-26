"""Compare the saved sampled and reflected CRKSPH Sod-cylinder trajectories.

    python scripts/report_crk_sod_cylinder.py SAMPLED REFLECTED --output RESULTS

The two input directories each contain a resolved.json and one trajectory.h5.
Pressure and total gas energy are reconstructed from the archived ideal-gas
state. Energy is relative to the nominal initial state. Clearance only
samples the accepted times in the archives, using FP64 arithmetic on the
saved positions.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


# Independent classic Sod solution, maple/127_crk_applications.mpl.
GAMMA = 1.4
AMBIENT_PRESSURE = 0.1
STAR_PRESSURE = 0.3031301780506468
SHOCK_SPEED = 1.75215573203017816
FRONT_PRESSURE = (AMBIENT_PRESSURE + STAR_PRESSURE) / 2
COLOURS = {"sampled": "#006b7e", "reflected": "#a54417"}


def read_setup(folder, wall):
    config = json.loads((folder / "resolved.json").read_text())
    spec = config["spec"]
    params = spec["params"]
    expected = (GAMMA, 1.0, 1.0, 0.0, 0.125, AMBIENT_PRESSURE, 0.0)
    fields = ["gamma", "left_rho", "left_pressure", "left_velocity", "right_rho",
              "right_pressure", "right_velocity"]
    if (config["case"], spec["scheme"], spec["dim"], spec["periodic"],
            params["wallRepresentation"]) != ("sodCylinder", "CRKSPH", 2, False, wall):
        raise ValueError(f"{folder} must be the {wall} CRKSPH Sod-cylinder run")
    if params.get("obstacleShape", "circle") != "circle":
        raise ValueError("Cylinder clearances require a circle. Use report_sod_cylinder_impact.py for polygons.")
    if tuple(params[name] for name in fields) != expected:
        raise ValueError(f"{folder} has different initial states from Maple 127")
    return config


def geometry(spec):
    length = spec["L"]
    return (
        length, length / spec["nx"], 0.3 * length,
        0.625 * length, 0.075 * length, (0.425 * length, 0.5 * length),
    )


def measure(folder, spec):
    (path,) = folder.glob("*/trajectory.h5")
    length, dx, diaphragm, centre, radius, stations = geometry(spec)
    nose = centre - radius
    map_time = (nose - diaphragm + 0.1 * length) / SHOCK_SPEED
    rows = []
    first_crossings = {}
    failure = None
    snapshot = None
    with h5py.File(path) as archive:
        if archive.attrs["time"] != 0 or archive.attrs.get("initialCompletedStep", 0) != 0:
            raise ValueError(f"{path} must start at the original initial state")
        gas = archive["combinedKinds"][:] == 0
        uids = archive["combinedUIDs"][:]
        gas_uids = uids[gas]
        mass = archive["combinedMasses"][gas].astype(np.float64)
        initial = {name: archive[f"combined{name}"][gas]
                   for name in ("Positions", "Velocities", "Densities", "Supports", "Masses")}
        density0 = initial["Densities"]
        upstream = initial["Positions"][:, 0] < diaphragm
        pressure0 = np.where(upstream, 1.0, AMBIENT_PRESSURE)
        if not np.array_equal(density0, np.where(upstream, 1., 0.125)) or not (upstream.any() and (~upstream).any()):
            raise ValueError(f"{path} does not start with both classic Sod gas states")
        energy0 = float(np.sum(mass * pressure0 / ((GAMMA - 1) * density0)))
        if not len(mass) or np.any(mass <= 0) or np.any(density0 <= 0) or not np.isfinite(energy0):
            raise ValueError(f"{path} has invalid initial gas density or mass")
        if np.any(initial["Velocities"] != 0):
            raise ValueError(f"{path} does not start from gas at rest")

        times = [(float(data[0]), key) for key, data in archive["times"].items()]
        times.sort()
        previous_time = 0.0
        for time, key in times:
            if not np.isfinite(time) or time <= previous_time:
                raise ValueError(f"{path} has a non-increasing accepted time at {key}")
            previous_time = time
            if "frameUIDs" in archive and not np.array_equal(archive["frameUIDs"][key][:], uids):
                raise ValueError(f"{path} has inconsistent row IDs at {key}")
            pos, velocity, density, internal = [
                archive[field][key][:][gas].astype(np.float64)
                for field in ("positions", "velocities", "densities", "internalEnergies")
            ]
            pressure = (GAMMA - 1) * density * internal
            if not all(np.isfinite(field).all() for field in (pos, velocity, pressure, internal, density)):
                raise ValueError(f"{path} has nonfinite gas state at {key}")
            if min(internal.min(), density.min()) <= 0:
                failure = f"Nonpositive gas density or internal energy at {key}, t={time:g}"
                break
            x, y = pos.T
            vx = velocity[:, 0]
            disc_gap = np.hypot(x - centre, y) - radius
            faces = dict(left=x, right=length - x, bottom=length / 4 + y, top=length / 4 - y)
            box_gap = np.minimum.reduce(list(faces.values()))
            for surface, gap in dict(disc=disc_gap, **faces).items():
                if surface not in first_crossings and gap.min() < 0:
                    crossed = gap < 0
                    first_crossings[surface] = dict(
                        time=time, frame=key, positions=pos[crossed].tolist(),
                        signed_gaps=gap[crossed].tolist(), uids=gas_uids[crossed].tolist(),
                    )
            nose_dist2 = (x - nose)**2 + y**2
            near_nose = (nose_dist2 < (4 * dx)**2) & (disc_gap >= 0)
            # Hold the default physical probe size fixed for refinement.
            fixed_nose = (nose_dist2 < (0.02 * length)**2) & (disc_gap >= 0)
            station_pressure = [
                median(pressure, (np.abs(x - station) < dx) & (np.abs(y) < 2.5 * dx))
                for station in stations
            ]
            kinetic = float(np.sum(mass * 0.5 * np.sum(velocity**2, axis=1)))
            thermal = float(np.sum(mass * internal))
            rows.append(dict(
                time=time, station_pressure=station_pressure,
                nose_pressure=median(pressure, near_nose), nose_axial_velocity=median(vx, near_nose),
                nose_particles=int(near_nose.sum()), fixed_nose_pressure=median(pressure, fixed_nose),
                kinetic_energy=kinetic, thermal_energy=thermal,
                relative_energy_change=(kinetic + thermal - energy0) / energy0,
                disc_gap=float(disc_gap.min()), box_gap=float(box_gap.min()),
                in_disc=int((disc_gap < 0).sum()), outside_box=int((box_gap < 0).sum()),
            ))
            if snapshot is None or abs(time - map_time) < abs(snapshot["time"] - map_time):
                snapshot = dict(time=time, pos=pos, pressure=pressure, vx=vx)
    if not rows:
        raise ValueError(f"{path} has no usable frames")
    if failure is None and rows[-1]["time"] < spec["tLimit"]:
        failure = "Trajectory ends before the requested time"
    return initial, energy0, rows, snapshot, first_crossings, failure


def median(values, mask):
    return float(np.median(values[mask])) if np.any(mask) else None


def arrival(rows, station, exact_time, impact_time):
    previous = (0.0, AMBIENT_PRESSURE)
    for row in rows:
        time = row["time"]
        pressure = row["station_pressure"][station]
        if time > impact_time:
            break
        if pressure is not None and previous is not None and previous[1] < FRONT_PRESSURE <= pressure:
            return dict(exact_time=exact_time, measured_interval=[previous[0], time],
                        error_interval=[previous[0] - exact_time, time - exact_time])
        previous = (time, pressure) if pressure is not None else None
    return dict(exact_time=exact_time, measured_interval=None, error_interval=None)


def summarize(rows, spec):
    _, _, diaphragm, centre, radius, stations = geometry(spec)
    impact_time = (centre - radius - diaphragm) / SHOCK_SPEED
    post_impact = [row for row in rows if row["time"] >= impact_time and row["nose_particles"]]
    pressure_peak = max(post_impact, key=lambda row: row["nose_pressure"], default=None)
    return dict(
        last_saved_time=rows[-1]["time"], frames=len(rows),
        arrivals=[dict(x=x, **arrival(rows, i, (x - diaphragm) / SHOCK_SPEED, impact_time))
                  for i, x in enumerate(stations)],
        first_in_disc=next((row["time"] for row in rows if row["in_disc"]), None),
        first_outside_box=next((row["time"] for row in rows if row["outside_box"]), None),
        peak_in_disc=max(row["in_disc"] for row in rows),
        peak_outside_box=max(row["outside_box"] for row in rows),
        minimum_disc_gap=min(row["disc_gap"] for row in rows),
        minimum_box_gap=min(row["box_gap"] for row in rows),
        maximum_relative_energy_change=max(abs(row["relative_energy_change"]) for row in rows),
        final_relative_energy_change=rows[-1]["relative_energy_change"],
        peak_post_impact_nose_pressure=(pressure_peak["nose_pressure"] if pressure_peak else None),
        peak_post_impact_nose_pressure_time=(pressure_peak["time"] if pressure_peak else None),
        peak_fixed_nose_pressure=max((r["fixed_nose_pressure"] for r in post_impact
                                      if r["fixed_nose_pressure"] is not None), default=None),
        final_nose_pressure=rows[-1]["nose_pressure"],
        final_nose_axial_velocity=rows[-1]["nose_axial_velocity"],
    )


def plot_histories(runs, spec, output):
    _, dx, diaphragm, centre, radius, stations = geometry(spec)
    impact = (centre - radius - diaphragm) / SHOCK_SPEED
    fig, ax = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    timing, pressure, velocity, disc, box, energy = ax.flat
    labels = ("Incident shock", "Pressure near nose", "Axial velocity near nose",
              "Disc clearance", "Box clearance", "Gas energy")
    ylabels = ("Pressure", "Pressure", "Axial velocity",
               "Minimum signed gap / Δx", "Minimum signed gap / Δx", "Relative energy change")
    for axis, label, ylabel in zip(ax.flat, labels, ylabels, strict=True):
        axis.set(title=label, xlabel="Time", ylabel=ylabel)
        axis.grid(alpha=0.25)
    for wall, colour in COLOURS.items():
        rows = runs[wall]
        times = [row["time"] for row in rows]
        for i, station in enumerate(stations):
            timing.plot(times, [row["station_pressure"][i] for row in rows],
                        color=colour, ls=("-", "--")[i], label=f"{wall}, x={station:g}")
        for axis, key, scale in (
            (pressure, "nose_pressure", 1), (velocity, "nose_axial_velocity", 1),
            (disc, "disc_gap", dx), (box, "box_gap", dx), (energy, "relative_energy_change", 1),
        ):
            axis.plot(times, [np.nan if row[key] is None else row[key] / scale for row in rows],
                      color=colour, label=wall)
    for station in stations:
        timing.axvline((station - diaphragm) / SHOCK_SPEED, color="0.4", lw=1, ls=":")
    timing.axhline(FRONT_PRESSURE, color="0.4", lw=1, ls=":")
    timing.set_xlim(0.6 * (stations[0] - diaphragm) / SHOCK_SPEED, impact)
    timing.legend(fontsize=7)
    for axis in (pressure, velocity, disc, box, energy):
        axis.axvline(impact, color="0.4", lw=1, ls=":")
    for axis in (disc, box, energy):
        axis.axhline(0, color="0.4", lw=1, ls=":")
    pressure.legend(fontsize=8)
    fig.suptitle("Sod shock on a stationary cylinder · vertical markers show planar arrival times")
    fig.savefig(output / "sod-cylinder-history.png", dpi=175)
    plt.close(fig)


def plot_impact(snapshots, spec, output):
    _, _, _, centre, radius, _ = geometry(spec)
    visible = {
        wall: (np.abs(frame["pos"][:, 0] - centre) < 3.5 * radius)
        & (np.abs(frame["pos"][:, 1]) < 2.5 * radius)
        for wall, frame in snapshots.items()
    }
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for col, (field, label, cmap) in enumerate((
        ("pressure", "Pressure", "inferno"), ("vx", "Axial velocity", "RdBu_r"),
    )):
        values = np.concatenate([frame[field][visible[wall]] for wall, frame in snapshots.items()])
        vmin, vmax = float(values.min()), float(values.max())
        if field == "vx":
            vmax = max(abs(vmin), abs(vmax))
            vmin = -vmax
        for row, (wall, frame) in enumerate(snapshots.items()):
            x, y = frame["pos"][visible[wall]].T
            points = ax[row, col].scatter(x, y, c=frame[field][visible[wall]], s=2, linewidths=0,
                                          cmap=cmap, vmin=vmin, vmax=vmax)
            ax[row, col].add_patch(Circle((centre, 0), radius, fill=False, edgecolor="0.25", lw=0.8))
            ax[row, col].set(aspect="equal", title=f"{wall.capitalize()}, t={frame['time']:.4f}",
                             xlim=(centre - 3.5 * radius, centre + 3.5 * radius),
                             ylim=(-2.5 * radius, 2.5 * radius))
        fig.colorbar(points, ax=ax[:, col], label=label)
    fig.supxlabel("Streamwise position")
    fig.supylabel("Transverse position")
    fig.suptitle("Sod-cylinder impact · particle values at the closest saved times")
    fig.savefig(output / "sod-cylinder-impact.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for wall in COLOURS:
        parser.add_argument(wall, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folders = {wall: getattr(args, wall) for wall in COLOURS}
    configs = {wall: read_setup(folder, wall) for wall, folder in folders.items()}
    spec = configs["sampled"]["spec"]
    for name in ("L", "nx", "n_h", "kernel", "integrationScheme", "supportMode", "precision",
                 "adaptiveDt", "cflFactor", "particleOrder", "tLimit"):
        if spec[name] != configs["reflected"]["spec"][name]:
            raise ValueError(f"Runs differ in {name}")
    if any(value != configs["reflected"]["spec"]["params"].get(key)
           for key, value in spec["params"].items() if key != "wallRepresentation"):
        raise ValueError("Runs must have matching case parameters")

    initial, rows, snapshots, summary = {}, {}, {}, {}
    for wall, folder in folders.items():
        initial[wall], energy0, rows[wall], snapshots[wall], crossings, failure = measure(folder, spec)
        summary[wall] = dict(failure=failure, initial_gas_energy=energy0, **summarize(rows[wall], spec),
                             first_crossings=crossings, snapshot_time=snapshots[wall]["time"],
                             samples=rows[wall])
    a = np.lexsort(initial["sampled"]["Positions"].T)
    b = np.lexsort(initial["reflected"]["Positions"].T)
    for key, sampled in initial["sampled"].items():
        if not np.array_equal(sampled[a], initial["reflected"][key][b]):
            raise ValueError(f"Runs have unmatched initial gas {key}")

    args.output.mkdir(parents=True, exist_ok=True)
    length, dx, diaphragm, centre, radius, _ = geometry(spec)
    reference = dict(source="maple/127_crk_applications.mpl", diaphragm=diaphragm,
                     cylinder_centre=[centre, 0.0], radius=radius, channel_length=length,
                     spacing=dx, incident_speed=SHOCK_SPEED, post_shock_pressure=STAR_PRESSURE,
                     station_threshold=FRONT_PRESSURE,
                     station_probe_half_widths=[dx, 2.5 * dx],
                     nose_probe_radius=4 * dx, fixed_nose_probe_radius=0.02 * length,
                     exact_impact_time=(centre - radius - diaphragm) / SHOCK_SPEED)
    with (args.output / "sod-cylinder.json").open("w") as stream:
        json.dump(dict(reference=reference, runs=summary), stream, indent=2, allow_nan=False)
        stream.write("\n")
    failures = [f"{wall}: {run['failure']}" for wall, run in summary.items() if run["failure"]]
    if failures:
        raise SystemExit("No paired plots for failed runs. " + " / ".join(failures))
    plot_histories(rows, spec, args.output)
    plot_impact(snapshots, spec, args.output)


if __name__ == "__main__":
    main()
