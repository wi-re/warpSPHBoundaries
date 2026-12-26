"""Compare registered reflected Sod-cylinder runs from accepted logs and sparse frames.

    python scripts/report_reflected_sod_cylinder.py RUN [RUN ...] --output RESULTS

Each run directory must contain resolved.json, accepted.csv and a trajectory.h5
in its export subdirectory. Pass completed or stopped runs after export closes.
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from report_crk_sod_cylinder import AMBIENT_PRESSURE, GAMMA, SHOCK_SPEED, STAR_PRESSURE, geometry, median, plt
from report_crk_sod_failure import frames
from report_crk_live import MESHLESS_INTEGRATORS, planar_frame_mass, planar_mass_summary

COLOURS = {"CRKSPH": "#333333", "CompSPH": "#0072b2", "Monaghan": "#d55e00", "PESPH": "#009e73", "GSPH": "#9d5590",
           "MFM": "#006d77", "MFV": "#c23b22"}
# Independent similarity integral and star velocity from Maple 127.
KINETIC_RATE = 0.36354247294003577
STAR_VELOCITY = 0.92745262004895
MATCH = ("L", "nx", "n_h", "kernel", "integrationScheme", "supportMode", "precision",
         "adaptiveDt", "cflFactor", "tLimit", "particleOrder", "params")
SOD_FIELDS = ("gamma", "left_rho", "left_pressure", "left_velocity", "right_rho", "right_pressure", "right_velocity")
SURFACES = ("disc", "box")


def load_accepted(path):
    with path.open(newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or rows[0]["t"] != 0 or any(
        not np.isfinite(list(row.values())).all() for row in rows
    ) or np.any(np.diff([row["t"] for row in rows]) <= 0):
        raise ValueError(f"Invalid accepted-step records in {path}")
    baseline = rows[0]["totalEnergy"]
    if baseline <= 0:
        raise ValueError(f"Nonpositive startup energy in {path}")
    for row in rows:
        row["energyChange"] = (row["totalEnergy"] - baseline) / baseline
    return rows


def gap_fields(pos, length, centre, radius):
    x, y = pos.T
    faces = np.stack((x, length - x, length / 4 + y, length / 4 - y))
    return dict(disc=np.hypot(x - centre, y) - radius, box=faces.min(axis=0)), faces


def planar_dynamics(pos, vel, mass, pressure, time, spec):
    """Evaluate the planar reference only before the wave hits the disc or left end."""
    length, dx, diaphragm, centre, radius, _ = geometry(spec)
    height = length / 2
    arrival = min((centre - radius - diaphragm) / SHOCK_SPEED, diaphragm / np.sqrt(GAMMA))
    if time >= arrival:
        return None
    x, y = pos.T
    vx, vy = vel.T
    reference = KINETIC_RATE * time * height
    kinetic = 0.5 * mass * (vx**2 + vy**2)
    central = np.abs(y) < height/4
    # Use actual positions, including negative clearances. All rows stay in
    # the full budget. The central half is a fixed spatial window.
    result = dict(kinetic=float(kinetic.sum()), exact_kinetic=reference,
                  kinetic_error_pct=100*(kinetic.sum()/reference - 1),
                  centre_kinetic_error_pct=100*(kinetic[central].sum()/(reference/2) - 1),
                  x_momentum=float(np.sum(mass * vx)), exact_x_momentum=(1-AMBIENT_PRESSURE)*height*time)
    # Both sides of the contact have the same exact pressure and velocity.
    # Exclude a nominal support at each end of the sampled interval.
    width = spec["n_h"] * dx
    plateau = (x >= diaphragm + width) & (x <= diaphragm + SHOCK_SPEED*time - width)
    for name, region in (("centre", central), ("wall", np.abs(y) >= height/2 - width)):
        active = region & plateau
        if active.any():
            m = mass[active]
            result[name] = dict(
                count=int(active.sum()), mass=float(m.sum()),
                mean_vx=float(np.average(vx[active], weights=m)),
                mean_pressure=float(np.average(pressure[active], weights=m)),
                rms_vy=float(np.sqrt(np.average(vy[active]**2, weights=m))),
                rms_vx_error=float(np.sqrt(np.average((vx[active]-STAR_VELOCITY)**2, weights=m))),
                rms_pressure_error=float(np.sqrt(np.average((pressure[active]-STAR_PRESSURE)**2, weights=m))),
            )
    return result


def nearest_peers(positions, query, eligible, radius, count):
    """Return the closest eligible rows inside the radius in stable distance order."""
    distance2 = np.sum((positions - query)**2, axis=1)
    near = np.flatnonzero(eligible & (distance2 <= radius**2))
    return near[np.argsort(distance2[near], kind="stable")[:count]]


def outer_comparisons(pos, vel, rho, p, h, gaps, faces, uid, upstream):
    """Compare exterior centres to nearby gas from the same side of the initial jump.

    These local differences are diagnostic. The neighbours are not an exact
    solution, and MFV cell IDs track cells whose masses can change.
    """
    inside = (gaps["box"] >= 0) & (gaps["disc"] >= 0)
    observations = []
    for i in np.flatnonzero(gaps["box"] < 0):
        face = int(faces[:, i].argmin())
        near = nearest_peers(pos, pos[i], inside & (upstream == upstream[i]), h[i], 3)
        sample = np.r_[i, near]
        values = dict(density=rho[sample], pressure=p[sample], speed=np.linalg.norm(vel[sample], axis=1),
                      inward_velocity=(1 - 2*(face % 2))*vel[sample, face // 2])
        observations.append(dict(
            uid=int(uid[i]), face=("left", "right", "bottom", "top")[face],
            gap=float(gaps["box"][i]), neighbours=uid[near].tolist(),
            observed={name: float(v[0]) for name, v in values.items()},
            median={name: float(np.median(v[1:])) for name, v in values.items()} if len(near) == 3 else None,
        ))
    return observations


def load_trajectory(path, spec, baseline):
    length, dx, diaphragm, centre, radius, _ = geometry(spec)
    with h5py.File(path) as archive:
        gas = archive["combinedKinds"][:] == 0
        uids = archive["combinedUIDs"][:]
        mass = archive["combinedMasses"][gas].astype(np.float64)
        initial = tuple(archive[f"combined{name}"][gas]
                        for name in ("Positions", "Velocities", "Masses"))
        if not gas.any() or not np.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError(f"{path} has invalid gas masses")
        initial_mass = mass
        upstream = initial[0][:, 0] < diaphragm
        rows = []
        crossings = {}
        witnesses = {}
        initial_gaps, _ = gap_fields(initial[0].astype(np.float64), length, centre, radius)
        if any(np.any(gap < 0) for gap in initial_gaps.values()):
            raise ValueError(f"{path} starts with penetrating gas")
        previous_time = 0.0
        for time, key in frames(archive):
            if "frameUIDs" in archive and not np.array_equal(archive["frameUIDs"][key][:], uids):
                raise ValueError(f"Particle row IDs differ at {key} in {path}")
            pos, vel, rho, u, h = [archive[field][key][gas].astype(np.float64)
                                   for field in ("positions", "velocities", "densities",
                                                 "internalEnergies", "supports")]
            p = (archive["pressures"][key][gas].astype(np.float64) if spec["scheme"] == "PESPH"
                 else (spec["params"]["gamma"] - 1) * rho * u)
            if not all(np.isfinite(field).all() for field in (pos, vel, rho, u, h, p)):
                raise ValueError(f"{path} contains nonfinite gas fields at {key}")
            if (h <= 0).any():
                raise ValueError(f"{path} contains nonpositive support at {key}")
            gaps, faces = gap_fields(pos, length, centre, radius)
            nose = (np.hypot(pos[:, 0] - (centre - radius), pos[:, 1]) < 4 * dx) & (gaps["disc"] >= 0)
            if spec["scheme"] in MESHLESS_INTEGRATORS:
                mass = planar_frame_mass(archive, key, initial_mass, spec["scheme"])
            energy = float(np.sum(mass * (u + 0.5 * np.sum(vel**2, axis=1))))
            row = dict(time=time, min_density=float(rho.min()), min_internal_energy=float(u.min()),
                       min_pressure=float(p.min()), near_nose_pressure=median(p, nose),
                       energy_change=(energy - baseline) / baseline)
            row["outside_gas"] = outer_comparisons(pos, vel, rho, p, h, gaps, faces, uids[gas], upstream)
            row["planar"] = planar_dynamics(pos, vel, mass, p, time, spec)
            if spec["scheme"] in MESHLESS_INTEGRATORS:
                row.update(gas_mass=float(mass.sum()), min_gas_row_mass=float(mass.min()),
                           max_relative_row_mass_change=float(np.max(np.abs(mass / initial_mass - 1))))
            for surface, gap in gaps.items():
                negative = gap < 0
                row[surface] = dict(gap=float(gap.min()), gap_dx=float(gap.min() / dx),
                                    depth_support=float(np.maximum(-gap / h, 0).max()),
                                    count=int(negative.sum()))
                if negative.any() and surface not in crossings:
                    index = int(np.argmin(gap))
                    witnesses[surface] = index
                    crossings[surface] = dict(
                        prior_saved_time=previous_time, time=time, count=int(negative.sum()),
                        uid=int(uids[gas][index]), initial_position=initial[0][index].tolist(),
                        face=(("left", "right", "bottom", "top")[int(faces[:, index].argmin())]
                              if surface == "box" else None),
                        samples=[],
                    )
                if surface in witnesses:
                    index = witnesses[surface]
                    crossings[surface]["samples"].append(dict(
                        time=time, gap=float(gap[index]), gap_dx=float(gap[index] / dx),
                        gap_support=float(gap[index] / h[index]), position=pos[index].tolist(),
                        speed=float(np.linalg.norm(vel[index])), density=float(rho[index]),
                        pressure=float(p[index]), internal_energy=float(u[index]),
                    ))
            rows.append(row)
            previous_time = time
        for crossing in crossings.values():
            samples = crossing["samples"]
            recovered = next((row["time"] for row in samples[1:] if row["gap"] >= 0), None)
            crossing["first_later_nonnegative_saved_time"] = recovered
            crossing["final_saved_gap_dx"] = samples[-1]["gap_dx"]
    return initial, rows, crossings


def summarize(accepted, sparse, crossings, spec):
    dx = spec["L"] / spec["nx"]
    summaries = {}
    for surface, count_key in (("disc", "inCylinder"), ("box", "outsideBox")):
        first = next((i for i, row in enumerate(accepted) if row[count_key]), None)
        indices = range(len(sparse))
        by_gap = min(indices, key=lambda i: sparse[i][surface]["gap"])
        by_support = max(indices, key=lambda i: sparse[i][surface]["depth_support"])
        summaries[surface] = dict(
            first_negative_accepted_time=accepted[first]["t"] if first is not None else None,
            previous_accepted_time=accepted[first - 1]["t"] if first else None,
            accepted_max_count=int(max(row[count_key] for row in accepted)),
            accepted_end_count=int(accepted[-1][count_key]),
            accepted_min_gap_dx=(min(row["minDiscGap"] for row in accepted) / dx if surface == "disc" else None),
            sparse_max_count=max(row[surface]["count"] for row in sparse),
            sparse_last_count=sparse[-1][surface]["count"],
            sparse_min_gap_dx=sparse[by_gap][surface]["gap_dx"],
            sparse_min_gap_time=sparse[by_gap]["time"],
            sparse_max_depth_support=sparse[by_support][surface]["depth_support"],
            sparse_max_depth_support_time=(sparse[by_support]["time"]
                                           if sparse[by_support][surface]["depth_support"] > 0 else None),
            first_sparse_witness=crossings.get(surface),
        )
    return dict(
        accepted_steps=len(accepted) - 1, last_accepted_time=accepted[-1]["t"],
        reached_requested_time=accepted[-1]["t"] >= spec["tLimit"],
        saved_frames=len(sparse), last_saved_time=sparse[-1]["time"],
        startup_gas_energy=accepted[0]["totalEnergy"],
        peak_accepted_absolute_energy_change=max(abs(row["energyChange"]) for row in accepted),
        peak_accepted_absolute_energy_change_time=max(accepted, key=lambda row: abs(row["energyChange"]))["t"],
        final_accepted_energy_change=accepted[-1]["energyChange"],
        maximum_accepted_speed=max(row["maxVelocity"] for row in accepted),
        sparse_min_density=min(row["min_density"] for row in sparse),
        sparse_min_pressure=min(row["min_pressure"] for row in sparse),
        sparse_min_internal_energy=min(row["min_internal_energy"] for row in sparse),
        **summaries,
    )


def plot(runs, spec, output):
    _, dx, diaphragm, centre, radius, _ = geometry(spec)
    arrival = (centre - radius - diaphragm) / SHOCK_SPEED
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), layout="constrained", sharex=True)
    disc, box, counts, pressure, depth, energy = axes.flat
    for scheme, (accepted, sparse) in runs.items():
        colour = COLOURS.get(scheme)
        time = [row["t"] for row in accepted]
        saved = [row["time"] for row in sparse]
        disc.plot(time, [row["minDiscGap"] / dx for row in accepted], color=colour, label=scheme)
        box.plot(saved, [row["box"]["gap_dx"] for row in sparse], color=colour)
        counts.step(time, [row["outsideBox"] for row in accepted], color=colour, where="post")
        pressure.plot(saved, [row["near_nose_pressure"] for row in sparse], color=colour)
        for surface, style in (("box", "-"), ("disc", "--")):
            depth.plot(saved, [row[surface]["depth_support"] for row in sparse], color=colour, ls=style)
        energy.plot(time, [row["energyChange"] * 1e6 for row in accepted], color=colour)
    for axis, title, unit in (
        (disc, "Disc clearance · accepted steps", "Minimum signed gap / Δx"),
        (box, "Outer box clearance · saved frames", "Minimum signed gap / Δx"),
        (counts, "Outside box · accepted steps", "Gas particles"),
        (pressure, "Nose pressure · saved frames", "Median pressure within 4 Δx"),
        (depth, "Deepest penetration · saved frames", "Depth / particle support"),
        (energy, "Gas energy · accepted steps", "Change from startup (ppm)"),
    ):
        axis.set(title=title, ylabel=unit)
        axis.grid(alpha=0.23)
        axis.axvline(arrival, color="0.4", ls=":", lw=1)
    for axis in (disc, box, energy):
        axis.axhline(0, color="0.48", lw=0.8)
    for axis in axes[1]:
        axis.set_xlabel("Time")
    disc.legend(ncol=2, fontsize=8)
    depth.plot([], [], color="0.4", label="Outer box")
    depth.plot([], [], color="0.4", ls="--", label="Disc")
    depth.legend(fontsize=8)
    fig.suptitle("Sod shock on a stationary cylinder · dotted line marks exact planar arrival at the nose")
    fig.savefig(output / "reflected-sod-cylinder.png", dpi=175)
    plt.close(fig)


def cylinder_input(folder, *, include_polygons=False, include_sampled_circle=False):
    config = json.loads((folder / "resolved.json").read_text())
    spec = config["spec"]
    scheme = spec["scheme"]
    params = spec["params"]
    shape = params.get("obstacleShape", "circle")
    wall = params["wallRepresentation"]
    valid_wall = shape == "circle" and (wall == "reflected" or include_sampled_circle and wall == "sampled")
    if include_polygons and shape == "polygon":
        valid_wall = wall in ("sampled", "reflected")
    if (config["case"], spec["dim"], spec["periodic"]) != ("sodCylinder", 2, False) or (
            not valid_wall or scheme not in COLOURS):
        raise ValueError(f"{folder} is not an admitted Sod obstacle run for this report")
    if config["integrator"]["name"] != MESHLESS_INTEGRATORS.get(scheme, "Midpoint"):
        raise ValueError(f"{folder} has an unexpected time integrator")
    if tuple(spec["params"][field] for field in SOD_FIELDS) != (GAMMA, 1.0, 1.0, 0.0, 0.125, AMBIENT_PRESSURE, 0.0):
        raise ValueError(f"{folder} has different initial states from Maple 127")
    accepted = load_accepted(folder / "accepted.csv")
    if len(accepted) != config["execution"]["acceptedSteps"] + 1:
        raise ValueError(f"{folder} has an incomplete accepted-step history")
    return config, accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    baseline = None
    initial_rows = None
    plots = {}
    results = {}
    for folder in args.runs:
        config, accepted = cylinder_input(folder)
        spec = config["spec"]
        scheme = spec["scheme"]
        if baseline is None:
            baseline = spec
        if scheme in results or any(baseline[key] != spec[key] for key in MATCH):
            raise ValueError(f"{folder} has a duplicate scheme or unmatched case inputs")
        path, = folder.glob("*/trajectory.h5")
        initial, sparse, crossings = load_trajectory(path, spec, accepted[0]["totalEnergy"])
        history = {row["t"]: row for row in accepted}
        for row in sparse:
            logged = history.get(row["time"])
            if logged is None or (row["disc"]["count"], row["box"]["count"]) != (
                    logged["inCylinder"], logged["outsideBox"]):
                raise ValueError(f"{folder} has inconsistent crossing records at {row['time']}")
        if initial_rows is None:
            initial_rows = initial
        if any(not np.array_equal(left, right) for left, right in zip(initial_rows, initial, strict=True)):
            raise ValueError(f"{folder} has unmatched initial positions, masses or velocities")
        plots[scheme] = accepted, sparse
        results[scheme] = dict(
            source=str(folder), **summarize(accepted, sparse, crossings, spec),
            sparse_samples=sparse,
        )
        if scheme in MESHLESS_INTEGRATORS:
            results[scheme].update(planar_mass_summary(initial[2], sparse, scheme),
                                   order=config["solverConfig"]["order"], cfl=config["solverConfig"]["cfl"],
                                   peak_relative_row_mass_change=max(row["max_relative_row_mass_change"]
                                                                     for row in sparse))
    args.output.mkdir(parents=True, exist_ok=True)
    length, dx, diaphragm, centre, radius, _ = geometry(baseline)
    summary = dict(
        reference="maple/127_crk_applications.mpl", spacing=dx, channel_length=length,
        cylinder_centre=[centre, 0], cylinder_radius=radius,
        exact_planar_nose_arrival=(centre - radius - diaphragm) / SHOCK_SPEED,
        scope="Accepted CSV contains aggregate counts, minimum disc gap and energy. Sparse HDF5 frames carry "
              "particle identities, box depths, supports, and thermodynamics. Neither records trial stages.",
        runs=results,
    )
    (args.output / "reflected-sod-cylinder.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(plots, baseline, args.output)


if __name__ == "__main__":
    main()
