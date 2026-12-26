"""Trace two gas particles selected from the failed sampled Sod-cylinder run.

    python scripts/report_crk_sod_failure.py SAMPLED REFLECTED --output RESULTS

All observations are from saved accepted frames. The runner's non-finite
velocity message separately identifies the stopping step and rounded time.
The reflected run serves as a comparison of the same initial gas rows.
"""

import argparse
import json
import re
from pathlib import Path

import h5py
from matplotlib.ticker import NullFormatter
import numpy as np

from report_crk_sod_cylinder import COLOURS, geometry, plt, read_setup


FIELDS = ("positions", "supports", "densities", "internalEnergies")


def frames(archive):
    rows = sorted((float(value[0]), key) for key, value in archive["times"].items())
    times = [time for time, _ in rows]
    if (archive.attrs["time"] != 0 or archive.attrs.get("initialCompletedStep", 0) != 0
            or not rows or not np.isfinite(times).all() or not np.all(np.diff([0, *times]) > 0)):
        raise ValueError("Expected a fresh trajectory with increasing finite accepted times")
    return rows


def select(archive):
    gas = np.flatnonzero(archive["combinedKinds"][:] == 0)
    rows = frames(archive)
    support = archive["supports"][rows[-1][1]][gas]
    if not np.isfinite(support).all() or not (support > 0).all():
        raise ValueError("The final saved frame must have finite positive supports")
    collapse = int(gas[np.argmin(support)])
    for _, key in rows:
        internal = archive["internalEnergies"][key][:][gas]
        bad = gas[internal <= 0]
        if len(bad):
            energy = archive["internalEnergies"][key][bad]
            return {
                "minimum_final_support": (collapse, rows[-1][1]),
                "first_nonpositive_internal_energy": (int(bad[np.argmin(energy)]), key),
            }
    raise ValueError("No sampled gas particle had nonpositive internal energy in the saved frames")


def trace(archive, indices, spec):
    length, _, _, centre, radius, _ = geometry(spec)
    uids = archive["combinedUIDs"][:]
    histories = {name: [] for name in indices}
    for time, key in frames(archive):
        if "frameUIDs" in archive and not np.array_equal(archive["frameUIDs"][key][:], uids):
            raise ValueError(f"Particle row IDs differ at {key}")
        positions, supports, densities, internal = (archive[field][key] for field in FIELDS)
        for name, index in indices.items():
            x, y = map(float, positions[index])
            disc_gap = float(np.hypot(x - centre, y) - radius)
            box_gap = min(x, length - x, length / 4 - abs(y))
            row = dict(time=time, x=x, y=y, disc_gap=disc_gap, box_gap=box_gap,
                       support=float(supports[index]), density=float(densities[index]),
                       internal_energy=float(internal[index]))
            if not np.isfinite(list(row.values())).all():
                raise ValueError(f"The saved witness state is nonfinite at {key}")
            histories[name].append(row)
    return histories


def describe(rows, last_time):
    rows = [row for row in rows if row["time"] <= last_time]
    first_exit = next((i for i, row in enumerate(rows) if min(row["box_gap"], row["disc_gap"]) < 0), None)
    first_bad = next((row for row in rows if row["internal_energy"] <= 0), None)
    pre_exit = rows[:first_exit]
    return dict(
        first_saved_crossing=rows[first_exit] if first_exit is not None else None,
        last_saved_before_crossing=rows[first_exit - 1] if first_exit else None,
        first_nonpositive_internal_energy=first_bad,
        first_nonpositive_internal_energy_in_gas=next(
            (row for row in rows if min(row["box_gap"], row["disc_gap"]) >= 0 and row["internal_energy"] <= 0),
            None,
        ),
        pre_crossing_min_support=min(pre_exit, key=lambda row: row["support"], default=None),
        pre_crossing_max_density=max(pre_exit, key=lambda row: row["density"], default=None),
        minimum_support=min(rows, key=lambda row: row["support"]),
        maximum_density=max(rows, key=lambda row: row["density"]),
        minimum_internal_energy=min(rows, key=lambda row: row["internal_energy"]),
        last_saved_in_window=rows[-1],
    )


def plot(witnesses, output, stop_time, spacing):
    fig, axes = plt.subplots(4, 2, figsize=(10, 8), sharex=True, layout="constrained")
    for col, (key, witness) in enumerate(witnesses.items()):
        ax = axes[:, col]
        x, y = witness["initial_position"]
        label = {"minimum_final_support": "Minimum final sampled support",
                 "first_nonpositive_internal_energy": "First nonpositive sampled energy"}[key]
        ax[0].set_title(f"{label}\nInitial position ({x:.4f}, {y:.4f})")
        for wall in COLOURS:
            rows = witness[wall]["samples"]
            times = [row["time"] for row in rows]
            for axis, quantity, ylabel, scale in zip(
                ax, ("box_gap", "support", "density", "internal_energy"),
                ("Box gap / Δx", "Support / Δx", "Density", "Specific internal energy"),
                (spacing, spacing, 1, 1), strict=True,
            ):
                axis.plot(times, [row[quantity] / scale for row in rows], color=COLOURS[wall],
                          lw=1.3, label=wall if wall == "reflected" else "sampled (failed)")
                axis.set_ylabel(ylabel)
        ax[0].axhline(0, color="0.55", lw=0.8)
        if col == 0:
            ax[1].set_yscale("log")
            ax[1].set_yticks([0.2, 0.5, 1, 2, 4], labels=["0.2", "0.5", "1", "2", "4"])
            ax[1].yaxis.set_minor_formatter(NullFormatter())
            ax[2].set_yscale("log")
        ax[3].axhline(0, color="0.55", lw=0.8)
        first_exit = witness["sampled"]["complete_saved_history"]["first_saved_crossing"]
        for axis in ax:
            axis.axvline(stop_time, color="0.3", ls=":", lw=1)
            if first_exit:
                axis.axvline(first_exit["time"], color=COLOURS["sampled"], ls="--", lw=0.9)
            axis.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8, loc="best")
    axes[3, 0].set_xlabel("Time")
    axes[3, 1].set_xlabel("Time")
    fig.suptitle("Fine Sod-cylinder failure witnesses\n"
                 "Dashed marks first saved sampled crossing · dotted marks sampled run stop")
    fig.savefig(output / "sod-cylinder-failure.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampled", type=Path)
    parser.add_argument("reflected", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs = {wall: read_setup(getattr(args, wall), wall) for wall in COLOURS}
    spec = configs["sampled"]["spec"]
    for key in ("L", "nx", "n_h", "kernel", "supportMode", "integrationScheme", "precision", "tLimit"):
        if spec[key] != configs["reflected"]["spec"][key]:
            raise ValueError(f"Runs differ in {key}")
    message = re.search(r"non-finite velocities detected at step (\d+) \(t=([0-9.e+-]+)\); stopping\.",
                        (args.sampled / "run.log").read_text())
    if not message:
        raise ValueError("Expected the sampled run's non-finite velocity stop")
    stop_step, stop_time = int(message[1]), float(message[2])
    (sampled_path,) = args.sampled.glob("*/trajectory.h5")
    (reflected_path,) = args.reflected.glob("*/trajectory.h5")

    witnesses = {}
    with h5py.File(sampled_path) as sampled, h5py.File(reflected_path) as reflected:
        chosen = select(sampled)
        reflected_gas = reflected["combinedKinds"][:] == 0
        reflected_pos = reflected["combinedPositions"][:]
        matches = {}
        for name, (row, observation) in chosen.items():
            pos = sampled["combinedPositions"][row]
            (match,) = np.flatnonzero(reflected_gas & np.all(reflected_pos == pos, axis=1))
            for field in ("Masses", "Velocities", "Densities", "Supports"):
                if not np.array_equal(sampled[f"combined{field}"][row], reflected[f"combined{field}"][match]):
                    raise ValueError(f"Initial {field} differs for the gas at {pos}")
            matches[name] = int(match)
            witnesses[name] = dict(initial_position=pos.tolist(), sampled_selection_frame=observation)
        sampled_rows = {name: row for name, (row, _) in chosen.items()}
        for wall, archive, indices in (("sampled", sampled, sampled_rows), ("reflected", reflected, matches)):
            for name, history in trace(archive, indices, spec).items():
                witnesses[name][wall] = dict(
                    uid=int(archive["combinedUIDs"][indices[name]]),
                    complete_saved_history=describe(history, float("inf")),
                    before_sampled_stop=describe(history, stop_time), samples=history,
                )
    for witness in witnesses.values():
        before_crossing = witness["sampled"]["complete_saved_history"]["last_saved_before_crossing"]
        if before_crossing is not None:
            time = before_crossing["time"]
            witness["reflected_nearest_to_sampled_pre_crossing"] = min(
                witness["reflected"]["samples"], key=lambda row: abs(row["time"] - time)
            )

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "sod-cylinder-failure.json").open("w") as stream:
        json.dump(dict(
            sampled_run_status="stopped on non-finite velocities", sampled_stop_step=stop_step,
            sampled_stop_time_rounded=stop_time, spacing=spec["L"] / spec["nx"],
            witnesses=witnesses,
        ), stream, indent=2, allow_nan=False)
        stream.write("\n")
    plot(witnesses, args.output, stop_time, spec["L"] / spec["nx"])


if __name__ == "__main__":
    main()
