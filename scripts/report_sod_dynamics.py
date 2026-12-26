"""Compare two reflected cylinder reports to four periodic double Sod controls."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from report_crk_sod_failure import frames
from report_reflected_sod_cylinder import COLOURS, KINETIC_RATE, MATCH, MESHLESS_INTEGRATORS, SHOCK_SPEED, SOD_FIELDS, plt


def config(folder):
    return json.loads((folder / "resolved.json").read_text())


def periodic_trace(folder, wall):
    """Normalize the two mirrored periodic shocks by their combined height."""
    control = config(folder)
    spec, base = control["spec"], wall["spec"]
    params = spec["params"]
    match = ("scheme", "dim", "L", "n_h", "precision", "kernel", "supportMode", "adaptiveDt", "cflFactor")
    if (control["case"] != "sod2d" or not spec["periodic"] or params["equalMass"]
            or any(spec[k] != base[k] for k in match)
            or any(params[k] != base["params"][k] for k in SOD_FIELDS)
            or control["solverConfig"] != wall["solverConfig"]
            or control["integrator"]["name"] != wall["integrator"]["name"]):
        raise ValueError(f"{folder}: unmatched double Sod control")
    length = spec["L"]
    dx = length / (2 * spec["nx"])
    height = params["transverseSpacings"] * dx
    path, = folder.glob("*/trajectory.h5")
    with h5py.File(path) as archive:
        x, y = archive["combinedPositions"][:].T
        density = np.where(abs(x) < length / 4, params["left_rho"], params["right_rho"])
        if (len(x) != 2 * spec["nx"] * params["transverseSpacings"]
                or np.any(archive["combinedKinds"][:]) or np.any(archive["combinedVelocities"][:])
                or not np.allclose([np.ptp(x), np.ptp(y)], [length-dx, height-dx])
                or not np.allclose(archive["combinedMasses"][:], density * dx**2, atol=0)
                or not np.allclose(archive["combinedSupports"][:], spec["n_h"] * dx, atol=0)):
            raise ValueError(f"{folder}: unexpected starting strip, masses or supports")
    # Meshless runs have no viscosity switch. Read physical fields only.
    with (folder / "accepted.csv").open(newline="") as stream:
        t, kinetic, total = np.array([[float(r[k]) for k in ("t", "kineticEnergy", "totalEnergy")]
                                      for r in csv.DictReader(stream)]).T
    if (len(t) != control["execution"]["acceptedSteps"] + 1 or t[0] != 0 or kinetic[0] != 0
            or not np.isfinite([t, kinetic, total]).all() or (np.diff(t) <= 0).any()
            or (kinetic < 0).any() or total[0] <= 0):
        raise ValueError(f"{folder}: invalid accepted history")
    valid = (t > 0) & (t < length / (4 * SHOCK_SPEED))
    return dict(source=str(folder), spacing=dx, height=height, time=t[valid].tolist(),
                kinetic_error_pct=(100*(kinetic[valid]/(2*height*KINETIC_RATE*t[valid])-1)).tolist(),
                peak_energy_change=float(np.max(abs(total/total[0]-1))))


def sample(t, values, targets):
    if t[0] > min(targets) or t[-1] < max(targets):
        raise ValueError("Comparison requires observations bracketing every target")
    return np.interp(targets, t, values)


def incident_undershoot(folder, dx):
    """Measure the right-moving shock's leading undershoot away from the obstacle."""
    spec = config(folder)["spec"]
    length = spec["L"]
    periodic = spec["periodic"]
    origin = length * (.25 if periodic else .3)
    path, = folder.glob("*/trajectory.h5")
    samples = []
    with h5py.File(path) as archive:
        gas = archive["combinedKinds"][:] == 0
        for t, key in frames(archive):
            if not .10 <= t < .241:
                continue
            x, y = archive["positions"][key][gas].astype(float).T
            vx = archive["velocities"][key][gas, 0].astype(float)
            z = (x - origin - SHOCK_SPEED*t)/dx
            # The off-axis strip avoids the cylinder and stays more than
            # three nominal supports from the channel walls on the coarse grid.
            strip = np.ones_like(x, dtype=bool) if periodic else (abs(y) > .125*length) & (abs(y) < .175*length)
            ahead = strip & (z > 0) & (z <= 6)
            if not np.any(ahead) or not np.isfinite(vx[ahead]).all():
                raise ValueError(f"{folder}: missing or invalid incident wave samples")
            i = np.flatnonzero(ahead)[np.argmin(vx[ahead])]
            samples.append(dict(time=t, minimum=float(vx[i]), offset_dx=float(z[i]),
                                rows=int(ahead.sum()), reverse_rows=int((vx[ahead] < 0).sum())))
    if not samples:
        raise ValueError(f"{folder}: no samples in the incident wave interval")
    return dict(source=str(folder), spacing=dx, samples=samples,
                median_minimum=float(np.median([r["minimum"] for r in samples])),
                median_offset_dx=float(np.median([r["offset_dx"] for r in samples])))


def plot_undershoot(base, refined, controls, dx, output):
    """Separate front phase within one cell from a persistent sign error."""
    traces = {}
    for scheme, run in base.items():
        traces[scheme] = incident_undershoot(Path(run["source"]), dx)
        if scheme in controls:
            traces[scheme + " fine"] = incident_undershoot(Path(refined[scheme]["source"]), dx/2)
            for spacing, control in controls[scheme].items():
                name = scheme + " periodic" + (" fine" if spacing == dx/2 else "")
                traces[name] = incident_undershoot(Path(control["source"]), spacing)
    (output / "incident.json").write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for name in COLOURS:
        rows = traces[name]["samples"]
        ax.plot([r["time"] for r in rows], [r["minimum"] for r in rows], color=COLOURS[name],
                lw=1.6, label=name, ls="--" if name in controls else "-")
    for i, name in enumerate(controls):
        for j, suffix in enumerate(("", " periodic", " fine", " periodic fine")):
            values = [r["minimum"] for r in traces[name+suffix]["samples"]]
            x = j + (i-.5)*.22
            bx.plot([x, x], [min(values), max(values)], color=COLOURS[name], lw=2)
            bx.scatter(x, np.median(values), color=COLOURS[name], s=55, label=name if j == 0 else None)
    ax.set(title="Ahead of the incident shock", xlabel="Time", ylabel="Minimum axial velocity")
    bx.set(title="Median and range over saved times", ylabel="Minimum axial velocity",
           xticks=range(4), xticklabels=["Channel\n0.010", "Periodic\n0.010", "Channel\n0.005", "Periodic\n0.005"],
           xlabel="Geometry and initial spacing")
    for axis in (ax, bx):
        axis.grid(alpha=.2)
        axis.axhline(0, color="0.35", lw=.9)
        axis.legend(ncol=2, fontsize=9)
    fig.savefig(output / "incident.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("refined", type=Path)
    parser.add_argument("periodic", nargs=4, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads(args.baseline.read_text())
    base = summary["runs"]
    fine = json.loads(args.refined.read_text())
    dx = summary["spacing"]
    schemes = tuple(MESHLESS_INTEGRATORS)
    if set(base) != set(COLOURS) or set(fine["runs"]) != set(schemes) or fine["spacing"] != dx/2:
        raise ValueError("Need seven baseline runs and both meshless runs at half spacing")
    controls = {s: {} for s in schemes}
    for folder in args.periodic:
        scheme = config(folder)["spec"]["scheme"]
        wall = config(Path(base[scheme]["source"]))
        trace = periodic_trace(folder, wall)
        spacing = trace["spacing"]
        if spacing not in (dx, dx/2) or spacing in controls[scheme]:
            raise ValueError(f"{folder}: require one control per meshless scheme and spacing")
        controls[scheme][spacing] = trace
        refined = config(Path(fine["runs"][scheme]["source"]))
        if (refined["solverConfig"] != wall["solverConfig"] or any(
                refined["spec"][k] != wall["spec"][k] for k in MATCH if k not in ("nx", "tLimit"))):
            raise ValueError("Unmatched refined cylinder run")
    times = np.array([.03, .05, .1, .15, .24])
    grid = np.linspace(.025, times[-1], 300)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    energy, gap, *lower = axes.flat
    records = []
    bands = [[], []]
    for scheme, run in base.items():
        channel = [r for r in run["sparse_samples"] if r["planar"]]
        t = [r["time"] for r in channel]
        values = [[r["planar"]["kinetic_error_pct"] for r in channel], [r["box"]["gap_dx"] for r in channel]]
        for ax, band, field in zip((energy, gap), bands, values, strict=True):
            curve = sample(t, field, grid)
            if scheme in schemes:
                ax.plot(grid, curve, label=scheme, color=COLOURS[scheme], lw=2.2)
            else:
                band.append(curve)
        if scheme not in schemes:
            records.append(dict(scheme=scheme, spacing=dx, channel_pct=sample(t, values[0], times).tolist()))
    for ax, band in zip((energy, gap), bands, strict=True):
        ax.fill_between(grid, np.min(band, axis=0), np.max(band, axis=0), color="#d5dce4",
                        label="Five SPH schemes", zorder=0)
    for ax, scheme in zip(lower, schemes, strict=True):
        for spacing, run, colour in ((dx, base[scheme], COLOURS[scheme]), (dx/2, fine["runs"][scheme], "#44415e")):
            control = controls[scheme][spacing]
            frames = [r for r in run["sparse_samples"] if r["planar"]]
            t = [r["time"] for r in frames]
            full = [r["planar"]["kinetic_error_pct"] for r in frames]
            mid = [r["planar"]["centre_kinetic_error_pct"] for r in frames]
            pt, pk = control["time"], control["kinetic_error_pct"]
            ax.plot(grid, sample(t, full, grid), color=colour, lw=2, label=f"Channel   Δx = {spacing:g}")
            ax.plot(grid, sample(pt, pk, grid), color=colour, ls="--", lw=1.5, label=f"Periodic   Δx = {spacing:g}")
            ax.scatter(times, sample(t, mid, times), s=40, edgecolor=colour, facecolor="white", zorder=3,
                       label="Channel centre" if spacing == dx else None)
            records.append(dict(scheme=scheme, spacing=spacing, channel_pct=sample(t, full, times).tolist(),
                                centre_pct=sample(t, mid, times).tolist(), periodic_pct=sample(pt, pk, times).tolist(),
                                box_gap_dx=sample(t, [r["box"]["gap_dx"] for r in frames], times).tolist(),
                                first_outside_time=run["box"]["first_negative_accepted_time"]))
        ax.set_title(f"{scheme}  ·  Effect of removing the walls and halving Δx")
    energy.set_title("Gas kinetic energy before impact")
    gap.set_title("Closest gas centre to the outer box")
    for ax in axes.flat:
        ax.set(xlabel="Time", xlim=(grid[0], grid[-1]),
               ylabel="Signed clearance / Δx" if ax is gap else "Kinetic energy error (%)")
        ax.grid(alpha=.2)
        ax.axhline(0, color="0.35", lw=.9)
        ax.legend(fontsize=9)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "dynamics.png", dpi=165)
    plt.close(fig)
    plot_undershoot(base, fine["runs"], controls, dx, args.output)
    comparison = dict(times=times.tolist(), records=records, controls=controls,
                      baseline_source=str(args.baseline), refined_source=str(args.refined))
    (args.output / "matched.json").write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
