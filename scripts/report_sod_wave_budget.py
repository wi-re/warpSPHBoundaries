"""Measure the pre-interaction kinetic-energy budget in the periodic classic Sod strip."""
import argparse
import csv
import json
from math import comb, isclose
from pathlib import Path
import shlex
import sys

import h5py
import mpmath as mp
import numpy as np

from report_crk_live import MESHLESS_INTEGRATORS, planar_frame_mass
from report_crk_sod_failure import frames
from report_reflected_sod_cylinder import (
    AMBIENT_PRESSURE, COLOURS, GAMMA, KINETIC_RATE, SHOCK_SPEED,
    SOD_FIELDS, STAR_PRESSURE, plt,
)
from report_sod_dynamics import config

REGIONS = ("rear rest", "fan", "star", "shock band", "ahead")
CUTS = (("nominal", 0, 2), ("narrow", 0, 1), ("wide", 0, 4),
        ("back", -1, 2), ("forward", 1, 2))
FAN_CUTS = (("fan back", -1), ("fan forward", 1))
REVERSE_CUTS = (0, 1, 2)
TARGETS = (.03, .05, .10, .15, .24)
WINDOW = (.10, .24)
STATES = (GAMMA, 1., 1., 0., .125, AMBIENT_PRESSURE, 0.)


class SodEnergy:
    """Cumulative integral in the similarity coordinate of Maple 127."""

    def __init__(self):
        gamma = mp.mpf(7) / 5
        pressure = mp.mpf(str(STAR_PRESSURE))
        self.speed = mp.mpf(str(SHOCK_SPEED))
        self.u = (pressure - mp.mpf(1)/10) / (mp.mpf(1)/8 * self.speed)
        self.head = -mp.sqrt(gamma)
        self.rho3 = pressure**(1/gamma)
        self.rho4 = self.speed / (8 * (self.speed - self.u))
        self.tail = self.u - mp.sqrt(gamma * pressure / self.rho3)
        self.a = 2 / (gamma + 1)
        self.b = -(gamma - 1) / (2 * self.head)
        self.fan_end = self.fan_integral(self.u)
        if not isclose(float(self.primitive(self.speed)), KINETIC_RATE, rel_tol=2e-14):
            raise ValueError("Similarity integral disagrees with Maple 127's total")

    def fan_integral(self, u):
        # For gamma=7/5, rho_f = (1-b*u)^5 and dz = du/a.
        return mp.fsum(comb(5, k) * (-self.b)**k * u**(k + 3) / (k + 3)
                       for k in range(6)) / (2 * self.a)

    def primitive(self, z):
        if z <= self.head:
            return mp.mpf(0)
        if z < self.tail:
            return self.fan_integral(self.a * (z - self.head))
        left = min(z, self.u) - self.tail
        right = max(0, min(z, self.speed) - self.u)
        return self.fan_end + self.u**2 / 2 * (self.rho3 * left + self.rho4 * right)


def region_budget(cuts, energy, position, time, height, reference):
    integral = [reference.primitive(mp.mpf(float(cut)) / time) for cut in cuts]
    exact = np.array([float(2 * height * time * (b - a)) for a, b in zip(integral, integral[1:])])
    measured = np.bincount(np.searchsorted(cuts[1:-1], position, side="right"),
                           weights=energy, minlength=len(REGIONS))
    if not isclose(exact.sum(), 2 * height * time * KINETIC_RATE, rel_tol=2e-14):
        raise ValueError("Spatial cuts failed to cover the exact wave")
    return {name: dict(reference=float(e), measured=float(k), deficit_pct=float(100 * (e-k) / exact.sum()))
            for name, e, k in zip(REGIONS, exact, measured, strict=True)}


def reverse_wave(offset, mass, velocity, dx, impulse, exact_kinetic, star_velocity):
    rows = []
    for cut in REVERSE_CUTS:
        band = (offset > cut) & (offset <= 6)
        reverse = band & (velocity < 0)
        resolved = band & (velocity < -.01 * star_velocity)
        indices = np.flatnonzero(band)
        minimum = indices[np.argmin(velocity[band])] if indices.size else None
        momentum = float(-np.dot(mass[reverse], velocity[reverse]))
        kinetic = float(.5 * np.dot(mass[reverse], velocity[reverse]**2))
        rows.append(dict(
            inner_cut_dx=cut, outer_cut_dx=6, rows=int(band.sum()),
            band_mass=float(mass[band].sum()), negative_rows=int(reverse.sum()),
            negative_mass=float(mass[reverse].sum()), mass_below_minus_1pct_ustar=float(mass[resolved].sum()),
            minimum_v=float(velocity[minimum]) if minimum is not None else None,
            minimum_distance=float(offset[minimum] * dx) if minimum is not None else None,
            net_axial_momentum=float(np.dot(mass[band], velocity[band])),
            negative_momentum=momentum, negative_kinetic=kinetic, negative_momentum_pct=100 * momentum / impulse,
            negative_kinetic_pct=100 * kinetic / exact_kinetic))
    return rows


def analyze(folder, control, reference):
    spec, solver = control["spec"], control["solverConfig"]
    scheme, length = spec["scheme"], spec["L"]
    dx = length / (2 * spec["nx"])
    params = spec["params"]
    n_y = params["transverseSpacings"]
    height = n_y * dx
    quarter = length / 4
    latest = min(quarter / SHOCK_SPEED, -quarter / float(reference.head))
    if (control["case"] != "sod2d" or spec["dim"] != 2 or not spec["periodic"]
            or spec["samplingScheme"] != "regular" or params["equalMass"]
            or tuple(params[k] for k in SOD_FIELDS) != STATES
            or scheme not in MESHLESS_INTEGRATORS or solver["mode"] != scheme or solver["gamma"] != GAMMA
            or control["integrator"]["name"] != MESHLESS_INTEGRATORS[scheme]):
        raise ValueError(f"{folder}: require the registered classic periodic Sod strip")
    path, = folder.glob("*/trajectory.h5")
    with (folder / "accepted.csv").open(newline="") as stream:
        accepted = {float(r["t"]): float(r["kineticEnergy"]) for r in csv.DictReader(stream)}
    if (len(accepted) != control["execution"]["acceptedSteps"] + 1 or accepted.get(0) != 0
            or not np.isfinite(list(accepted)).all() or not np.isfinite(list(accepted.values())).all()
            or (np.diff(list(accepted)) <= 0).any() or min(accepted.values()) < 0):
        raise ValueError(f"{folder}: invalid accepted kinetic energy history")
    samples = []
    with h5py.File(path) as archive:
        initial_mass = archive["combinedMasses"][:].astype(float)
        initial = archive["combinedPositions"][:].astype(float)
        x, y = initial.T
        expected_mass = np.where(abs(x) < quarter, STATES[1], STATES[4]) * dx**2
        if (len(x) != 2 * spec["nx"] * n_y or np.any(archive["combinedKinds"][:])
                or np.any(archive["combinedVelocities"][:])
                or not np.allclose([x.min(), x.max(), y.min(), y.max()],
                                   [-(length-dx)/2, (length-dx)/2, -(height-dx)/2, (height-dx)/2])
                or not np.allclose(initial_mass, expected_mass, atol=0)
                or not np.allclose(archive["combinedSupports"][:], spec["n_h"] * dx, atol=0)):
            raise ValueError(f"{folder}: unexpected starting strip, masses or supports")
        for time, key in frames(archive):
            if time >= latest:
                break
            saved_pos = archive["positions"][key][:]
            pos = saved_pos.astype(float)
            vel = archive["velocities"][key][:].astype(float)
            mass = planar_frame_mass(archive, key, initial_mass, scheme)
            if (pos.shape != initial.shape or vel.shape != initial.shape
                    or not np.isfinite(pos).all() or not np.isfinite(vel).all()
                    or np.max(abs(pos[:, 0])) > length * (.5 + np.finfo(saved_pos.dtype).eps)):
                raise ValueError(f"{path}: invalid saved state in {key}")
            x = pos[:, 0]
            outward = np.where(x < 0, -vel[:, 0], vel[:, 0])
            position = abs(x) - quarter
            energy = .5 * mass * np.sum(vel**2, axis=1)
            kinetic = float(energy.sum())
            exact_kinetic = 2 * height * time * KINETIC_RATE
            if time not in accepted or not isclose(kinetic, accepted[time], rel_tol=2e-6, abs_tol=1e-12):
                raise ValueError(f"{path}: saved and accepted kinetic energies disagree in {key}")
            head, tail = time * float(reference.head), time * float(reference.tail)
            front = time * SHOCK_SPEED
            partitions = {}
            for label, shift, width in CUTS:
                lo = max(tail, front + (shift - width) * dx)
                hi = min(quarter, front + (shift + width) * dx)
                partitions[label] = region_budget(
                    [-quarter, head, tail, lo, hi, quarter], energy, position, time, height, reference)
            lo, hi = max(tail, front - 2*dx), min(quarter, front + 2*dx)
            for label, shift in FAN_CUTS:
                cut = np.clip(tail + shift * dx, head, lo)
                partitions[label] = region_budget(
                    [-quarter, head, cut, lo, hi, quarter], energy, position, time, height, reference)
            exact_right = height * time * (1 - AMBIENT_PRESSURE)
            right = float(np.dot(mass[x > 0], vel[x > 0, 0]))
            samples.append(dict(
                time=time, frame=key, reference_kinetic=exact_kinetic, measured_kinetic=kinetic,
                total_deficit_pct=100 * (exact_kinetic - kinetic) / exact_kinetic,
                reference_right_momentum=exact_right, right_momentum=right,
                right_momentum_error_pct=100 * (right - exact_right) / exact_right,
                transverse_kinetic_pct=float(50 * np.dot(mass, vel[:, 1]**2) / exact_kinetic),
                mass=float(mass.sum()), min_cell_mass=float(mass.min()), partitions=partitions,
                reverse=reverse_wave((position - front) / dx, mass, outward, dx, 2 * exact_right,
                                     exact_kinetic, float(reference.u))))
    if not samples or samples[-1]["time"] < TARGETS[-1] - spec["exportInterval"]:
        raise ValueError(f"{folder}: incomplete trajectory")
    clock = np.array(list(accepted))[1:]
    kinetic = np.array(list(accepted.values()))[1:]
    if clock[0] > TARGETS[0] or clock[-1] < TARGETS[-1]:
        raise ValueError(f"{folder}: accepted clock does not bracket comparison times")
    deficits = np.interp(TARGETS, clock, 100 * (1 - kinetic / (2 * height * clock * KINETIC_RATE)))
    return dict(source=str(folder), trajectory=str(path), scheme=scheme, order=solver["order"],
                spacing=dx, height=height, samples=samples, cfl=solver["cfl"],
                accepted_deficit_pct=dict(zip(TARGETS, deficits, strict=True)))


def matched(controls):
    fields = ("dim", "L", "periodic", "samplingScheme", "params", "n_h", "kernel", "integrationScheme",
              "supportMode", "precision", "dt", "adaptiveDt", "cflFactor", "minDt", "maxDt")
    spec, solver = controls[0]["spec"], controls[0]["solverConfig"]
    baseline = {k: v for k, v in solver.items() if k not in ("mode", "order")}
    for control in controls[1:]:
        if (any(control["spec"][key] != spec[key] for key in fields)
                or {k: v for k, v in control["solverConfig"].items() if k not in ("mode", "order")} != baseline):
            raise ValueError("Comparison requires matched sampling, solver and timestepping settings")


def run_label(run, include_scheme=True):
    prefix = f"{run['scheme']}  " if include_scheme else ""
    return f"{prefix}O{run['order']}, Δx = {run['spacing']:g}"


def plot(runs, output):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharex=True, sharey=True, layout="constrained")
    colours = ("#a2a5ac", "#167864", "#32519d", "#bf5923", "#8e4781")
    for ax, run in zip(axes.flat, runs, strict=True):
        samples = [s for s in run["samples"] if s["time"] >= .025]
        times = [s["time"] for s in samples]
        ax.plot(times, [s["total_deficit_pct"] for s in samples], color="#20242a", label="Total", lw=2.2)
        for name, colour in zip(REGIONS, colours, strict=True):
            ax.plot(times, [s["partitions"]["nominal"][name]["deficit_pct"] for s in samples],
                    lw=1.45, label=name.capitalize(), color=colour)
        ax.plot(times, [sum(s["partitions"]["nominal"][r]["deficit_pct"] for r in ("fan", "star"))
                        for s in samples], lw=1.45, ls="--", label="Fan + star", color="#6240a8")
        ax.set_title(run_label(run))
        ax.axhline(0, color="0.45", lw=.7)
        ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.supxlabel("Time")
    fig.supylabel("Kinetic energy deficit (% of exact total)")
    fig.suptitle("Periodic Sod kinetic energy by region")
    fig.savefig(output / "kinetic.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey="row", layout="constrained")
    for run in runs:
        col = 0 if run["scheme"] == "MFM" else 1
        colour = COLOURS[run["scheme"]] if run["spacing"] == max(r["spacing"] for r in runs) else "#44415e"
        style = "-" if run["order"] == 2 else "--"
        samples = [s for s in run["samples"] if s["time"] >= .025]
        times = [s["time"] for s in samples]
        for i, field in enumerate(("minimum_v", "negative_momentum_pct")):
            axes[i, col].plot(times, [s["reverse"][0][field] for s in samples], color=colour, ls=style,
                              label=run_label(run, include_scheme=False))
        axes[0, col].set_title(run["scheme"])
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.axhline(0, color="0.45", lw=.7)
    for ax in axes[0]:
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("Minimum outward velocity")
    axes[1, 0].set_ylabel("Reverse momentum (% of exact outward)")
    fig.supxlabel("Time")
    fig.suptitle("Reverse motion within six spacings ahead of the exact shock")
    fig.savefig(output / "reverse.png", dpi=150)
    plt.close(fig)


def write_report(runs, output, timestep):
    parts = ["# Periodic Sod wave budget", "",
             "The [Maple 127 profile](../../../maple/127_crk_applications.mpl) is integrated over the same "
             "spatial bins used for the saved centres. "
             "The folded coordinate is $|x|-L/4$. The exact profile includes both waves and the run's strip height. "
             "The height halves at each refinement. Both velocity components enter kinetic energy. MFV uses "
             "the accepted masses and MFM keeps its fixed parcel masses. Each scheme uses its standard "
             "integrator at both reconstruction orders. Positive entries are deficits.", "",
             "The exact fan tail divides fan and star. Both constant states on either side of the contact "
             "are in the star region up to the shock band. The nominal band extends two initial spacings "
             "around the exact shock. Each sample uses the nearest saved frame. The right-side momentum error "
             "uses the axial momentum of centres at $x>0$ relative to $0.9Ht$.", "",
             "![Kinetic-energy budget](kinetic.png)", "",
             "| Run | Saved time | Total % | Rear rest % | Fan % | Star % | Shock band % | Ahead % | Right momentum error % |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        for target in TARGETS:
            row = min(run["samples"], key=lambda s: abs(s["time"] - target))
            data = [row["total_deficit_pct"], *(row["partitions"]["nominal"][r]["deficit_pct"] for r in REGIONS),
                    row["right_momentum_error_pct"]]
            parts.append(f"| {run_label(run)} | {row['time']:.6f} | " + " | ".join(f"{v:+.3f}" for v in data) + " |")
    parts.extend(["", "## Sensitivity to the wave cuts", "",
                  "Ranges span the medians over saved frames from 0.10 to 0.24 for shock half-widths of "
                  "one, two and four spacings and the nominal half-width shifted one spacing in either direction. "
                  "For fan and star the sweep also shifts the fan-tail cut by one spacing in either direction. "
                  "Centres crossing that cut can move the same error between the fan and star. "
                  "Every entry is a percentage of exact total kinetic energy.", "",
                  "| Run | Fan range % | Star range % | Fan + star range % | Shock band range % | Shock band + ahead range % |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for run in runs:
        samples = [s for s in run["samples"] if WINDOW[0] <= s["time"] <= WINDOW[1]]
        values = []
        labels = [label for label, _, _ in CUTS] + [label for label, _ in FAN_CUTS]
        for names in (("fan",), ("star",), ("fan", "star"), ("shock band",), ("shock band", "ahead")):
            medians = [np.median([sum(s["partitions"][label][name]["deficit_pct"] for name in names)
                                  for s in samples]) for label in labels]
            values.append(f"{min(medians):+.3f} to {max(medians):+.3f}")
        parts.append(f"| {run_label(run)} | " + " | ".join(values) + " |")
    parts.extend(["", "## Reverse wave ahead of the exact shock", "",
                  "Each minimum uses the outward velocity relative to its diaphragm. Reverse momentum sums "
                  "only the negative contributions, then takes their magnitude and divides by $2Ht(p_L-p_R)$. "
                  "Reverse kinetic energy uses the axial velocity from those same rows, divided by exact total "
                  "kinetic energy. Medians use the same 0.10 to 0.24 window. The outer edge remains six spacings "
                  "ahead as the inner cut moves by zero, one or two spacings.", "",
                  "![Reverse motion](reverse.png)", "",
                  "| Run | Inner cut / Δx | Minimum velocity | Distance at minimum | Reverse momentum % | "
                  "Reverse energy % | Mass with $v_{out}<-0.01u_*$ |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for run in runs:
        for i in REVERSE_CUTS:
            measures = [s["reverse"][i] for s in run["samples"] if WINDOW[0] <= s["time"] <= WINDOW[1]]
            values = [np.median([m[field] for m in measures if m[field] is not None]) for field in (
                "minimum_v", "minimum_distance", "negative_momentum_pct", "negative_kinetic_pct",
                "mass_below_minus_1pct_ustar")]
            parts.append(f"| {run_label(run)} | {i} | " + " | ".join(f"{v:.5g}" for v in values) + " |")
    if timestep:
        parts.extend(["", "## Timestep sensitivity", "",
                      "Coarse second-order controls with the solver CFL factor halved. Energy deficits "
                      "interpolate accepted errors to each time. Minimum velocities are medians from "
                      "the same saved-frame interval and six-spacing window as above.", "",
                      "| Scheme | CFL | Deficit at .05 (%) | At .10 (%) | At .24 (%) | Minimum velocity |",
                      "|---|---:|---:|---:|---:|---:|"])
        for run in timestep:
            v = np.median([s["reverse"][0]["minimum_v"] for s in run["samples"] if .10 <= s["time"] <= .24])
            values = " | ".join(f"{run['accepted_deficit_pct'][t]:.4f}" for t in (.05, .10, .24))
            parts.append(f"| {run['scheme']} | {run['cfl']} | {values} | {v:.5f} |")
    parts.extend(["", "[Per-frame measurements and run paths](budget.json)", "",
                  "```sh", shlex.join(["python", "-B", *sys.argv]), "```", ""])
    (output / "README.md").write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--half-cfl", nargs=2, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = [config(path) for path in args.runs]
    matched(controls)
    with mp.workdps(40):
        reference = SodEnergy()
        runs = [analyze(path, control, reference) for path, control in zip(args.runs, controls, strict=True)]
    runs.sort(key=lambda r: (r["scheme"], -r["order"], -r["spacing"]))
    keys = {(r["scheme"], r["order"], r["spacing"]) for r in runs}
    sizes = {r["spacing"] for r in runs}
    if (len(runs) != 8 or len(sizes) != 2 or min(sizes) * 2 != max(sizes)
            or keys != {(s, o, dx) for s in ("MFM", "MFV") for o in (1, 2) for dx in sizes}):
        raise ValueError("Need one trajectory per scheme, reconstruction order and spacing")
    args.output.mkdir(parents=True, exist_ok=True)
    timestep = []
    if args.half_cfl:
        coarse = {r["scheme"]: r for r in runs if r["order"] == 2 and r["spacing"] == max(sizes)}
        for folder in args.half_cfl:
            control = config(folder)
            full = coarse.pop(control["spec"]["scheme"])
            solver = control["solverConfig"]
            original = config(Path(full["source"]))
            if (control["spec"]["nx"] != original["spec"]["nx"]
                    or solver != dict(original["solverConfig"], cfl=full["cfl"]/2)):
                raise ValueError(f"{folder}: expected the same method with half CFL")
            matched([original, dict(control, solverConfig=original["solverConfig"])])
            with mp.workdps(40):
                timestep.extend([full, analyze(folder, control, reference)])
    result = dict(regions=REGIONS, shock_cuts=CUTS, fan_cuts=FAN_CUTS, kinetic_rate=KINETIC_RATE,
                  shock_speed=SHOCK_SPEED, star_pressure=STAR_PRESSURE, star_velocity=float(reference.u),
                  fan_head_speed=float(reference.head), fan_tail_speed=float(reference.tail), runs=runs,
                  half_cfl=timestep[1::2])
    (args.output / "budget.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(runs, args.output)
    write_report(runs, args.output, timestep)


if __name__ == "__main__":
    main()
