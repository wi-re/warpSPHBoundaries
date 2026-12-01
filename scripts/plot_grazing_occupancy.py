"""Compare the exact grazing reduction with the existing Wendland6 edge cuts."""

import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
import subprocess

from check_straight_moments import ROOT


def maple_terms(samples, maple, output):
    source = [
        'read "maple/moment_reference.mpl":',
        'read "maple/grazing_occupancy.mpl":',
        'Digits := 160:',
        'C := profiles["Wendland6"][1]:',
        'P := (7+63*r+237*r^2+453*r^3+384*r^4)/156:',
        'H := (1-r)^9*P:',
        'report := proc(d,lo,hi)',
        '  local a,c,q,s0,s1,z0,z1,parts,truth,scale,limit,endpoint_factor,v;',
        '  a := abs(d); c := sqrt((1-a)*(1+a)); q := (1-a)/(1+a);',
        '  s0 := max(lo,-c); s1 := min(hi,c);',
        '  if is(s0>=s1) then printf("MISS\\n"); return end if;',
        '  z0 := s0/((sqrt(a^2+s0^2)+a)*sqrt(q));',
        '  z1 := s1/((sqrt(a^2+s1^2)+a)*sqrt(q));',
        '  parts := C *~ OccupancyCap:-Terms(d,lo,hi,1,H,r);',
        '  truth := MomentReference:-OccupancyFlux(d,lo,hi,"Wendland6");',
        '  if abs(evalf(add(v,v in parts)-truth))>10^(-125) then error "cap mismatch" end if;',
        '  scale := 2*sqrt(q)*(1-a)^9;',
        '  limit := C*OccupancyCap:-PolynomialLimit(9,subs(r=1,P),z0,z1);',
        '  if is(s0>0) then',
        '    endpoint_factor := (z1-z0)*((1-z0)*(1+z0))^9;',
        '    scale := scale*endpoint_factor; limit := limit/endpoint_factor;',
        '  end if;',
        '  printf("ROW %.55e %.55e %.55e",evalf(truth),evalf(scale),evalf(limit));',
        '  for v in parts do printf(" %.55e",evalf(v)) end do;',
        '  printf("\\n");',
        'end proc:',
    ]
    for sample in samples:
        coords = (sample["height"], -sample["x"], sample["upper"])
        source.append("report(" + ",".join(str(Fraction(x)) for x in coords) + "):")
    program = output / "reference.mpl"
    program.write_text("\n".join(source + ["quit:"]) + "\n")
    result = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT, capture_output=True, text=True)
    log = output / "maple.log"
    log.write_text(result.stdout + result.stderr)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith(("ROW ", "MISS"))]
    if result.returncode or "Error," in (result.stdout + result.stderr) or len(rows) != len(samples):
        raise RuntimeError(f"Incomplete Maple reduction. See {log}")
    hits, components = [], []
    for sample, row in zip(samples, rows, strict=True):
        if row[0] == "ROW":
            exact, scale, limit, *terms = map(float, row[1:])
            if len(terms) != 14:
                raise ValueError("Expected fourteen elementary terms for Wendland6")
            sample.update(maple=exact, scale=scale, polynomial_limit=limit,
                          condition=sum(abs(t) for t in terms)/abs(exact))
            hits.append(sample)
            components.append(terms)
    return hits, components


def sum_rounded_terms(components):
    """Round the already exact Maple terms separately and add at FP32."""
    import warp as wp

    @wp.kernel(enable_backward=False)
    def sum_terms(terms: wp.array2d(dtype=wp.float32), sums: wp.array(dtype=wp.float32)):
        i = wp.tid()
        total = wp.float32(0)
        for j in range(terms.shape[1]):
            total += terms[i, j]
        sums[i] = total

    inputs = wp.array(components, dtype=wp.float32, device="cpu")
    sums = wp.empty(len(components), dtype=wp.float32, device="cpu")
    wp.launch(sum_terms, len(components), inputs=[inputs], outputs=[sums], device="cpu")
    return sums.list()


def plot(rows, output):
    os.environ.setdefault("MPLCONFIGDIR", str(output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained", sharex=True)
    axes[1, 1].sharey(axes[1, 0])
    for column, (cut, title) in enumerate((("full", "Complete chord"), ("partial", "Clipped near the edge endpoint"))):
        samples = [r for r in rows if r["cut"] == cut]
        distance = [abs(r["height"]) for r in samples]
        ax = axes[0, column]
        ax.plot(distance, [abs(r["maple"])/r["scale"] for r in samples], color="#174363", lw=2,
                label="Exact, after extracting the small factors")
        ax.plot(distance, [r["polynomial_limit"] for r in samples], color="#0c7a67", ls="--",
                label="Grazing-limit polynomial on the same interval")
        ax.set(title=f"{title} · x/h = {samples[0]['x']:g}", ylabel="Scaled flux magnitude")
        ax.legend(fontsize=8)
        ax = axes[1, column]
        ax.semilogy(distance, [r["recurrence_error"] for r in samples], color="#ab4236", lw=1,
                    label="Current FP32 recurrence")
        ax.semilogy(distance, [r["rounded_terms_error"] for r in samples], color="#634394", lw=1,
                    label="Exact cap terms rounded and summed at FP32")
        ax.semilogy(distance, [2**-24*r["condition"] for r in samples], color="#33383a", ls=":",
                    label="Condition number × FP32 unit roundoff")
        ax.axhline(1, color="#82909a", lw=0.7)
        ax.set(xlabel="Wall distance |d|/h", ylabel="Relative error or amplification estimate")
        ax.legend(fontsize=8, loc="upper left")
        for ax in axes[:, column]:
            ax.axvline(0.875, color="#82909a", lw=0.8, ls="--")
            ax.grid(alpha=0.16)
    fig.suptitle("Wendland6 grazing flux on the same long edge · dashed guide at |d|/h = 0.875")
    fig.savefig(output / "grazing-cap-conditioning.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True, help="FP32 L/h=8 occupancy field archive")
    parser.add_argument("--maple", default="maple")
    parser.add_argument("--output", type=Path, default=ROOT / "results/straight-moments/occupancy-cap")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve() / "warp-cache"))
    import numpy as np

    with np.load(args.fields) as data:
        if float(data["length"]) != 8:
            raise ValueError("Use the saved long-edge occupancy grid")
        x, y, upper, field = data["x"], data["y"], data["upper"], data["occupancy-Wendland6"]
        samples = []
        for cut, position in (("full", 6.625), ("partial", -0.125)):
            column = np.flatnonzero(x == position).item()
            samples.extend(dict(cut=cut, x=float(x[column]), height=float(y[i]), upper=float(upper[column]),
                                recurrence=float(field[i, column]))
                           for i in np.flatnonzero((y > -1) & (y <= -0.65)))
    rows, components = maple_terms(samples, args.maple, args.output)
    for row, rounded in zip(rows, sum_rounded_terms(components), strict=True):
        row.update(rounded_terms=rounded,
                   recurrence_error=abs(row["recurrence"]-row["maple"])/abs(row["maple"]),
                   rounded_terms_error=abs(rounded-row["maple"])/abs(row["maple"]))
    with (args.output / "cap-conditioning.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.output)
    print(args.output / "grazing-cap-conditioning.png")


if __name__ == "__main__":
    main()
