"""Compare Wendland6 occupancy on grazing cuts or the whole edge grid."""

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


def check_enclosure(rows, args):
    os.environ["warpSPHCore_PRECISION"] = args.precision
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from straight_moments.grazing_enclosure import grazing_enclosure, radial_coefficients

    count = len(rows)
    charts = wp.array([[r["height"], -r["x"], r["upper"]] for r in rows], dtype=scalar_t, device=args.device)
    table = wp.array(radial_coefficients(), dtype=wp.int32, device=args.device)
    values = wp.empty((count, 3), dtype=scalar_t, device=args.device)
    wp.launch(grazing_enclosure, count, inputs=[charts, table], outputs=[values], device=args.device)
    for row, (limit, lower, omitted) in zip(rows, values.numpy().tolist(), strict=True):
        exact = abs(row["maple"])
        exact_limit = row["scale"] * row["polynomial_limit"]
        row.update(positive_polynomial_limit=limit, positive_lower=lower, omitted_upper=omitted,
                   limit_error=abs(limit-exact_limit)/exact_limit,
                   lower_error=abs(lower-exact)/exact, relative_omitted_bound=omitted/exact)


def plot_enclosure(rows, args):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained", sharex=True, sharey="row")
    for j, cut in enumerate(("full", "partial")):
        samples = [r for r in rows if r["cut"] == cut]
        distance = [abs(r["height"]) for r in samples]
        ax = axes[0, j]
        ax.semilogy(distance, [abs(r["maple"]) for r in samples], color="#203f5b", lw=2, label="Maple exact flux")
        ax.semilogy(distance, [r["positive_lower"] for r in samples], color="#278878", ls="--",
                    label="Positive lower polynomial")
        ax.semilogy(distance, [abs(r["recurrence"]) for r in samples], color="#bc5845", lw=1,
                    label="Original FP32 recurrence magnitude")
        ax.set(title=f"{cut.capitalize()} chord · x/h = {samples[0]['x']:g}", ylabel="Flux magnitude")
        ax.legend(fontsize=8)
        ax = axes[1, j]
        ax.semilogy(distance, [r["relative_omitted_bound"] for r in samples], color="#7e7e82", ls=":",
                    label="Upper bound on omitted terms")
        ax.semilogy(distance, [r["lower_error"] for r in samples], color="#278878", lw=1.5,
                    label="Measured lower-polynomial error")
        ax.semilogy(distance, [r["limit_error"] for r in samples], color="#455b84", lw=1,
                    label="Error evaluating the polynomial limit")
        ax.set(xlabel="Wall distance |d|/h", ylabel="Relative error or bound")
        ax.legend(fontsize=8)
        for ax in axes[:, j]:
            ax.axvline(0.875, color="#8b8b8b", ls="--", lw=0.7)
            ax.grid(alpha=0.16)
    fig.suptitle(f"Wendland6 positive grazing calculation · {args.device} {args.precision} · fixed eight terms")
    fig.savefig(args.output / "grazing-enclosure.png", dpi=150)
    plt.close(fig)


def measure_domain(x, y, upper, args):
    os.environ["warpSPHCore_PRECISION"] = args.precision
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from straight_moments.grazing_enclosure import enclosure_grid, radial_coefficients

    coordinates = [wp.array(axis, dtype=scalar_t, device=args.device) for axis in (x, y, upper)]
    table = wp.array(radial_coefficients(), dtype=wp.int32, device=args.device)
    shape = (len(y), len(x))
    flux = wp.empty(shape, dtype=scalar_t, device=args.device)
    bound = wp.empty_like(flux)
    wp.launch(enclosure_grid, shape, inputs=[*coordinates, table], outputs=[flux, bound], device=args.device)
    return flux.numpy(), bound.numpy()


def check_domain_spots(x, y, upper, reference, old, new, length, args):
    import numpy as np

    spots = {}
    for name, value in (("recurrence peak", old), ("eight-term peak", new)):
        error = np.abs(value.astype(np.float64) - reference)
        error[reference == 0] = 0
        spots[name] = np.unravel_index(error.argmax(), error.shape)
    spots["partial grazing"] = (np.argmin(abs(y+0.875)), np.argmin(abs(x+0.125)))
    if length == 8:
        spots["drivenSquare 13491"] = (np.argmin(abs(y+0.875)), np.argmin(abs(x-6.625)))
    samples = [dict(sample=name, x=float(x[j]), height=float(y[i]), upper=float(upper[j]),
                    dense_reference=float(reference[i, j]), recurrence=float(old[i, j]),
                    eight_term=float(new[i, j])) for name, (i, j) in spots.items()]
    rows, _ = maple_terms(samples, args.maple, args.output)
    if len(rows) != len(samples) or not all(r["maple"] == r["dense_reference"] for r in rows):
        raise RuntimeError("Dense reference disagrees with the direct Maple spot check")
    with (args.output / "domain-spots.csv").open("w", newline="") as stream:
        columns = ("sample", "x", "height", "upper", "maple", "dense_reference", "recurrence", "eight_term")
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_domain(x, y, length, reference, old, new, bound, args, *, label=None, subtitle=None,
                filename="domain-comparison.png"):
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, SymLogNorm
    import numpy as np
    from plot_straight_edge_fields import draw_boundary, residual_steps

    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    extent = (x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy)
    magnitude = np.ma.masked_equal(abs(reference), 0)
    relative_norm = LogNorm(1e-8, 1e6)

    def panel(ax, values, title, cmap, norm):
        image = ax.imshow(values, origin="lower", extent=extent, aspect="auto",
                          interpolation="nearest", cmap=cmap, norm=norm)
        draw_boundary(ax, length, 1)
        ax.plot([0, length], [0, 0], color="#18837c", lw=0.8)
        if length == 8:
            ax.plot(6.625, -0.875, "D", ms=4, mfc="white", mec="#24333c")
        ax.set(xlabel="$x/h$", ylabel="$y/h$", xlim=(x[0], x[-1]), ylim=(-1, 1), title=title)
        return image

    fig, axes = plt.subplots(2, 4, figsize=(16.6, 6.9), layout="constrained", sharex=True, sharey=True)
    candidate = label or f"Eight-term polynomial · {args.precision}"
    for row, (method, value) in enumerate(((f"Forward recurrence · {old.dtype}", old), (candidate, new))):
        error = abs(value.astype(np.float64) - reference)
        images = [panel(axes[row, 0], value, f"{method}\nSigned flux", "RdBu_r",
                        SymLogNorm(1e-6, vmin=-0.5, vmax=0.5)),
                  panel(axes[row, 1], np.ma.masked_equal(error, 0), f"{method}\nAbsolute error", "magma",
                        LogNorm(1e-18, 1)),
                  panel(axes[row, 2], error/magnitude, f"{method}\nRelative error", "magma", relative_norm),
                  panel(axes[row, 3], np.ma.masked_equal(residual_steps(value, reference), 0),
                        f"{method}\nAdjacent jump in error", "magma", LogNorm(1e-18, 1))]
    for j, image in enumerate(images):
        ticks = [-1e-1, -1e-3, -1e-5, 0, 1e-5, 1e-3, 1e-1] if j == 0 else None
        fig.colorbar(image, ax=axes[:, j], location="bottom", shrink=0.9, pad=0.045, ticks=ticks)
    detail = subtitle or "Errors use Maple’s elementary primitive evaluated at high precision across the grid"
    fig.suptitle(f"Wendland6 signed occupancy flux · one edge · L/h = {length:g} · {len(x)} × {len(y)}\n{detail}")
    fig.savefig(args.output / filename, dpi=155)
    plt.close(fig)
    if bound is None:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    image = panel(ax, bound/magnitude, "Eight-term occupancy · omitted-term bound relative to exact flux",
                  "magma", relative_norm)
    fig.colorbar(image, ax=ax, label="Relative truncation bound", shrink=0.8, extend="both")
    fig.savefig(args.output / "domain-truncation-bound.png", dpi=155)
    plt.close(fig)


def whole_domain(args):
    import numpy as np
    from straight_moments.occupancy_reference import occupancy_reference

    with np.load(args.fields) as saved:
        length = float(saved["length"])
        x, y, upper = saved["x"], saved["y"], saved["upper"]
        old = saved["occupancy-Wendland6"]
    args.output /= f"domain-{args.device.replace(':', '-')}-{args.precision}-length-{length:g}"
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WARP_CACHE_PATH", str(args.output.resolve() / "warp-cache"))
    reference = occupancy_reference(x, y, upper, args.maple, args.output)
    value, bound = measure_domain(x, y, upper, args)
    if not np.isfinite(value).all() or not np.isfinite(bound).all() or (bound < 0).any():
        raise RuntimeError("Nonfinite field or invalid truncation bound on the grid")
    check_domain_spots(x, y, upper, reference, old, value, length, args)
    np.savez_compressed(args.output / "domain.npz", x=x, y=y, upper=upper, length=length,
                        maple=reference, recurrence=old, eight_term=value, omitted_upper=bound)
    plot_domain(x, y, length, reference, old, value, bound, args)
    print(args.output / "domain-comparison.png")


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
    parser.add_argument("--fields", type=Path, required=True, help="Saved occupancy grid (L/h=8 for the cuts)")
    parser.add_argument("--maple", default="maple")
    parser.add_argument("--output", type=Path, default=ROOT / "results/straight-moments/occupancy-cap")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--enclosure", action="store_true", help="Check the stable polynomial limit and a finite-q bound")
    modes.add_argument("--domain", action="store_true", help="Compare both evaluators across the whole saved grid")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.domain:
        whole_domain(args)
        return
    if args.enclosure:
        args.output /= f"{args.device.replace(':', '-')}-{args.precision}"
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
    if args.enclosure:
        check_enclosure(rows, args)
        with (args.output / "grazing-enclosure.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot_enclosure(rows, args)
        print(args.output / "grazing-enclosure.png")
        return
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
