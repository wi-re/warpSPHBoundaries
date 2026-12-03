"""Isolate the conditioning of the Wendland2 side contraction, using Maple log moments.

From the checkout root, run maple -q maple/capped_weighted_side.mpl into
results/capped-weighted-side/maple.log. Run this script with 'reference',
then use 'cpu' or 'cuda:0' in each Core precision. Supplied moments make
this a diagnostic of rounding in the contraction, not a runtime evaluator.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from capped_flux_euler_reference import read
from capped_side_euler_reference import euler_panel, periods

OUT = Path(__file__).resolve().parents[1] / "results/capped-weighted-side"
TERMS = ("occupancy", "gradient-x", "laplacian")


def evaluate_case(path, digits):
    with mp.workdps(digits):
        reference, _ = read(path, digits)
        pieces = defaultdict(list)
        algebraic = defaultdict(list)
        for line in path.read_text().splitlines():
            if line.startswith("GEOMETRY "):
                _, case, *geometry = line.split()
            if line.startswith("MOMENT "):
                header, coefficients = line.split("|")
                _, _, height, order, *spec = header.split()
                _, logarithmic = periods(tuple(spec), digits)
                weights = list(map(mp.mpf, coefficients.split()))
                pieces[height, int(order)].append(mp.fdot(weights, logarithmic[:len(weights)]))
            if line.startswith("ALGEBRAIC "):
                _, _, height, order, *parameters = line.split()
                lo, hi, a, b, root, factor = map(mp.mpf, parameters)
                j = int(order)
                powers = defaultdict(int)
                powers[a] += j + mp.mpf(".5")
                powers[b] += mp.mpf(".5")
                powers[0] -= 1
                powers[root] -= mp.mpf(".5")
                plain, _ = euler_panel(lo,hi,powers,defaultdict(int),0)
                algebraic[height,j].append(factor*plain[0])
        heights = [str(abs(Fraction(h))) for h in geometry[-2:]]
        moments = [mp.fsum(pieces[height, k]) if height != "0" else mp.mpf(0)
                   for height in heights for k in range(4)]
        seeds = [mp.fsum(pieces[height, 4]) for height in heights]
        if not all(0 <= v <= mp.pi for v in moments):
            raise ArithmeticError(f"Weighted logarithmic moment violates its analytic bound in {case}")
        if not all(0 <= v <= 2*mp.pi*mp.log(2) for v in seeds):
            raise ArithmeticError(f"Reverse seed violates its analytic bound in {case}")
        for height in set(heights) - {"0"}:
            if any(not pieces[height, k] for k in range(5)) or any(not algebraic[height,k] for k in range(4)):
                raise ValueError(f"Missing log moment in {case}")
            radius, distance = map(mp.mpf, geometry[:2])
            a = (distance-radius)**2
            span = 4*radius*distance
            width = min(span,1-a)
            upper = a+width
            following = mp.fsum(pieces[height,4])
            if upper == 1 and mp.mpf(height)**2 >= 1-a:
                half = mp.mpf(".5")
                appell = mp.appellf3(half,half,9*half,1,6,width/span,1-a)
                expected = mp.sqrt(1-a)*mp.beta(9*half,3*half)*appell
                if abs(expected-following) > mp.power(10,9-digits):
                    raise ArithmeticError(f"Shifted Appell seed differs from the Euler period in {case}")
            for k in reversed(range(4)):
                correction = mp.fsum(algebraic[height,k])
                if correction < 0:
                    raise ArithmeticError(f"Negative algebraic correction in {case}")
                current = ((width/span)*(k+1)*following+correction)/(k+mp.mpf(".5"))
                recovered = (a*current+width*following)/upper
                if abs(recovered-mp.fsum(pieces[height,k])) > mp.power(10,9-digits):
                    raise ArithmeticError(f"Reverse log moment {k} differs from the direct integral in {case}")
                following = current
        totals = [reference[case, "Wendland2", term] for term in TERMS]
        return [case, *geometry], moments + seeds + totals


def check_case(path):
    geometry, low = evaluate_case(path, 32)
    _, high = evaluate_case(path, 48)
    with mp.workdps(48):
        delta = max(abs(a-b) for a,b in zip(low,high,strict=True))
        if delta > mp.mpf("1e-21"):
            raise ArithmeticError(f"Precision check failed for {geometry[0]}: {delta}")
        return [*geometry, *[mp.nstr(v,35) for v in high], mp.nstr(delta,5)]


def reference(jobs):
    raw = (OUT / "maple.log").read_text()
    if "Error," in raw or "PASS physical-arc Wendland2" not in raw:
        raise ValueError("Incomplete Maple export")
    cases = raw.split("GEOMETRY ")[1:]
    directory = OUT / "cases"
    directory.mkdir(exist_ok=True)
    files = []
    for i, case in enumerate(cases):
        path = directory / f"{i}.log"
        path.write_text("GEOMETRY " + case + "\nPASS end of exported case\n")
        files.append(path)
    if not files:
        raise ValueError("Missing geometries")
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(check_case, files))
    with (OUT / "reference.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case","radius","distance","lower","upper",
                         *[f"{face}-{k}" for face in ("lower","upper") for k in range(4)],
                         "lower-K4","upper-K4",*TERMS,"max-reference-change"])
        writer.writerows(rows)


def plot():
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, layout="constrained")
    for ax, precision in zip(axes, ("float32", "float64"), strict=True):
        with (OUT / f"cuda-0-{precision}.csv").open() as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row["term"] == "occupancy" and row["case"].startswith("full-")]
        radii = [float(Fraction(row["case"][5:])) for row in rows]
        for column, color, label in (
            ("geometry_only_error", "#9e3f25", "Existing geometry-only evaluator"),
            ("absolute_error", "#145b81", "Four rounded Maple moments supplied"),
        ):
            ax.loglog(radii, [100*float(row[column]) for row in rows], "o-", c=color, label=label)
        ax.axhline(.1, ls="--", lw=1, c="#444", label="0.1% of full occupancy")
        ax.set_xticks([1,2,4,8,16,32,64,128], labels=["1","2","4","8","16","32","64","128"])
        ax.set_xlabel("Cylinder radius / support radius")
        ax.set_title("CUDA " + precision.replace("float", "FP"), loc="left")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Wendland2 occupancy at a fixed wall distance of 0.25 h")
    axes[0].set_ylabel("Absolute error (% of unit occupancy)")
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(OUT / "occupancy-by-radius.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("reference","cpu","cuda:0","plot"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.action == "reference":
        reference(args.jobs)
    elif args.action == "plot":
        plot()
    else:
        from cylinder_moments.weighted_side_diagnostic import measure
        measure(OUT, args.action, TERMS)


if __name__ == "__main__":
    main()
