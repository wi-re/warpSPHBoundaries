"""Plot the Maple constant-field profile across the periodic tank floor."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(profile):
    with profile.open() as stream:
        rows = list(csv.DictReader(stream))
    depth = [float(row["depth_over_h"]) for row in rows]
    total = [float(row["total"]) for row in rows]
    fig, (value, error) = plt.subplots(
        2, 1, sharex=True, figsize=(8.6, 5.8), height_ratios=(2.6, 1),
        layout="constrained",
    )
    for ax in (value, error):
        ax.axvspan(depth[0], 0, color="#eff6fa", zorder=-2)
        ax.axvspan(0, depth[-1], color="#faf3ec", zorder=-2)
        for x in (-1, 0, 1):
            ax.axvline(x, lw=0.9, color="#79848a", ls="-" if x == 0 else ":")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(depth[0], depth[-1])

    value.set_title("Constant-field interpolation across the tank floor", loc="left",
                    fontweight="bold", pad=12)
    for column, label, color in (
        ("particles", "Fluid particle sum", "#156389"),
        ("wall", "Analytic wall integral", "#ae4727"),
    ):
        value.plot(depth, [float(row[column]) for row in rows],
                   label=label, color=color, lw=2.4)
    value.plot(depth, total, label="Sum", color="#282e32", ls="--", lw=1.5)
    value.set_ylabel("Interpolated value")
    value.set_ylim(-0.05, 1.10)
    value.legend(loc="center left", framealpha=1)

    error.axhline(0, color="#747b80", lw=0.8)
    error.plot(depth, [100 * (s - 1) for s in total], color="#282e32", lw=1.8)
    error.set_ylabel("Sum error (%)")
    error.set_xlabel("Signed depth / support radius   (fluid < 0, solid > 0)")
    error.set_xticks([-1.25, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25])
    fig.savefig(profile.with_suffix(".png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="CSV from 70_affine_field_reproduction.mpl")
    plot(parser.parse_args().profile)
