"""Compare flat-floor interpolation with independently integrated wall profiles."""

import argparse
import csv
from collections import defaultdict
from math import ceil
from pathlib import Path
from typing import NamedTuple

import matplotlib
import torch
import warp as wp
import warpSPHCore as sph
from warpSPHCore.wp_type_config import scalar_t

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RATIOS = (2, 2.5, 3, 4, 6, 8)
DX = 1 / 64


class Sample(NamedTuple):
    kernel: str
    h_over_dx: float
    depth_over_h: float
    wall: float
    fluid: float
    full_lattice: float
    error: float


def state(points, support):
    n = len(points)
    return sph.ParticleState(
        points, points.new_full((n,), support), points.new_full((n,), DX**2),
        torch.zeros(n, device=points.device, dtype=torch.int32), points.new_ones(n),
    )


def measure(walls, depths, ratio):
    # Both channels use the same Core interpolation. A unit field measures the
    # full lattice and the fluid indicator restricts the sum to real fluid rows.
    h = DX * ratio
    d = torch.tensor(depths, dtype=torch.float64, device="cuda")
    query = state(torch.stack((torch.zeros_like(d), -h * d), dim=1), h)
    half_width = ceil(ratio)
    half_height = ceil((1 + max(map(abs, depths))) * ratio)
    x = torch.arange(-half_width, half_width + 1, device=d.device, dtype=d.dtype)
    y = torch.arange(-half_height, half_height, device=d.device, dtype=d.dtype) + 0.5
    refs = state(torch.cartesian_prod(x, y) * DX, h)
    domain = sph.DomainDescription(d.new_full((2,), -1), d.new_ones(2),
                                   torch.zeros(2, device=d.device, dtype=torch.bool), 2)
    graph = sph.radiusSearchCompactHashMap(query, domain, referenceParticles=refs)
    fields = torch.stack(((refs.positions[:, 1] > 0).to(d.dtype), refs.densities), dim=1)
    for name, wall in walls.items():
        props = sph.OperationProperties(sph.KernelFunctions[name],
                                        operation=sph.WarpOperation.Interpolate)
        sums = sph.warpOperation(query, props, domain, referenceValues=fields,
                                 referenceParticles=refs, adjacency=graph).tolist()
        for depth, (fluid, full) in zip(depths, sums, strict=True):
            yield Sample(name, ratio, depth, wall[depth], fluid, full, wall[depth] + fluid - 1)


def plot(profiles, metrics, output):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), layout="constrained")
    mixed, bulk, signed = axes
    for name, values in metrics.items():
        ratios, peaks, bulk_peaks, _ = zip(*values)
        line, = mixed.plot(ratios, peaks, marker="o", ms=4, label=name)
        bulk.plot(ratios, bulk_peaks, marker="o", ms=4, color=line.get_color())
        rows = profiles[name, 4]
        signed.plot([r.depth_over_h for r in rows], [100 * r.error for r in rows],
                    color=line.get_color())
    for ax, title in zip(axes, ("Across the floor", "Full particle lattice", "Profile at h/Δx = 4")):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in (mixed, bulk):
        ax.set_yscale("log")
        ax.set_xticks(RATIOS, [str(v) for v in RATIOS])
        ax.set_xlabel("Support radius / particle spacing")
        ax.set_ylabel("Peak absolute error (%)")
    signed.axhline(0, color="#555555", lw=0.7)
    signed.axvline(0, color="#555555", lw=0.7)
    signed.set_xlabel("Depth / support radius  (positive in solid)")
    signed.set_ylabel("Signed interpolation error (%)")
    fig.legend(*mixed.get_legend_handles_labels(), loc="outside lower center", ncols=7)
    fig.savefig(output / "kernel-comparison.png", dpi=170)
    plt.close(fig)


def compare(wall_file):
    if sph.backend != "warp" or scalar_t != wp.float64:
        raise ValueError("Select the Warp backend and warpSPHCore_PRECISION=float64")
    wp.init()
    walls = defaultdict(dict)
    with wall_file.open() as stream:
        for row in csv.DictReader(stream):
            walls[row["kernel"]][float(row["depth_over_h"])] = float(row["wall"])
    depths = sorted(next(iter(walls.values())))
    profiles = defaultdict(list)
    output = wall_file.parent
    with (output / "kernel-profiles.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(Sample._fields)
        for ratio in RATIOS:
            for row in measure(walls, depths, ratio):
                profiles[row.kernel, ratio].append(row)
                writer.writerow(row)
    metrics = defaultdict(list)
    with (output / "kernel-peaks.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel", "h_over_dx", "peak_abs_error_pct", "peak_abs_bulk_pct", "peak_abs_odd_pct"))
        for (name, ratio), rows in profiles.items():
            crossing = [r for r in rows if abs(r.depth_over_h) <= 1]
            mixed = max(abs(r.error) for r in crossing)
            bulk = max(abs(r.full_lattice - 1) for r in crossing)
            odd = max(abs(a.error - b.error) / 2 for a, b in zip(crossing, reversed(crossing)))
            values = (ratio, 100 * mixed, 100 * bulk, 100 * odd)
            metrics[name].append(values)
            writer.writerow((name, *values))
    plot(profiles, metrics, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wall_file", type=Path)
    compare(parser.parse_args().wall_file)
