"""Check disc surface arcs and cutoff lines against Maple, or time separate terms."""
import argparse
import csv
from math import isfinite, pi
import os
from pathlib import Path
import shutil
import subprocess

import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from check_disc_moments import KERNELS, ROOT, measure_fields
from disc_moments.cutoff import cutoff_trace, store_cutoff
from disc_moments.surface import (
    SURFACE_COLUMNS,
    measure_coverage,
    measure_cutoff,
    measure_exposed_arc,
    measure_surface,
    store_arc,
    surface_arc,
)
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


OUT = ROOT / "results/disc-inventory"
SPANS = ((3/4, -1/4), (-1/4, 3/4), (-1, 1), (-1/3, 1/6), (-1/6, 1/3), (0, 1/2))
POINTS = ((1/4, 3/8), (3/4, 7/8))
NEAR_OFFSETS = (2**-20, 2**-25, 2**-28, 2**-34, 2**-53)
CUTOFF_NORMALS = ((0, 1), (0, -1), (1, 0))


@wp.kernel(enable_backward=False, module="unique")
def measure_arbitrary_arc(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    value = surface_arc(chart[row,0], chart[row,1], chart[row,2], chart[row,3],
                        int(chart[row,4]), chart[row,5] > scalar_t(0))
    store_arc(out,row,value)


@wp.kernel(enable_backward=False, module="unique")
def measure_zero_cutoff(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    normal = vec2(chart[row,0],chart[row,1])
    value = cutoff_trace(scalar_t(0.5),scalar_t(0.5),normal,scalar_t(0),int(chart[row,2]))
    store_cutoff(out,row,0,value)


def reference(maple, folder):
    result = subprocess.run([maple, "-q", "maple/58_disc_surface.mpl"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "maple.log").write_text(result.stdout)
    lines = result.stdout.splitlines()
    if "PASS disc surface controls" not in lines or any(line.startswith("Error,") for line in lines):
        raise ValueError("Incomplete Maple disc surface controls")
    rows = {}
    for line in lines:
        if line.startswith("REF "):
            _, family, index, kernel, *values = line.split()
            key = family, int(index), kernel
            if key in rows:
                raise ValueError(f"Duplicate Maple result {key}")
            rows[key] = tuple(map(float, values))
    return rows


def launch(device, rows, width, kernel):
    chart = wp.array(rows, dtype=scalar_t, device=device)
    out = wp.empty((len(rows),width), dtype=scalar_t, device=device)
    wp.launch(kernel, len(rows), inputs=[chart], outputs=[out], device=device)
    return out.numpy().tolist()


def measurements(device):
    ids = [KernelFunctions[name].value for name in KERNELS]
    arc_rows = [(rho,d,lo*pi,hi*pi,k,int(span in (0,2)))
                for rho,d in POINTS for span,(lo,hi) in enumerate(SPANS) for k in ids]
    near_rows = [(1,d,k) for d in NEAR_OFFSETS for k in ids]
    cutoff_rows = [(nx,ny,k) for nx,ny in CUTOFF_NORMALS for k in ids]
    groups = (
        ("arc", launch(device,arc_rows,10,measure_arbitrary_arc), SURFACE_COLUMNS[:10]),
        ("near", launch(device,near_rows,len(SURFACE_COLUMNS),measure_surface), SURFACE_COLUMNS[:12]),
        ("cutoff", launch(device,cutoff_rows,8,measure_zero_cutoff), SURFACE_COLUMNS[12:]),
    )
    for family, rows, labels in groups:
        for i,row in enumerate(rows):
            yield (family, 1+i//len(KERNELS), KERNELS[i % len(KERNELS)]), row[:len(labels)], labels


def check(device, maple):
    dev = wp.get_device(device)
    folder = OUT/"surface-controls"/device.replace(":", "-")/scalar_t.__name__
    expected = reference(maple,folder)
    observed = list(measurements(dev))
    if expected.keys() != {key for key,_,_ in observed}:
        raise ValueError("Maple keys differ from the measured surface controls")

    nonfinite = []
    count = 0
    with (folder/"comparison.csv").open("w",newline="") as report:
        writer = csv.writer(report)
        writer.writerow(("family","case","kernel","term","warp","maple","absolute_error","relative_error"))
        for key, values, labels in observed:
            for term, actual, exact in zip(labels,values,expected[key],strict=True):
                error = abs(actual-exact)
                row = (*key,term,actual,exact,error,error/abs(exact) if exact else "")
                writer.writerow(row)
                count += 1
                if not isfinite(actual):
                    nonfinite.append(row)
    if nonfinite:
        raise RuntimeError(f"{len(nonfinite)} non-finite values. First row {nonfinite[0]!r}")
    print(f"Compared {count} arbitrary-arc, near-concentric and cutoff components on {dev}")


def benchmark(device, kernels, parts):
    definitions = {
        "arc": (measure_exposed_arc,10),
        "coverage": (measure_coverage,2),
        "cutoff": (measure_cutoff,8),
    }
    sizes = [4096,65536,1048576] if device.startswith("cuda") else [4096,16384,65536]
    for part in parts:
        entry, width = definitions[part]
        measure_fields(device,OUT/"surface-parts"/part,kernels,entry,f"disc_surface_{part}",sizes,3,
                       width=width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check","benchmark"))
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--maple",type=Path,default=os.environ.get("MAPLE") or shutil.which("maple")
                        or Path.home()/"maple2026/bin/maple")
    parser.add_argument("--kernels",nargs="+",choices=KERNELS,default=KERNELS)
    parser.add_argument("--parts",nargs="+",choices=("arc","coverage","cutoff"),
                        default=("arc","coverage","cutoff"))
    args = parser.parse_args()
    if args.action == "check":
        check(args.device,args.maple)
    else:
        benchmark(args.device,args.kernels,args.parts)
