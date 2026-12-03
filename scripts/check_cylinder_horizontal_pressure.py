"""Validate and time the unit-support horizontal moving-pressure traces."""
import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from check_capped_cylinder_bulk import KERNELS, ROOT, measure
from cylinder_moments.horizontal_pressure import (
    capped_hessian_xz, capped_hessian_zz, horizontal_pressure_x, horizontal_pressure_z,
)


OUT = ROOT / "results/cylinder-horizontal-pressure"
HESSIAN_OUT = ROOT / "results/capped-cylinder-hessian"
TRACE_CONTROLS = {
    "partial": (0.5, 0.75, -1.0, 0.5),
    "mirror": (0.5, 0.75, -1.0, -0.5),
    "center-plane": (0.5, 0.75, -1.0, 0.0),
    "whole-rim": (0.25, 0.125, -1.0, 0.375),
    "on-side": (0.5, 0.5, -1.0, 0.0),
    "coaxial": (0.5, 0.0, -1.0, 0.5),
    "contained-footprint": (2.0, 0.75, -1.0, 0.5),
    "grazing-cap": (0.5, 0.5, -1.0, 0.984375),
    "disjoint": (0.5, 1.75, -1.0, 0.5),
}
HESSIAN_CONTROLS = {
    **TRACE_CONTROLS,
    "symmetric-caps": (0.5, 0.75, -0.5, 0.5),
    "two-partial-caps": (0.5, 0.75, -0.25, 0.5),
    "both-caps-outside": (0.5, 0.75, -1.25, 1.25),
}
CONTROLS = {
    name: (radius,distance,-1.,1.,height)
    for name,(radius,distance,unused_lower,height) in TRACE_CONTROLS.items()
}
CONTROLS["outside-cap"] = (0.5,0.75,-0.25,0.25,0.5)
CONTROLS["coincident-cap"] = (0.5,0.75,-0.25,0.5,0.5)


@wp.kernel(enable_backward=False)
def pressure_x(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = horizontal_pressure_x(
        inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],inputs[i,4],kernel,
    )


@wp.kernel(enable_backward=False)
def pressure_z(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = horizontal_pressure_z(
        inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],inputs[i,4],kernel,
    )


TERMS = {"pressure-x": pressure_x, "pressure-z": pressure_z}


@wp.kernel(enable_backward=False)
def hessian_xz(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_hessian_xz(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


@wp.kernel(enable_backward=False)
def hessian_zz(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_hessian_zz(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


HESSIAN = {"hessian-xz": hessian_xz, "hessian-zz": hessian_zz}


def reference(output, terms, controls, hessian):
    output.mkdir(parents=True,exist_ok=True)
    program = ['read "maple/cylinder_horizontal_pressure_reference.mpl":','Digits:=55:']
    for kernel in KERNELS:
        for case, point in controls.items():
            r,d,lower,upper = map(Fraction,point[:4])
            if hessian:
                program.append(f'v:=horizontalPressure("{kernel}",{r},{d},{upper}):')
                program.append(f'w:=horizontalPressure("{kernel}",{r},{d},{lower}):')
                program.append("v:=[w[1]-v[1],w[2]-v[2]]:")
            else:
                height = Fraction(point[4])
                if upper <= lower or height < lower or height > upper:
                    program.append("v:=[0,0]:")
                else:
                    program.append(f'v:=horizontalPressure("{kernel}",{r},{d},{height}):')
            program.append(f'printf("PLANE {kernel} {case} %.44e %.44e\\n",op(v)):')
    executable = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    run = subprocess.run([executable,"-q"],input="\n".join(program)+"\n",text=True,
                         cwd=ROOT,capture_output=True,check=True)
    (output/"maple.log").write_text(run.stdout+run.stderr)
    rows = [line.split()[1:] for line in run.stdout.splitlines() if line.startswith("PLANE ")]
    if "Error," in run.stdout+run.stderr or [tuple(row[:2]) for row in rows] != [
        (kernel,case) for kernel in KERNELS for case in controls
    ]:
        raise ValueError("Maple plane reference is incomplete")
    with (output/"maple.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","case",*terms))
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--hessian",action="store_true")
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    cases = (HESSIAN_OUT,HESSIAN,HESSIAN_CONTROLS) if args.hessian else (OUT,TERMS,CONTROLS)
    if args.reference:
        reference(*cases,hessian=args.hessian)
    else:
        measure(args.device,*cases,plane=not args.hessian)
