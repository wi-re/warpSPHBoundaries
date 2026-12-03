"""Validate the remaining algebraic odd-axial capped-cylinder contractions."""

import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from check_capped_cylinder_bulk import CONTROLS, KERNELS, ROOT, measure
from cylinder_moments.capped_bulk import (
    capped_cone_gradient_z,
    capped_hessian_xz_weighted_z2,
    capped_hessian_zz_weighted_z,
    capped_laplacian_mixed_xz,
    capped_mass_mixed_xz,
    capped_radial_second_first_axial,
    capped_radial_second_mixed_xz,
)


OUT = ROOT / "results/capped-cylinder-additional"
CONE_OUT = ROOT / "results/capped-cylinder-cone-z"


@wp.kernel(enable_backward=False)
def mass_xz(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_mass_mixed_xz(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def laplacian_xz(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_laplacian_mixed_xz(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def radial_second_z(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_radial_second_first_axial(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def radial_second_xz(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_radial_second_mixed_xz(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def hessian_xz_z2(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_hessian_xz_weighted_z2(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def hessian_zz_z(p: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_hessian_zz_weighted_z(p[i,0],p[i,1],p[i,2],p[i,3],kernel)


@wp.kernel(enable_backward=False)
def cone_z(p: wp.array2d(dtype=scalar_t), unused_kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_cone_gradient_z(p[i,0],p[i,1],p[i,2],p[i,3])


TERMS = {
    "mass-xz": mass_xz,
    "laplacian-xz": laplacian_xz,
    "radial-second-z": radial_second_z,
    "radial-second-xz": radial_second_xz,
    "hessian-xz-z2": hessian_xz_z2,
    "hessian-zz-z": hessian_zz_z,
}
CONE = {"cone-z": cone_z}


def reference(folder, terms, cone):
    folder.mkdir(parents=True,exist_ok=True)
    program = ['read "maple/capped_cylinder_additional_reference.mpl":','Digits:=60:']
    kernels = ("LinearCone",) if cone else KERNELS
    for kernel in kernels:
        for label, point in CONTROLS.items():
            geometry = ",".join(map(str,map(Fraction,point)))
            if cone:
                program.append(f'v:=axialConeGradient({geometry}):')
                program.append(f'printf("ROW {kernel} {label} %.44e\\n",v):')
            else:
                program.append(f'v:=extendedAxial("{kernel}",{geometry}):')
                fields = " ".join(["%.44e"]*len(terms))
                program.append(f'printf("ROW {kernel} {label} {fields}\\n",op(v)):')
    executable = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    result = subprocess.run([executable,"-q"],input="\n".join(program)+"\n",text=True,
                            cwd=ROOT,capture_output=True,check=True)
    (folder/"maple.log").write_text(result.stdout+result.stderr)
    rows = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("ROW ")]
    if "Error," in result.stdout+result.stderr or [tuple(row[:2]) for row in rows] != [
        (kernel,case) for kernel in kernels for case in CONTROLS
    ]:
        raise ValueError("incomplete Maple extended-axial reference")
    with (folder/"maple.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","case",*terms))
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--cone",action="store_true")
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    folder, terms = (CONE_OUT,CONE) if args.cone else (OUT,TERMS)
    if args.reference:
        reference(folder,terms,args.cone)
    else:
        measure(args.device,folder,terms,CONTROLS,kernels={"LinearCone":0} if args.cone else None)
