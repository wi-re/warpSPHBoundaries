"""Compare odd-axial capped-cylinder bulk moments with exact-input Maple references."""
import argparse
import csv
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_capped_cylinder_rim import HALF_LENGTH, KERNELS, OFFSETS, POSITIONS, RADIUS, ROOT
from cylinder_moments.capped_bulk import (
    capped_gradient_mixed_xz, capped_laplacian_first_axial, capped_mass_first_axial,
)
from straight_moments.edge_resources import capture


OUT = ROOT / "results/capped-cylinder-bulk"
CONTROLS = {
    "partial": (0.5, 0.75, 0.0, 0.5),
    "mirror": (0.5, 0.75, -0.5, 0.0),
    "partial-both": (0.5, 0.75, -0.25, 0.5),
    "symmetry": (0.75, 0.5, -0.5, 0.5),
    "whole-rim": (0.25, 0.125, 0.125, 0.375),
    "one-cap": (0.5, 0.75, -2.0, -0.125),
    "on-side": (0.5, 0.5, 0.0, 0.5),
    "coaxial": (0.5, 0.0, 0.0, 0.5),
    "contained-footprint": (2.0, 0.75, 0.0, 0.5),
    "grazing-cap": (0.5, 0.5, 0.984375, 1.0),
    "disjoint": (0.5, 1.75, 0.0, 0.5),
}


@wp.kernel(enable_backward=False)
def mass_z(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_mass_first_axial(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


@wp.kernel(enable_backward=False)
def laplacian_z(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_laplacian_first_axial(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


@wp.kernel(enable_backward=False)
def gradient_xz(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i, 0] = capped_gradient_mixed_xz(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


TERMS = {"mass-z": mass_z, "laplacian-z": laplacian_z, "gradient-xz": gradient_xz}


def reference():
    OUT.mkdir(parents=True, exist_ok=True)
    program = ['read "maple/capped_bulk_reference.mpl":', 'Digits:=55:']
    for kernel in KERNELS:
        for case, point in CONTROLS.items():
            geometry = ",".join(str(Fraction(v)) for v in point)
            program.append(
                f'printf("BULK {kernel} {case} %.44e %.44e %.44e\\n",'
                f'cappedFirstAxial("mass","{kernel}",{geometry}),'
                f'cappedFirstAxial("laplacian","{kernel}",{geometry}),'
                f'cappedMixedXZ("{kernel}",{geometry})):'
            )
    executable = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home() / "maple2026/bin/maple")
    run = subprocess.run([executable,"-q"], input="\n".join(program)+"\n", text=True,
                         cwd=ROOT, capture_output=True, check=True)
    (OUT/"maple.log").write_text(run.stdout+run.stderr)
    rows = [line.split()[1:] for line in run.stdout.splitlines() if line.startswith("BULK ")]
    expected = [(k,c) for k in KERNELS for c in CONTROLS]
    if "Error," in run.stdout+run.stderr or [tuple(row[:2]) for row in rows] != expected:
        raise ValueError("Maple bulk reference is incomplete")
    with (OUT/"maple.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","case",*TERMS))
        writer.writerows(rows)


def measure(device_name, output=OUT, terms=TERMS, controls=CONTROLS, plane=False, kernels=None):
    device = wp.get_device(device_name)
    target = output/device_name.replace(":","-")/scalar_t.__name__
    d, z = np.meshgrid(OFFSETS,POSITIONS,indexing="ij")
    coords = np.column_stack((np.full(d.size,RADIUS),d.ravel(),
                              (-HALF_LENGTH-z).ravel(),(HALF_LENGTH-z).ravel()))
    if plane:
        coords = np.column_stack((coords,coords[:,3]))
    inputs = wp.array(coords,dtype=scalar_t,device=device)
    values = wp.empty((len(coords),1),dtype=scalar_t,device=device)
    probes = wp.array(list(controls.values()),dtype=scalar_t,device=device)
    probe_values = wp.empty((len(controls),1),dtype=scalar_t,device=device)
    sizes = [4096,65536,1048576] if device.is_cuda else [256,1024,4096]
    active = np.abs(coords[:,4]) if plane else np.minimum(np.abs(coords[:,2]),np.abs(coords[:,3]))
    nonsymmetric = (active > 0.) if plane else (z.ravel() != 0.)
    pool = coords[(np.maximum(0.,d.ravel()-RADIUS)**2+active**2<1.)
                  & (d.ravel()>0.) & nonsymmetric]
    ids = np.random.default_rng(180).integers(len(pool),size=max(sizes))
    batch = wp.array(pool[ids],dtype=scalar_t,device=device)
    with (output/"maple.csv").open() as stream:
        references = {(r["kernel"],r["case"]):r for r in csv.DictReader(stream)}
    if kernels is None:
        kernels = {name:getattr(KernelFunctions,name).value for name in KERNELS}
    for kernel, selected in kernels.items():
        folder = target/kernel
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/"controls.csv").open("w") as stream:
            writer = csv.writer(stream)
            columns = ("term","case","radius","distance","lower","upper")
            if plane:
                columns += ("height",)
            writer.writerow((*columns,"maple","value"))
            for term,entry in terms.items():
                wp.launch(entry,len(coords),inputs=[inputs,selected],outputs=[values],device=device)
                grid = values.numpy().reshape(d.shape)
                np.save(folder/(term+".npy"),grid)
                wp.launch(entry,len(controls),inputs=[probes,selected],outputs=[probe_values],device=device)
                actual = probe_values.numpy()[:,0]
                for (label,point),value in zip(controls.items(),actual,strict=True):
                    writer.writerow((term,label,*point,references[kernel,label][term],float(value)))
                if not np.all(np.isfinite(grid)) or not np.all(np.isfinite(actual)):
                    raise ValueError(f"nonfinite {kernel} {term} output")
                print(kernel,term,"nonfinite 0")
        time_evaluations(batch,device,sizes,3,folder,[(t,k,1) for t,k in terms.items()],(selected,))
    if device.is_cuda:
        for term,entry in terms.items():
            folder = target/term
            folder.mkdir(exist_ok=True)
            capture(entry,device,256,folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference:
        reference()
    else:
        measure(args.device)
