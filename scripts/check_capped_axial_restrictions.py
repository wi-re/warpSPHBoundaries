"""Measure signed axial pressure and approach cuts on capped cylinders."""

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
from cylinder_moments.axial_restrictions import (
    PRESSURE_X_SLOPE,
    PRESSURE_Z_CONSTANT,
    coaxial_positive_axial_pressure,
    coaxial_projected_axial_approach,
    offset_positive_axial_pressure_part,
)
from straight_moments.edge_resources import capture


OUT = ROOT / "results/capped-axial-restrictions"
CONTROLS = {
    "constant-positive-rigid": (2,0.25,-1,1,1,0),
    "constant-negative-rigid": (2,0.25,-1,1,-1,0),
    "negative-constant-asymmetric": (0.5,0.75,-0.25,0.75,-1,0),
    "all-zero": (0.5,0.75,-0.5,0.75,0,0),
    "positive-slope-only": (2,0.25,-1,1,0,1),
    "positive-strain-zero-relative": (0.75,0.5,-0.25,0.625,0,1),
    "negative-slope-only": (0.5,0.75,-0.5,0.75,0,-1),
    "both-positive": (0.75,0.5,-0.75,0.625,0.25,1),
    "positive-negative-two-bands": (0.75,0.5,-0.75,0.625,0.25,-1),
    "negative-positive": (0.75,0.5,-0.75,0.625,-0.25,1),
    "both-negative-two-bands": (0.75,0.5,-0.75,0.625,-0.25,-1),
    "axial-strain-full-footprint": (2,0.25,-1,1,1,1),
    "reflected-strain-full-footprint": (2,0.25,-1,1,-1,1),
    "off-side-slope": (0.5,0.75,-0.25,0.75,0,0.75),
    "off-side-constant": (0.5,0.75,-0.25,0.75,1,0),
    "clip-at-cap": (0.5,0.75,0.125,0.5,-0.25,0.5),
    "near-gate-end": (0.625,0.5,0.25,0.25+1/1024,-0.25,1),
    "positive-outside-support": (0.5,0.75,1,2,0.25,1),
    "empty-slab": (0.5,0.75,0.25,0.25,0.25,1),
}


@wp.kernel(enable_backward=False)
def pressure_coaxial(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = coaxial_positive_axial_pressure(
        inputs[i,0],inputs[i,2],inputs[i,3],inputs[i,4],inputs[i,5],kernel,
    )


@wp.kernel(enable_backward=False)
def approach_coaxial(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = coaxial_projected_axial_approach(
        inputs[i,0],inputs[i,2],inputs[i,3],inputs[i,4],inputs[i,5],kernel,
    )


@wp.kernel(enable_backward=False)
def pressure_offset(inputs: wp.array2d(dtype=scalar_t), kernel: int, part: int,
                    out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = offset_positive_axial_pressure_part(
        inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],inputs[i,4],inputs[i,5],kernel,part,
    )


TERMS = {
    "pressure-coaxial-z": (pressure_coaxial,None),
    "approach-coaxial-z": (approach_coaxial,None),
    "pressure-offset-x-slope": (pressure_offset,PRESSURE_X_SLOPE),
    "pressure-offset-z-constant": (pressure_offset,PRESSURE_Z_CONSTANT),
}


def reference():
    OUT.mkdir(parents=True,exist_ok=True)
    program = ['read "maple/capped_axial_restrictions_reference.mpl":','Digits:=55:']
    for kernel in KERNELS:
        for label,point in CONTROLS.items():
            r,d,lo,hi,a,b = map(Fraction,point)
            args = f'"{kernel}",{r},{lo},{hi},{a},{b}'
            program.append(
                f'printf("ROW {kernel} {label} %.44e %.44e %.44e %.44e\\n",'
                f'restrictedAxisPressure({args}),restrictedAxisApproach({args}),'
                f'op(restrictedPressureParts("{kernel}",{r},{d},{lo},{hi},{a},{b}))):'
            )
    executable = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    result = subprocess.run([executable,"-q"],input="\n".join(program)+"\n",text=True,
                            cwd=ROOT,capture_output=True,check=True)
    (OUT/"maple.log").write_text(result.stdout+result.stderr)
    rows = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("ROW ")]
    if "Error," in result.stdout+result.stderr or [tuple(row[:2]) for row in rows] != [
        (kernel,case) for kernel in KERNELS for case in CONTROLS
    ]:
        raise ValueError("Incomplete signed-gate Maple reference")
    with (OUT/"maple.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","case",*TERMS))
        writer.writerows(rows)


def charts():
    transverse, position = np.meshgrid(OFFSETS,POSITIONS,indexing="ij")
    coordinate = transverse.ravel()
    lower = (-HALF_LENGTH-position).ravel()
    upper = (HALF_LENGTH-position).ravel()
    coaxial = np.column_stack((coordinate,np.zeros_like(coordinate),lower,upper))
    offset = np.column_stack((np.full_like(coordinate,RADIUS),coordinate,lower,upper))
    return transverse.shape,coaxial,offset


def measure(device_name):
    device = wp.get_device(device_name)
    folder = OUT/device_name.replace(":","-")/scalar_t.__name__
    with (OUT/"maple.csv").open() as stream:
        oracle = {(r["kernel"],r["case"]):r for r in csv.DictReader(stream)}
    shape, coaxial, offset = charts()
    probe = wp.array(list(CONTROLS.values()),dtype=scalar_t,device=device)
    probe_output = wp.empty((len(CONTROLS),1),dtype=scalar_t,device=device)
    field_output = wp.empty((shape[0]*shape[1],1),dtype=scalar_t,device=device)
    sizes = [4096,65536,1048576] if device.is_cuda else [256,1024,4096]
    rng = np.random.default_rng(4369)
    workloads = {}
    for term in TERMS:
        is_offset = term.startswith("pressure-offset")
        shape_coords = offset if is_offset else coaxial
        coeff = (0.25,-1.) if term.startswith("approach") else (0.125,0.75)
        field = np.column_stack((shape_coords,np.tile(coeff,(len(shape_coords),1))))
        # Include constant-pressure and rigid approaches in the signed workload.
        valid = ((shape_coords[:,0]>0) & (shape_coords[:,2]<0.) & (shape_coords[:,3]>0.))
        if is_offset:
            valid &= ((shape_coords[:,1]>0.) & (shape_coords[:,1]-shape_coords[:,0]<1.))
        pool = shape_coords[valid]
        batch = pool[rng.integers(len(pool),size=max(sizes))]
        signs = (rng.integers(2,size=(len(batch),2))*2-1)
        coefficients = np.asarray(coeff)*signs
        coefficients[rng.integers(4,size=len(batch))==0,1] = 0.
        workloads[term] = (
            wp.array(field,dtype=scalar_t,device=device),
            wp.array(np.column_stack((batch,coefficients)),dtype=scalar_t,device=device),
        )

    for kernel in KERNELS:
        selected = KernelFunctions[kernel].value
        target = folder/kernel
        target.mkdir(parents=True,exist_ok=True)
        timing = []
        with (target/"controls.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("term","case","radius","distance","lower","upper","constant","slope","maple","value"))
            for term,(entry,part) in TERMS.items():
                args = (selected,) if part is None else (selected,part)
                field,batch = workloads[term]
                wp.launch(entry,len(field),inputs=[field,*args],outputs=[field_output],device=device)
                wp.launch(entry,len(probe),inputs=[probe,*args],outputs=[probe_output],device=device)
                grid = field_output.numpy().reshape(shape)
                actual = probe_output.numpy()[:,0]
                if not np.all(np.isfinite(grid)) or not np.all(np.isfinite(actual)):
                    raise ValueError(f"Nonfinite {term} for {kernel}")
                np.save(target/(term+".npy"),grid)
                for (label,point),value in zip(CONTROLS.items(),actual,strict=True):
                    writer.writerow((term,label,*point,oracle[kernel,label][term],float(value)))
                # Time only the requested component, using one output per interaction.
                location = target/term
                location.mkdir(exist_ok=True)
                timing.append((batch,location,term,entry,args))
        for batch,location,term,entry,args in timing:
            time_evaluations(batch,device,sizes,3,location,[(term,entry,1)],args)
    if device.is_cuda:
        for entry in (pressure_coaxial,approach_coaxial,pressure_offset):
            location = folder/entry.key
            location.mkdir(exist_ok=True)
            capture(entry,device,256,location)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--device",default="cpu")
    args = parser.parse_args()
    if args.reference:
        reference()
    else:
        measure(args.device)
