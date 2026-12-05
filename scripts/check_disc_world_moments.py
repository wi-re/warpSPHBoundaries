"""Compare oblique disc Laplacian moments and assembled Hessians against Maple."""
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

from check_disc_inventory import KERNELS, OUT, ROOT
from disc_moments.tensor import disc_tensor
from warpSPHBoundaries.fluxbridge.discs.volume import (
    LAPLACIAN_TRACE, disc_volume_moment, disc_weighted_quadratic_laplacian,
)
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers

FIELDS = ("Lxx", "Lxy", "Lyy", "L trace", "Hxx", "Hxy", "Hyy")


def world_measurement(kernel):
    degree = kernel_layers(kernel).degree
    coefficients = wp.types.vector(length=degree+5, dtype=scalar_t)

    @wp.kernel(enable_backward=False, module="unique")
    def measure(chart: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        zero = scalar_t(0)
        one = scalar_t(1)
        support = chart[i,3]
        rho = chart[i,0]/support
        x = chart[i,1]/support
        y = chart[i,2]/support
        d = wp.sqrt(x*x+y*y)
        nx = one
        ny = zero
        if d > zero:
            nx = x/d
            ny = y/d
        xx = nx*nx
        xy = nx*ny
        yy = ny*ny
        k = wp.static(kernel)
        out[i,0] = disc_weighted_quadratic_laplacian(rho,d,k,coefficients(),xx,yy)
        out[i,1] = disc_weighted_quadratic_laplacian(rho,d,k,coefficients(),xy,-xy)
        out[i,2] = disc_weighted_quadratic_laplacian(rho,d,k,coefficients(),yy,xx)
        out[i,3] = disc_volume_moment(rho,d,k,LAPLACIAN_TRACE,coefficients())
        projected, radial, _ = disc_tensor(rho,d,k,zero,zero)
        axial_h = radial[0]+projected[1]
        tangent_h = radial[1]+projected[0]
        scale = one/(support*support)
        out[i,4] = scale*(xx*axial_h+yy*tangent_h)
        out[i,5] = scale*xy*(axial_h-tangent_h)
        out[i,6] = scale*(yy*axial_h+xx*tangent_h)

    return measure


def world_reference(name, folder, refresh):
    log = folder/(name+".log")
    if refresh:
        script = folder/(name+".mpl")
        script.write_text(f'profileName := "{name}":\nread "maple/60_disc_world_moments.mpl":\nquit:\n')
        maple = os.environ.get("MAPLE") or shutil.which("maple") or Path.home()/"maple2026/bin/maple"
        process = subprocess.run([maple,"-q",script],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,check=True)
        log.write_text(process.stdout)
    lines = log.read_text().splitlines()
    if f"PASS Disc world moments {name}" not in lines or any("Error," in line for line in lines):
        raise ValueError(f"Incomplete Maple run {log}")
    rows = {}
    for line in lines:
        if line.startswith("WORLD "):
            _,r,x,y,h,j,value = line.split()
            point = tuple(float(Fraction(v)) for v in (r,x,y,h))
            rows.setdefault(point,{})[int(j)] = float(value)
    if len(rows)!=7 or any(row.keys()!=set(range(len(FIELDS))) for row in rows.values()):
        raise ValueError(f"Incomplete physical probes in {log}")
    values = np.array([[row[j] for j in range(len(FIELDS))] for row in rows.values()])
    if not np.isfinite(values).all() or not np.all(values[0,[1,5]]*values[1,[1,5]]<0):
        raise ValueError(f"Unresolved or zero off-diagonal signal in {log}")
    return np.array(list(rows)),values


def compare(name, device, folder, chart, exact):
    kernel = world_measurement(KernelFunctions[name].value)
    inputs = wp.array(chart,dtype=scalar_t,device=device)
    output = wp.empty(exact.shape,dtype=scalar_t,device=device)
    wp.launch(kernel,len(chart),inputs=[inputs],outputs=[output],device=device)
    values = output.numpy()
    error = np.abs(values-exact)
    scale = np.max(np.abs(exact),axis=0)
    scaled = error/scale
    if np.any(chart!=chart.astype(values.dtype)):
        raise ValueError("Maple inputs are not exactly representable at Core precision")
    with (folder/(name+".csv")).open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("R","x","y","h","component","computed","maple","absolute_error","fraction_of_probe_peak"))
        for point,computed,reference,residual,normalized in zip(chart,values,exact,error,scaled,strict=True):
            for row in zip(FIELDS,computed,reference,residual,normalized,strict=True):
                writer.writerow((*point,*row))
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite world-frame moment for {name}")
    for label, peak_error in zip(FIELDS,np.max(scaled,axis=0),strict=True):
        print(f"{name} {label}: {100*peak_error:.6g}% of probe peak"
              + (" (above 0.1%)" if peak_error>0.001 else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--kernels",nargs="+",choices=KERNELS,default=KERNELS)
    parser.add_argument("--reference-only",action="store_true")
    args = parser.parse_args()
    parent = OUT/"world"
    parent.mkdir(parents=True,exist_ok=True)
    if not args.reference_only:
        folder = parent/args.device.replace(":","-")/scalar_t.__name__
        folder.mkdir(parents=True,exist_ok=True)
    for name in args.kernels:
        chart, reference = world_reference(name,parent,args.reference_only)
        if not args.reference_only:
            compare(name,args.device,folder,chart,reference)
