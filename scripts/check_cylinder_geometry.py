"""Measure single-output infinite-cylinder geometry integrals on the normalized radius and gap chart."""
import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path
import os
import shutil
import subprocess

import numpy as np
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from check_disc_moments import GAPS, RADII, ROOT, measure_fields, probes
from cylinder_moments.surface import side_area, side_normal
from cylinder_moments.volume import support_volume

OUT = ROOT/"results/cylinder-moments"
LABELS = ("Side area","Integrated side normal","Support volume")


@wp.kernel(enable_backward=False)
def area_entry(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = side_area(coords[i,0],coords[i,1])


@wp.kernel(enable_backward=False)
def normal_entry(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = side_normal(coords[i,0],coords[i,1])


@wp.kernel(enable_backward=False)
def volume_entry(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = support_volume(coords[i,0],coords[i,1])


def sample_points(unused, dtype):
    points = set(probes("", dtype))
    for radius in (2**-12, .25, .5, .75, 1., 2., 8., 128., 2048.):
        for distance in (0, 2**-30, 2**-20, radius, abs(radius-1), radius+1):
            v = dtype(distance)
            points.update((radius,float(x)) for x in (np.nextafter(v,dtype(0)),v,np.nextafter(v,dtype(np.inf))) if x>=0)
    points.update((2.**-p,.25) for p in (12,20,24))
    points.add((float(dtype(.3)), float(np.nextafter(dtype(1.3),dtype(0)))))
    return sorted(points)


def measure(device):
    for label,entry in zip(LABELS,(area_entry,normal_entry,volume_entry),strict=True):
        directory = OUT/label.lower().replace(" ","-")
        measure_fields(device,directory,["Geometry"],entry,entry.key,[4096,65536,1048576],5,
                       probe_points=sample_points,width=1)


def make_reference(volume=False):
    points = set(sample_points("",np.float32)) | set(sample_points("",np.float64))
    grid_points = {(float(r),float(r+g)) for r in RADII[::13] for g in GAPS[::31] if r+g>=0}
    points.update(grid_points)
    labels = LABELS[2:] if volume else LABELS[:2]
    for label in labels:
        for dev in ("cpu","cuda-0"):
            folder = OUT/label.lower().replace(" ","-")/dev
            with np.load(folder/"float32/Geometry.npz") as low, np.load(folder/"float64/Geometry.npz") as high:
                delta = abs(low["fields"][:,:,0].astype(float)-high["fields"][:,:,0])
                i,j = np.unravel_index(np.nanargmax(delta), delta.shape)
                points.add((float(RADII[i]),float(RADII[i]+GAPS[j])))
    points = sorted(points)
    source = "volume" if volume else "side"
    program = [f'read "maple/cylinder_{source}_reference.mpl":', 'Digits:=65:']
    if volume:
        # Translations and radius changes give two independent physical checks
        # on the pressure normal and the side area.
        program += ['read "maple/cylinder_side_reference.mpl":', 'step:=1/10^12:',
                    'for pair in [[1/4,1/2],[3/4,1/2],[2,2],[2,11/4]] do',
                    'rr,dd:=op(pair): expected:=evalf(CylinderSide(rr,dd)):',
                    'dr:=evalf((CylinderVolume(rr+step,dd)-CylinderVolume(rr-step,dd))/(2*step)):',
                    'ddv:=evalf((CylinderVolume(rr,dd-step)-CylinderVolume(rr,dd+step))/(2*step)):',
                    'if max(abs(dr-expected[1]),abs(ddv-expected[2]))>1e-19 then error "shape derivatives" end if:',
                    'end do:']
    for i,(r,d) in enumerate(points):
        if volume:
            # The independent Legendre reduction divides a second moment by m².
            # Preserve the oracle precision even at the first float above d=0.
            if d and d+r < 1:
                tiny_m = min(0., math.log10(d)+math.log10(r))
                program.append(f'Digits:={65+math.ceil(-2*tiny_m)}:')
            else:
                program.append('Digits:=65:')
            program.append(f'v:=evalf(CylinderVolume({Fraction(r)},{Fraction(d)})): printf("SIDE {i} %.32e\\n",v):')
            continue
        program.append(f'v:=evalf(CylinderSide({Fraction(r)},{Fraction(d)})): printf("SIDE {i} %.32e %.32e\\n",op(v)):')
    program.append('quit:')
    maple = os.getenv("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    result = subprocess.run([maple,"-q"],input="\n".join(program)+"\n",text=True,cwd=ROOT,
                            capture_output=True,check=True)
    (OUT/f"{source}-maple.log").write_text(result.stdout+result.stderr)
    rows = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("SIDE ")]
    if [int(row[0]) for row in rows] != list(range(len(points))) or "Error," in result.stdout+result.stderr:
        raise ValueError(f"Incomplete Maple run; see {source}-maple.log")
    with (OUT/f"{source}-maple.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("radius","distance",*(label.lower().replace(" ","-") for label in labels)))
        writer.writerows((*pt,*row[1:]) for pt,row in zip(points,rows,strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("measure","reference"))
    parser.add_argument("--volume",action="store_true",help="Generate the support-volume Maple reference")
    parser.add_argument("--device",default="cpu")
    options = parser.parse_args()
    if options.action == "measure":
        measure(options.device)
    else:
        make_reference(options.volume)
