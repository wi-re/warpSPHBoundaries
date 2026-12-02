"""Evaluate normalized disc term families and their independent Maple probes."""
import argparse
from fractions import Fraction
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from check_disc_moments import KERNELS, ROOT, measure_fields, probes

OUT = ROOT / "results/disc-inventory"
# Names match the component order of the Warp entry points and the Maple oracle.
FIELDS = {
    "volume": ("Occupancy", "First mass moment x", "Morris scalar",
               "Gradient moment xx", "Gradient moment yy", "Radial second derivative",
               "First Laplacian moment x"),
    "tensor": ("Projected xx", "Projected yy", "Projected xy", "Radial Hessian xx",
               "Radial Hessian yy", "Radial Hessian xy", "Approach projected xx",
               "Approach projected yy", "Approach projected xy"),
    "surface": ("Exposed angle", "Exposed length", "Exposed first moment x", "Exposed first moment y",
                "Exposed W", "Exposed xW", "Exposed yW", "Exposed cone",
                "Cone gradient x", "Cone gradient y", "Lens area", "Half-plane area",
                "Cutoff length", "Cutoff W", "Cutoff xW", "Cutoff yW",
                "Cutoff K1", "Cutoff xK1", "Cutoff yK1", "Cutoff tangent K1"),
}


def run_reference(name, extra=None):
    OUT.mkdir(exist_ok=True, parents=True)
    stem = name
    if extra is not None:
        extra = sorted(set(extra)-reference(name).keys())
        if not extra:
            return
        digest = hashlib.sha256(repr([(float(r),float(d)) for r,d in extra]).encode()).hexdigest()[:12]
        stem = f"{name}-extrema-{digest}"
    script = OUT / (stem + ".mpl")
    lines = [f'profileName := "{name}":']
    if extra is not None:
        pairs = ",".join(f"[{Fraction(float(r))},{Fraction(float(d))}]" for r,d in extra)
        lines.append(f"points := [{pairs}]:")
    script.write_text("\n".join([*lines, 'read "maple/57_disc_inventory.mpl":', "quit:"]))
    executable = os.environ.get("MAPLE") or shutil.which("maple") or Path.home()/"maple2026/bin/maple"
    proc = subprocess.run([executable, "-q", script], cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, check=True)
    (OUT/(stem+".log")).write_text(proc.stdout)
    reference_rows(name, stem)


def reference_rows(name, stem):
    result = {}
    lines = (OUT/(stem+".log")).read_text().splitlines()
    if f"PASS Disc inventory reference {name}" not in lines or any("Error," in l for l in lines):
        raise ValueError(f"Incomplete Maple run {stem}")
    for line in lines:
        if line.startswith("REF "):
            _, profile, radius, distance, family, slot, value = line.split()
            if profile != name:
                raise ValueError(f"Wrong reference profile {profile}")
            row = result.setdefault((float(Fraction(radius)),float(Fraction(distance))), {})
            row[family,int(slot)] = float(value)
    expected = {(g,j) for g,terms in FIELDS.items() for j in range(len(terms))}
    if not result or any(r.keys()!=expected or not np.isfinite(list(r.values())).all()
                         for r in result.values()):
        raise ValueError(f"Incomplete reference components in {stem}")
    return result


def reference(name):
    rows = reference_rows(name,name)
    for log in sorted(OUT.glob(name+"-extrema*.log")):
        rows.update(reference_rows(name,log.stem))
    return rows


def measure(family, device, names):
    def samples(name, dtype):
        return sorted(set(reference_rows(name,name)) | set(probes(name,dtype)))

    sizes = [4096,65536,1048576] if device.startswith("cuda") else [4096,16384,65536]
    if family in ("volume","tensor"):
        if family=="volume":
            from disc_moments.volume import measurement_kernel
        else:
            from disc_moments.tensor import measurement_kernel
        from warpSPHCore.wp_type_config import scalar_t

        folder = OUT/family/device.replace(':','-')/scalar_t.__name__
        for name in names:
            measure_fields(device,OUT/family,[name],measurement_kernel(name),"disc_"+family,
                           sizes,3,samples,width=len(FIELDS[family]))
            if device.startswith("cuda"):
                for filename in ("inventory-resources.json", "inventory-grid.ptx",
                                 "inventory-grid.cubin", "ptxas.log"):
                    receipt = folder/filename
                    if receipt.exists():
                        receipt.replace(folder/name/filename)
        return
    from disc_moments.surface import measure_surface as entry

    measure_fields(device,OUT/family,names,entry,"disc_"+family,sizes,3,
                   samples, width=len(FIELDS[family]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["reference","measure","extrema","report"])
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--families",choices=FIELDS,nargs="+",default=list(FIELDS))
    p.add_argument("--kernels",choices=KERNELS,nargs="+",default=KERNELS)
    a = p.parse_args()
    if a.action=="reference":
        for kernel in a.kernels:
            run_reference(kernel)
    elif a.action=="measure":
        for family in a.families:
            measure(family,a.device,a.kernels)
    elif a.action=="extrema":
        from disc_inventory_report import extrema
        for kernel in a.kernels:
            run_reference(kernel,extrema(kernel))
    else:
        from disc_inventory_report import report
        report()
