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
QUADRATIC_LABELS = ("Second Laplacian moment xx", "Second Laplacian moment yy",
                    "Quadratic Laplacian trace")
FIELDS = {
    "volume": ("Occupancy", "First mass moment x", "Morris scalar",
               "Gradient moment xx", "Gradient moment yy", "Radial second derivative",
               "First Laplacian moment x", *QUADRATIC_LABELS),
    "tensor": ("Projected xx", "Projected yy", "Projected xy", "Radial Hessian xx",
               "Radial Hessian yy", "Radial Hessian xy", "Approach projected xx",
               "Approach projected yy", "Approach projected xy"),
    "surface": ("Exposed angle", "Exposed length", "Exposed first moment x", "Exposed first moment y",
                "Exposed W", "Exposed xW", "Exposed yW", "Exposed cone",
                "Cone gradient x", "Cone gradient y", "Lens area", "Half-plane area",
                "Cutoff length", "Cutoff W", "Cutoff xW", "Cutoff yW",
                "Cutoff K1", "Cutoff xK1", "Cutoff yK1", "Cutoff tangent K1"),
}


VOLUME_REQUESTS = tuple(label.lower().replace(" ", "-") for label in FIELDS["volume"])
EXTREMA_SUFFIX = "-extrema-volume-quadratic-"


def run_reference(name, extra=None):
    OUT.mkdir(exist_ok=True, parents=True)
    stem = name
    if extra is not None:
        extra = sorted(set(extra)-reference(name).keys())
        if not extra:
            return
        digest = hashlib.sha256(repr([(float(r),float(d)) for r,d in extra]).encode()).hexdigest()[:12]
        stem = f"{name}{EXTREMA_SUFFIX}{digest}"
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
    for log in sorted(OUT.glob(name+EXTREMA_SUFFIX+"*.log")):
        rows.update(reference_rows(name,log.stem))
    return rows


def measure(family, device, names, volume_requests=None):
    def samples(name, dtype):
        return sorted(set(reference_rows(name,name)) | set(probes(name,dtype)))

    sizes = [4096,65536,1048576] if device.startswith("cuda") else [4096,16384,65536]
    if family == "volume":
        from disc_moments.volume import measurement_kernel
        from warpSPHCore.wp_type_config import scalar_t

        for term in VOLUME_REQUESTS if volume_requests is None else volume_requests:
            destination = OUT / family / term
            for name in names:
                entry = measurement_kernel(name, VOLUME_REQUESTS.index(term))
                resources = destination / device.replace(":", "-") / scalar_t.__name__ / name
                measure_fields(device, destination, [name], entry, term, sizes, 3, samples,
                               width=1, resource_folder=resources)
        return
    if family == "tensor":
        from disc_moments.tensor import measurement_kernel
        from warpSPHCore.wp_type_config import scalar_t

        folder = OUT/family/device.replace(':','-')/scalar_t.__name__
        for name in names:
            measure_fields(device,OUT/family,[name],measurement_kernel(name),"disc_"+family,
                           sizes,3,samples,width=len(FIELDS[family]),resource_folder=folder/name)
        return
    from disc_moments.surface import measure_surface as entry

    measure_fields(device,OUT/family,names,entry,"disc_"+family,sizes,3,
                   samples, width=len(FIELDS[family]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["reference","measure","extrema","report"])
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--families",choices=FIELDS,nargs="+")
    p.add_argument("--volume-terms",choices=VOLUME_REQUESTS,nargs="+",
                   help="Measure each named disc volume scalar in its own launch.")
    p.add_argument("--kernels",choices=KERNELS,nargs="+",default=KERNELS)
    a = p.parse_args()
    if a.volume_terms and (a.action != "measure" or (a.families and "volume" not in a.families)):
        p.error("--volume-terms requires a volume measurement")
    if a.action=="reference":
        for kernel in a.kernels:
            run_reference(kernel)
    elif a.action=="measure":
        families = a.families or (["volume"] if a.volume_terms else list(FIELDS))
        for family in families:
            measure(family,a.device,a.kernels,a.volume_terms)
    elif a.action=="extrema":
        from disc_inventory_report import extrema
        for kernel in a.kernels:
            run_reference(kernel,extrema(kernel))
    else:
        from disc_inventory_report import report
        report()
