"""Matched normalized fields and timings for the factored disc fluxes."""
import argparse
import csv
import numpy as np
from check_disc_moments import (OUT as PREVIOUS, ROOT, area_reference, measure_fields,
                                probes, reference_points, save_reference, boundary_outside_support,
                                RADII, GAPS, KERNELS, physical_bounds)

OUT = ROOT/"results/disc-factored"


def radial_probes(name, dtype):
    points = set(probes(name,dtype))
    # The unit-radius disc crosses the support rim for arbitrarily small d.
    for n in (12,20,24,26,40,53,56):
        points.add((1,2.0**-n))
    return sorted(points)


def measure(name, device):
    from disc_moments.factored import measurement_kernel
    sizes = [4096,65536,1048576] if device.startswith("cuda") else [4096,16384,65536]
    measure_fields(device,OUT/name,[name],measurement_kernel(name),"factored_disc_flux",sizes,5,radial_probes)


def references(name):
    folder = OUT/name
    old = {}
    for suffix in ("","-new-extrema"):
        path = PREVIOUS/f"reference-{name}{suffix}.csv"
        if suffix and not path.exists():
            continue
        with path.open() as f:
            for row in csv.DictReader(f):
                old[float(row["rho"]),float(row["d"])] = row
    points = sorted(set(reference_points(name,folder))-old.keys())
    indexed = list(enumerate(points))
    rows = area_reference(name,indexed,(165,215),"-extra",folder) if indexed else {}
    save_reference(name,points,rows,"-extra",folder)
    with (folder/f"reference-{name}-extra.csv").open() as f:
        for row in csv.DictReader(f):
            old[float(row["rho"]),float(row["d"])] = row
    with (folder/f"reference-{name}.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=["rho","d","gradient","laplacian"])
        writer.writeheader()
        writer.writerows(old[k] for k in sorted(old))


def primitives(name, device):
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from warpSPHBoundaries.fluxbridge.discs.factored import WIDTH, radial_measure
    width = WIDTH[name]
    vector = wp.types.vector(length=width, dtype=scalar_t)

    @wp.kernel(enable_backward=False)
    def evaluate(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        rho,d,q = coords[i,0],coords[i,1],coords[i,2]
        a = wp.abs(rho-d)
        b = rho+d
        rf,m = radial_measure(scalar_t(2)*a/(q+a),(b-q)/(scalar_t(2)*wp.min(rho,d)),
                              scalar_t(1)+(q-a)/(b+a),vector())
        for j in range(wp.static(width)):
            out[i,j] = m[j]

    refs = {}
    for line in (OUT/"maple-identities.log").read_text().splitlines():
        if line.startswith("CENTRED "):
            _,rho,d,q,j,val = line.split()
            refs.setdefault((float(rho),float(d),float(q)),{})[int(j)] = float(val)
    if len(refs)!=12 or any(set(m)!=set(range(14)) for m in refs.values()):
        raise ValueError("Incomplete Maple centred-moment reference")
    pts = sorted(refs)
    with wp.ScopedDevice(device):
        inputs = wp.array(pts,dtype=scalar_t)
        out = wp.empty((len(pts),width),dtype=scalar_t)
        wp.launch(evaluate,len(pts),inputs=[inputs,out])
        values = out.numpy()
    folder = OUT/name/device.replace(":","-")/scalar_t.__name__
    with (folder/"centred-moments.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["rho","d","q","power","computed","maple","error_over_mass"])
        for pt,row in zip(pts,values):
            for j,val in enumerate(row):
                ref = refs[pt][j]
                writer.writerow([*pt,j,float(val),ref,abs(float(val)-ref)/refs[pt][0]])


def verify(name):
    mask = RADII[:,None]+GAPS>=0
    grid_tangent = mask & (abs(GAPS)==1)
    bounds = physical_bounds()[name]
    enclosed = [line.split()[2:] for line in (OUT/"maple-identities.log").read_text().splitlines()
                if line.startswith(f"ENCLOSED {name} ")]
    if len(enclosed)!=1:
        raise ValueError("Missing Maple full-circle flux enclosure")
    rho,d,gmin,gmax,lmin,lmax = map(float,enclosed[0])
    failed = False
    with (OUT/name/"bounds-check.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["device","precision","grid_points","extra_probes","nonfinite","outward_gradient",
                         "excess_gradient","excess_laplacian","nonzero_tangent_or_miss","outside_nonzero_enclosure"])
        for dev in ("cpu","cuda-0"):
            for precision in ("float32","float64"):
                with np.load(OUT/name/dev/precision/f"{name}.npz") as ds:
                    fields = ds["fields"][mask]
                    probes = ds["values"]
                    all_values = np.vstack((fields,probes))
                    exterior = [boundary_outside_support(r,d) for r,d in ds["tests"]]
                    g,l = ds["fields"][int(32*rho)-1,round(256*(d-rho+1))]
                    nonzero_misses = np.count_nonzero(probes[exterior]) + np.count_nonzero(ds["fields"][grid_tangent])
                    counts = [np.count_nonzero(~np.isfinite(all_values)),np.count_nonzero(all_values[:,0]>0),
                              *np.sum(abs(all_values)>bounds,axis=0),nonzero_misses,
                              int(not (gmin<=g<=gmax and lmin<=l<=lmax))]
                    writer.writerow([dev,precision,len(fields),len(probes),*counts])
                    failed |= any(counts)
    if failed:
        raise SystemExit("Factored disc field violates a physical check; see bounds-check.csv")
    print(f"{name}: finite fluxes, inward gradient, magnitude bounds, exact misses and signed enclosure on CPU/CUDA in both precisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["measure","reference","primitives","verify"])
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    args = parser.parse_args()
    for name in args.kernels:
        if args.action=="measure":
            measure(name,args.device)
        elif args.action=="reference":
            references(name)
        elif args.action=="primitives":
            primitives(name,args.device)
        else:
            verify(name)
