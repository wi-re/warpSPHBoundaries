"""Measure exact-form circular arc fluxes in the normalized (rho, d) plane."""
import argparse
import csv
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from plot_polyhedral_face import KERNELS, ROOT

OUT = ROOT / "results/disc-moments"
RADII = np.arange(1,257)/32
GAPS = np.arange(-256,257)/256
KNOTS = {"QuarticSpline":(1/5,3/5), "QuinticSpline":(1/3,2/3),
         "CubicSpline":(.5,), "B7":(1/7,3/7,5/7)}


def probes(kernel, dtype):
    points = set()
    for rho in (1/8,1/2,1,2,4,8):
        for gap in (-1,-.75,-.5,-.25,0,.25,.5,.75,1):
            if rho+gap>=0:
                points.add((rho,rho+gap))
        points.update((rho,d) for d in (0,2**-20,2**-10))
        # Near/far knot contact and the support rim on their representable neighbours.
        for event in [rho, *(d for k in (*KNOTS.get(kernel,()),1)
                              for d in (rho+k,rho-k,k-rho))]:
            if event>0:
                x = dtype(event)
                points.update((rho,float(d)) for d in
                              (np.nextafter(x,dtype(0)),x,np.nextafter(x,dtype(np.inf))))
    return sorted(points)


def measure(device):
    from disc_moments.arc import measure_arc
    measure_fields(device, OUT, KERNELS, measure_arc, "disc_gradient_laplacian",
                   [4096,65536,1048576],5)


def measure_fields(device, destination, kernels, entry, label, batch_sizes, repeats, probe_points=probes, width=2,
                   resource_folder=None, extra_inputs=()):
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    from benchmark_special_functions import time_evaluations
    from straight_moments.edge_resources import capture

    precision = scalar_t.__name__
    dtype = np.dtype(precision).type
    root = destination/device.replace(':','-')/precision
    root.mkdir(parents=True,exist_ok=True)
    dev = wp.get_device(device)
    rho, gap = np.meshgrid(RADII,GAPS,indexing="ij")
    d = rho+gap
    mask = d>=0
    with wp.ScopedDevice(dev):
        for name in kernels:
            tests = np.array(probe_points(name,dtype),dtype=dtype)
            coords = np.vstack([np.column_stack([rho[mask],d[mask]]),tests])
            chart = coords.astype(dtype, copy=False)
            if name != "Geometry":
                k = KernelFunctions[name].value
                chart = np.column_stack([coords,np.full(len(coords),k)]).astype(dtype)
            inputs = wp.array(chart,dtype=scalar_t)
            output = wp.empty((len(chart),width),dtype=scalar_t)
            wp.launch(entry,len(chart),inputs=[inputs,*extra_inputs],outputs=[output],device=dev)
            rows = output.numpy()
            fields = np.full((*rho.shape,width),np.nan,dtype=dtype)
            fields[mask] = rows[:mask.sum()]
            np.savez_compressed(root/f"{name}.npz",fields=fields,tests=tests,values=rows[mask.sum():])
            if not batch_sizes:
                continue
            bench = root/name
            bench.mkdir(exist_ok=True)
            # Repeated draws from valid interacting geometries. Exclude exact zero-flux
            # misses and randomize chart order to populate all warp lanes.
            pool = chart[:mask.sum()][abs(gap[mask])<1]
            ids = np.random.default_rng(3921).integers(len(pool),size=max(batch_sizes))
            time_evaluations(wp.array(pool[ids],dtype=scalar_t),dev,batch_sizes,repeats,
                             bench,[(label,entry,width)], extra_inputs=extra_inputs)
        if dev.is_cuda:
            capture(entry,dev,256,resource_folder or root,shutil.which("ptxas"))


def primitive_checks(device):
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from disc_moments.arc import interval_powers

    @wp.kernel(enable_backward=False)
    def evaluate(coords: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
        i = wp.tid()
        rho = coords[i,0]
        d = coords[i,1]
        q = coords[i,2]
        moments, angular = interval_powers(wp.abs(rho-d),rho+d,scalar_t(4)*rho*d,q,11)
        for slot in range(15):
            out[i,slot] = moments[slot]
            out[i,15+slot] = angular[slot]

    # CONTACT records contain M0 through M13. SEED records contain M-1, M0, M1.
    contact, seeds, powers, angles = {}, {}, {}, {}
    for line in (OUT/"maple-identities.log").read_text().splitlines():
        if line.startswith("CONTACT "):
            _,r,n,v = line.split()
            contact[(float(r),float(r),1.0),int(n)] = float(v)
        elif line.startswith(("SEED ", "POWER ", "ANGLE ")):
            kind,r,d,q,n,v = line.split()
            reference = {"SEED": seeds, "POWER": powers, "ANGLE": angles}[kind]
            reference[(float(r),float(d),float(q)),int(n)] = float(v)
    if [len(group) for group in (contact,seeds,powers,angles)] != [70,21,84,77]:
        raise ValueError("Run the Maple normalized primitive checks first")
    coords = sorted({pt for pt,n in contact.keys() | seeds.keys()})
    with wp.ScopedDevice(device):
        out = wp.empty((len(coords),30),dtype=scalar_t)
        wp.launch(evaluate,len(coords),inputs=[wp.array(coords,dtype=scalar_t),out])
        values = dict(zip(coords,out.numpy()))
    folder = OUT/device.replace(':','-')/scalar_t.__name__
    for filename,reference in [("contact-moments",contact),("elliptic-seeds",seeds),
                               ("off-contact-powers",powers),("angular-powers",angles)]:
        with (folder/f"{filename}.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["rho","d","q","power","computed","maple","relative_error"])
            for (pt,n),ref in reference.items():
                value = float(values[pt][n+1+(15 if reference is angles else 0)])
                writer.writerow([*pt,n,value,ref,abs(value-ref)/ref])
    wendland_contraction(folder)


def wendland_contraction(folder):
    """Recombine measured Warp moments with Maple weights to isolate the final sum."""
    weights = {}
    exact = {}
    for line in (OUT/"maple-identities.log").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "WEIGHT":
            _,rho,d,n,*coefficients = fields
            weights.setdefault((float(rho),float(d)),{})[int(n)] = list(map(Decimal,coefficients))
        elif fields and fields[0] in ("SEED","POWER","ANGLE"):
            kind,rho,d,q,n,value = fields
            exact[float(rho),float(d),kind=="ANGLE",int(n)] = Decimal(value)
    measured = {}
    for name in ("elliptic-seeds","off-contact-powers","angular-powers"):
        with (folder/f"{name}.csv").open() as f:
            for row in csv.DictReader(f):
                key = (float(row["rho"]),float(row["d"]),name=="angular-powers",int(row["power"]))
                measured[key] = Decimal.from_float(float(row["computed"]))
    with np.load(folder/"Wendland6.npz") as dataset:
        grid = dataset["fields"]
    with (folder/"wendland6-contraction.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["rho","d","flux","maple","from_warp_moments","warp_flux","sum_abs_over_abs_sum"])
        for (rho,d),coeffs in weights.items():
            for k,name in enumerate(("gradient","laplacian")):
                sums = []
                for source in (exact,measured):
                    terms = []
                    for n,(g,l,delta_l) in coeffs.items():
                        if k==0:
                            terms.append(g*source[rho,d,True,n-2])
                        else:
                            terms.append(l*source[rho,d,False,n]+delta_l*source[rho,d,False,n-2])
                    sums.append(sum(terms))
                    if source is exact:
                        condition = sum(map(abs,terms))/abs(sums[0])
                output = grid[int(32*rho)-1,int((d-rho+1)*256),k]
                writer.writerow([rho,d,name,*sums,repr(float(output)),condition])


def reference_points(name, output=OUT):
    points = set()
    for dev in ("cpu","cuda-0"):
        paths = [output/dev/p/f"{name}.npz" for p in ("float32","float64")]
        with np.load(paths[0]) as low, np.load(paths[1]) as high:
            points.update(map(tuple,low["tests"]))
            points.update(map(tuple,high["tests"]))
            diff = abs(low["fields"].astype(float)-high["fields"])
            for radius in (.125,.5,1,2,4,8):
                i = int(32*radius)-1
                for k in range(2):
                    j = np.nanargmax(diff[i,:,k])
                    points.add((radius,radius+GAPS[j]))
            for k in range(2):
                i,j = np.unravel_index(np.nanargmax(diff[:,:,k]),diff.shape[:2])
                points.add((RADII[i],RADII[i]+GAPS[j]))
    return sorted((float(r),float(d)) for r,d in points)


def area_reference(name, indexed_points, digits, suffix, output=OUT):
    maple = os.environ.get("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    lines = ['read "maple/moment_reference.mpl":']
    low, high = digits
    for i,(r,d) in indexed_points:
        args = f'["disc",[0,0],{Fraction(r)}],[{Fraction(d)},0],1,"{name}"'
        lines.extend([f'g:=MomentReference:-Gradient({args})[1]:',
                      f'l:=MomentReference:-Laplacian({args}):',
                      f'printf("ROW {i} %.26e %.26e %.26e %.26e\\n",evalf[{low}](g),evalf[{low}](l),evalf[{high}](g),evalf[{high}](l)):'])
    script = output/f"reference-{name}{suffix}.mpl"
    script.write_text("\n".join(lines+["quit:"]))
    proc = subprocess.run([maple,"-q",str(script)],cwd=ROOT,text=True,capture_output=True,check=True)
    log = proc.stdout+proc.stderr
    (output/f"maple-{name}{suffix}.log").write_text(log)
    return reference_rows(log, indexed_points)


def reference_rows(log, indexed_points):
    rows = {int(fields[1]):fields[2:] for line in log.splitlines() if line.startswith("ROW ")
            for fields in [line.split()]}
    if "Error," in log or set(rows)!=set(i for i,_ in indexed_points):
        raise ValueError("Incomplete Maple area reference")
    return rows


def reference_agrees(row):
    g1,l1,g2,l2 = map(Decimal,row)
    return all(abs(a-b)<=abs(b)*Decimal("1e-22")+Decimal("1e-145")
               for a,b in ((g1,g2),(l1,l2)))


def save_reference(name, points, rows, suffix="", output=OUT):
    # At the nearest binary64 grazing neighbours the exact flux can be 1e-126.
    # Increase the oracle precision only for points whose two evaluations disagree.
    unresolved = [(i,pt) for i,pt in enumerate(points) if not reference_agrees(rows[i])]
    if unresolved:
        rows.update(area_reference(name,unresolved,(215,265),suffix+"-grazing",output))
    for i,pt in enumerate(points):
        if not reference_agrees(rows[i]):
            raise ValueError(f"Reference precisions disagree at {name} {pt}")
    with (output/f"reference-{name}{suffix}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["rho","d","gradient","laplacian"])
        for i,pt in enumerate(points):
            writer.writerow([*pt,*rows[i][2:]])
    print(name,len(points),flush=True)


def reference_kernel(name):
    points = reference_points(name)
    rows = area_reference(name,list(enumerate(points)),(165,215),"")
    save_reference(name,points,rows)


def reference_new_extrema(name):
    """Supplement a previous field's Maple probes with this field's new extrema."""
    with (OUT/f"reference-{name}.csv").open() as f:
        previous = {(float(r["rho"]),float(r["d"])) for r in csv.DictReader(f)}
    points = [point for point in reference_points(name) if point not in previous]
    suffix = "-new-extrema"
    rows = area_reference(name,list(enumerate(points)),(165,215),suffix) if points else {}
    save_reference(name,points,rows,suffix)


def physical_bounds():
    bounds = {}
    for line in (OUT/"maple-identities.log").read_text().splitlines():
        if line.startswith("BOUND "):
            _,name,g,l = line.split()
            bounds[name] = [float(g),float(l)]
    if set(bounds)!=set(KERNELS):
        raise ValueError("Run maple/55_disc_arc_flux.mpl to obtain all seven flux bounds")
    return bounds


def boundary_outside_support(rho, distance):
    """Compare exact copies of the represented inputs at internal and external tangency."""
    return abs(Fraction(float(rho)) - Fraction(float(distance))) >= 1


def check_fields():
    """Falsify the arc candidate on normalized physical outputs, independently of FP64."""
    bounds = physical_bounds()
    valid = RADII[:,None]+GAPS>=0
    failed = False
    with (OUT/"bounds-check.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["device","precision","kernel","valid_queries","nonfinite","outward_gradient",
                         "gradient_above_bound","laplacian_above_bound","nonzero_miss_or_tangency"])
        for device in ("cpu","cuda-0"):
            for precision in ("float32","float64"):
                for name in KERNELS:
                    with np.load(OUT/device/precision/f"{name}.npz") as ds:
                        fields = ds["fields"][valid]
                        pair = ds["tests"]
                        disjoint = [boundary_outside_support(rho,d) for rho,d in pair]
                        misses = np.count_nonzero(ds["values"][disjoint])
                    counts = [np.count_nonzero(~np.isfinite(fields)),np.count_nonzero(fields[:,0]>0),
                              *np.sum(abs(fields)>bounds[name],axis=0),misses]
                    writer.writerow([device,precision,name,len(fields),*counts])
                    failed |= any(counts)
    print(OUT/"bounds-check.csv")
    if failed:
        raise SystemExit("The disc candidate violates a normalized physical condition; see bounds-check.csv")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","reference","new-extrema","verify","primitives"])
    parser.add_argument("--kernels",nargs="+",choices=KERNELS,default=KERNELS,help="Reference profiles to run")
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    if args.action=="measure":
        measure(args.device)
    elif args.action=="primitives":
        primitive_checks(args.device)
    elif args.action=="verify":
        check_fields()
    else:
        with ThreadPoolExecutor(max_workers=3) as workers:
            evaluate = reference_new_extrema if args.action=="new-extrema" else reference_kernel
            list(workers.map(evaluate,args.kernels))
