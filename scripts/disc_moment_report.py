"""Portable normalized disc fields, mathematical bounds and matched Maple probes."""
import base64
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

from check_disc_moments import GAPS, KERNELS, OUT, RADII, boundary_outside_support, physical_bounds

DEVICES = ("cuda-0","cpu")
PRECISIONS = ("float32","float64")


def plot_grid(name, device, grids, bounds):
    fig, axes = plt.subplots(2,3,figsize=(12,6.2),layout="constrained",sharex=True,sharey=True)
    for k,label in enumerate(("Radial gradient hG","Direct Laplacian h²L₀")):
        a,b = (grid[:,:,k] for grid in grids)
        gap = abs(a.astype(float)-b)
        bound = bounds[k]
        limit = max(bound,np.nanmax(abs(a)),np.nanmax(abs(b)))
        norm = SymLogNorm(linthresh=bound,vmin=-limit,vmax=limit)
        # Zero and low values remain visible on a linear centre band.
        diff_norm = SymLogNorm(linthresh=1e-6,vmin=0,vmax=max(1e-6,np.nanmax(gap)))
        for col,(values,title) in enumerate(((a,"FP32"),(b,"FP64"),(gap,"|FP32 − FP64|"))):
            ax = axes[k,col]
            mesh = ax.pcolormesh(GAPS,RADII,values,shading="nearest",rasterized=True,
                                 cmap="RdBu_r" if col<2 else "magma",norm=norm if col<2 else diff_norm)
            colorbar = fig.colorbar(mesh,ax=ax,shrink=.9)
            if col<2:
                ticks = [bound]
                exponent = int(np.ceil(np.log10(8*bound)))
                while 10**exponent <= limit:
                    ticks.append(10**exponent)
                    exponent += 2
                colorbar.set_ticks([-v for v in reversed(ticks)] + [0] + ticks)
                colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos: f"{x:.2g}"))
            colorbar.ax.minorticks_off()
            ax.set_facecolor("#dce0e2")
            ax.axvline(0,color="grey",lw=.6)
            ax.plot(GAPS,(1-GAPS)/2,"--",color="grey",lw=.75)
            ax.set_yscale("log",base=2)
            ax.set_yticks([1/16,1/4,1,4,8],["1/16","1/4","1","4","8"])
            ax.set_ylim(RADII[0],RADII[-1])
            ax.set_xlim(-1,1)
            ax.set_title(f"{label} · {title}",fontsize=10)
            if not col: ax.set_ylabel("Disc radius R/h")
            if k: ax.set_xlabel("Signed gap (distance − radius) / h")
    fig.suptitle(f"{name} · {'CUDA' if device=='cuda-0' else 'CPU'} · unit support")
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=130)
    plt.close(fig)
    return buf.getvalue()


def compare_fields(previous, current, name, device, labels):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.7), sharex=True, sharey=True, layout="constrained")
    for k, label in enumerate(("Radial gradient hG", "Direct Laplacian h²L₀")):
        gaps = [abs(low[:,:,k].astype(float)-high[:,:,k]) for low,high in (previous,current)]
        top = max(1e-6, *(np.nanmax(gap) for gap in gaps))
        scale = SymLogNorm(linthresh=1e-6, vmin=0, vmax=top)
        for col,(ax,values) in enumerate(zip(axes[k],gaps)):
            image = ax.pcolormesh(GAPS,RADII,values,cmap="magma",norm=scale,shading="nearest")
            ax.set_facecolor("#dce0e2")
            ax.axvline(0,color="silver",lw=.6)
            ax.plot(GAPS,(1-GAPS)/2,"--",color="silver",lw=.7)
            ax.set_yscale("log",base=2)
            ax.set_yticks([1/16,1/4,1,4,8],["1/16","1/4","1","4","8"])
            ax.set(xlim=(-1,1),ylim=(RADII[0],RADII[-1]))
            if name=="Wendland6":
                rho,d = ((4.8125,4.40625),(.9375,.046875))[k]
                ax.plot(d-rho,rho,marker="o",ms=6,mfc="none",mec="white",mew=1.1)
            ax.set_title(label + " · " + labels[col],fontsize=11)
            if col==0:
                ax.set_ylabel("Disc radius R/h")
            if k==1:
                ax.set_xlabel("Signed gap / h")
        fig.colorbar(image,ax=axes[k].tolist(),label="|FP32 − FP64|")
    fig.suptitle(f"{name} · {'CUDA' if device=='cuda-0' else 'CPU'} · same scale within each row")
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=140)
    plt.close(fig)
    return buf.getvalue()


def scalar(value):
    return float(value) if np.isfinite(value) else None


def build():
    bounds = physical_bounds()
    data = {}
    images = []
    physical = RADII[:,None]+GAPS>=0
    for dev in DEVICES:
        for name in KERNELS:
            factored = name=="Wendland6"
            source = OUT.parent/"disc-wendland6" if factored else OUT
            refs = {}
            for suffix in (("",) if factored else ("","-new-extrema")):
                path = source/f"reference-{name}{suffix}.csv"
                if suffix and not path.exists():
                    continue
                with path.open() as f:
                    refs.update({(float(r),float(d)):[float(g),float(l)] for r,d,g,l in list(csv.reader(f))[1:]})
            entry = {}
            grids = []
            for p in PRECISIONS:
                folder = source/dev/p
                with np.load(folder/f"{name}.npz") as ds:
                    grid = ds["fields"]
                    measured = dict(zip(map(tuple,ds["tests"]),ds["values"]))
                grids.append(grid)
                rows = []
                for (rho,d),ref in refs.items():
                    value = measured.get((rho,d))
                    if value is None:
                        i,j = int(rho*32)-1, round((d-rho+1)*256)
                        if 0<=i<len(RADII) and 0<=j<len(GAPS) and RADII[i]==rho and RADII[i]+GAPS[j]==d:
                            value = grid[i,j]
                    if value is not None:
                        rows.append([rho,d,*map(scalar,value),*ref])
                if any(refs[(rho,d)]!=[0,0] for rho,d in measured if boundary_outside_support(rho,d)):
                    raise ValueError("Support-disjoint reference flux must vanish")
                if any(any(value!=0) for (rho,d),value in measured.items() if boundary_outside_support(rho,d)):
                    raise ValueError("Support-disjoint evaluator returned nonzero flux")
                with (folder/name/"throughput.csv").open() as f:
                    trials = list(csv.DictReader(f))
                    timing = [float(row["million_endpoints_per_s"]) for row in trials]
                    batches = [int(row["endpoint_evaluations"]) for row in trials]
                    device_rate = [
                        count / (1000 * float(row["cuda_event_ms"])) if row["cuda_event_ms"] else None
                        for count, row in zip(batches, trials)
                    ]
                hw = {}
                if dev=="cuda-0":
                    hw = json.loads((folder/"inventory-resources.json").read_text())
                moments_file = "centred-moments.csv" if factored else "contact-moments.csv"
                with (folder/moments_file).open() as f:
                    checks = list(csv.DictReader(f))
                moments = [[float(r[field]) for field in ("rho","power","computed","maple")]
                           for r in checks if not factored or float(r["rho"])==float(r["d"])]
                contraction = []
                if factored:
                    seed_error = max(float(r["error_over_mass"]) for r in checks)
                    with (OUT/dev/p/"wendland6-contraction.csv").open() as f:
                        for row in csv.DictReader(f):
                            rho,d = float(row["rho"]),float(row["d"])
                            k = int(row["flux"]=="laplacian")
                            val = grid[int(32*rho)-1,round((d-rho+1)*256),k]
                            contraction.append([row["flux"],rho,d,float(row["maple"]),float(row["warp_flux"]),float(val)])
                else:
                    with (folder/"elliptic-seeds.csv").open() as f:
                        seed_error = max(float(r["relative_error"]) for r in csv.DictReader(f))
                entry[p] = dict(rows=rows,moments=moments,contraction=contraction,seed_error=seed_error,
                                batches=batches,rate=timing,device_rate=device_rate,registers=hw.get("registers_per_thread"),
                                local=hw.get("local_bytes_per_thread"),spill=hw.get("offline_ptxas"),
                                occupancy=hw.get("theoretical_occupancy_percent"),
                                nonfinite=int(np.sum(~np.isfinite(grid[physical]))),
                                outward=int(np.sum(grid[:,:,0][physical]>0)),
                                exceed=[int(np.sum(abs(grid[:,:,k][physical])>bounds[name][k])) for k in range(2)])
            png = plot_grid(name,dev,grids,bounds[name])
            if name=="Wendland4" and dev=="cuda-0":
                (OUT/"wendland4-fields.png").write_bytes(png)
            entry["image"] = len(images)
            entry["bounds"] = bounds[name]
            images.append(base64.b64encode(png).decode())
            baseline = OUT/dev if factored else OUT.parent/"disc-forward-baseline"/dev
            labels = ("radial powers","factored kernel") if factored else ("forward powers","Carlson coefficients")
            if all((baseline/p/f"{name}.npz").exists() for p in PRECISIONS):
                previous = []
                for p in PRECISIONS:
                    with np.load(baseline/p/f"{name}.npz") as ds:
                        previous.append(ds["fields"])
                comparison = compare_fields(previous,grids,name,dev,labels)
                entry["comparison"] = len(images)
                images.append(base64.b64encode(comparison).decode())
                if dev=="cuda-0" and name=="Wendland6":
                    (OUT/"wendland6-errors.png").write_bytes(comparison)
            data[dev+"/"+name] = entry
    template = Path(__file__).with_suffix(".html.in").read_text()
    (OUT/"disc-fields.html").write_text(template.replace("{{DATA}}",json.dumps(data,allow_nan=False,separators=(",",":")))
                                      .replace("{{IMAGES}}",json.dumps(images)))
    print(OUT/"disc-fields.html")


if __name__=="__main__":
    build()
