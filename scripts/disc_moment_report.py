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

from check_disc_moments import GAPS, KERNELS, KNOTS, OUT, RADII, boundary_outside_support, physical_bounds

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


def sampled_rows(refs, grid, measured):
    rows = []
    for (rho,d),ref in refs.items():
        value = measured.get((rho,d))
        if value is None:
            i,j = int(rho*32)-1, round((d-rho+1)*256)
            if 0<=i<len(RADII) and 0<=j<len(GAPS) and RADII[i]==rho and RADII[i]+GAPS[j]==d:
                value = grid[i,j]
        if value is not None:
            rows.append([rho,d,*map(scalar,value),*ref])
    return rows


def knot_neighbours(name, rows, precision):
    """Match the nearest representable value and its two neighbours at each interior knot."""
    dtype = np.dtype(precision).type
    selected = []
    for row in rows:
        rho,d = row[:2]
        for knot in KNOTS.get(name,()):
            events = [dtype(e) for e in (rho+knot,rho-knot,knot-rho) if e>0]
            if any(d in (float(np.nextafter(e,dtype(0))),float(e),float(np.nextafter(e,dtype(np.inf))))
                   for e in events):
                selected.append(row)
                break
    if not selected:
        return None
    values = np.asarray(selected,dtype=float)
    errors = np.abs(values[:,2:4]-values[:,4:])
    peaks = errors.argmax(axis=0)
    return dict(count=len(selected),error=errors.max(axis=0).tolist(),
                reference=values[peaks,[4,5]].tolist())


def matched_errors(old_rows, new_rows):
    baseline = {tuple(r[:2]):r for r in old_rows}
    current = [r for r in new_rows if tuple(r[:2]) in baseline]
    previous = [baseline[tuple(r[:2])] for r in current]
    peak = np.max(np.abs(np.array(current)[:,4:]),axis=0)
    percentages = []
    for rows in (previous,current):
        values = np.array(rows,dtype=float)
        error = np.abs(values[:,2:4]-values[:,4:])
        percentages.append((100*error.max(axis=0)/peak).tolist())
    return dict(count=len(current),previous=percentages[0],current=percentages[1])


def plot_peak_errors(data):
    fig, axes = plt.subplots(1,2,figsize=(10.4,4.3),sharex=True,sharey=True,layout="constrained")
    for k,(ax,title) in enumerate(zip(axes,("Radial gradient","Direct Laplacian"))):
        for y,name in enumerate(KERNELS):
            matched = data["cuda-0/"+name]["float32"]["matched"]
            before,after = matched["previous"][k],matched["current"][k]
            ax.plot([after,before],[y,y],color="#81949a",linewidth=1.5)
            ax.scatter(before,y,facecolors="white",edgecolors="#9a492c",s=48,
                       label="Radial powers" if y==0 else None,zorder=2)
            ax.scatter(after,y,color="#167674",s=38,label="Factored" if y==0 else None,zorder=3)
        ax.set_xscale("log")
        ax.grid(axis="x",alpha=0.22)
        ax.set_title(title)
        ax.set_xlabel("Maximum error (% of sampled Maple peak)")
    axes[0].set_yticks(range(len(KERNELS)),KERNELS)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,-0.22),ncol=2,frameon=False)
    fig.suptitle("Disc fluxes · CUDA FP32 · matched locations for each kernel")
    fig.savefig(OUT/"factored-peak-errors.png",dpi=150)
    plt.close(fig)


def build():
    bounds = physical_bounds()
    data = {}
    images = []
    physical = RADII[:,None]+GAPS>=0
    for dev in DEVICES:
        for name in KERNELS:
            source = OUT.parent/"disc-factored"/name
            with (source/f"reference-{name}.csv").open() as f:
                refs = {(float(r),float(d)):[float(g),float(l)] for r,d,g,l in list(csv.reader(f))[1:]}
            entry = {}
            grids = []
            previous = []
            for p in PRECISIONS:
                folder = source/dev/p
                with np.load(folder/f"{name}.npz") as ds:
                    grid = ds["fields"]
                    measured = dict(zip(map(tuple,ds["tests"]),ds["values"]))
                grids.append(grid)
                rows = sampled_rows(refs, grid, measured)
                with np.load(OUT/dev/p/f"{name}.npz") as ds:
                    previous.append(ds["fields"])
                    old_rows = sampled_rows(refs,previous[-1],dict(zip(map(tuple,ds["tests"]),ds["values"])))
                matched = matched_errors(old_rows,rows)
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
                with (folder/"centred-moments.csv").open() as f:
                    checks = list(csv.DictReader(f))
                moments = [[float(r[field]) for field in ("rho","power","computed","maple")]
                           for r in checks if float(r["rho"])==float(r["d"])]
                seed_error = max(float(r["error_over_mass"]) for r in checks)
                contraction = []
                if name=="Wendland6":
                    with (OUT/dev/p/"wendland6-contraction.csv").open() as f:
                        for row in csv.DictReader(f):
                            rho,d = float(row["rho"]),float(row["d"])
                            k = int(row["flux"]=="laplacian")
                            val = grid[int(32*rho)-1,round((d-rho+1)*256),k]
                            contraction.append([row["flux"],rho,d,float(row["maple"]),float(row["warp_flux"]),float(val)])
                entry[p] = dict(rows=rows,moments=moments,contraction=contraction,seed_error=seed_error,
                                moment_count=len(checks),matched=matched,knot=knot_neighbours(name,rows,p),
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
            comparison = compare_fields(previous,grids,name,dev,("radial powers","factored kernel"))
            entry["comparison"] = len(images)
            images.append(base64.b64encode(comparison).decode())
            if dev=="cuda-0" and name=="Wendland6":
                (OUT/"wendland6-errors.png").write_bytes(comparison)
            data[dev+"/"+name] = entry
    plot_peak_errors(data)
    template = Path(__file__).with_suffix(".html.in").read_text()
    (OUT/"disc-fields.html").write_text(template.replace("{{DATA}}",json.dumps(data,allow_nan=False,separators=(",",":")))
                                      .replace("{{IMAGES}}",json.dumps(images)))
    print(OUT/"disc-fields.html")


if __name__=="__main__":
    build()
