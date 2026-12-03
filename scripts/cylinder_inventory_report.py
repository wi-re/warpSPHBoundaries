"""Render the normalized cylinder fields using the straight-edge inventory viewer."""
import base64
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex

from cylinder_gradient_report import FILENAME as GRADIENT_REPORT, OUT as GRADIENT_RESULTS
from check_cylinder_geometry import LABELS, OUT
from check_cylinder_axis import KERNELS
from check_disc_moments import GAPS, RADII
from disc_inventory_report import (DEVICES, EXTRA_METRICS, PRECISIONS, VALID, cost, field_samples,
                                  metric_definitions, port_field, timing_rows)
from straight_moments.edge_report import standalone_report


def references(label):
    source = "volume" if label == "Support volume" else "side"
    with (OUT/f"{source}-maple.csv").open() as f:
        return {(float(r["radius"]),float(r["distance"])): [float(r[label.lower().replace(" ","-")])]
                for r in csv.DictReader(f)}


def device_report(device, chart, bundle):
    fields = {}
    metrics = metric_definitions()
    for p in ("fp32","fp64"):
        metrics[f"throughput-{p}"]["unit"] = "Million query–cylinder interactions/s"
    for label in LABELS:
        term = label.lower().replace(" ","-")
        key = term+"-Geometry"
        grids, probes, rates, resources = [], [], [], {}
        for precision in PRECISIONS:
            directory = OUT/term/device/precision
            with np.load(directory/"Geometry.npz") as data:
                grids.append(data["fields"][:,:,0])
                probes.append(dict(zip(map(tuple, data["tests"]),data["values"],strict=True)))
            speed,allocation = cost(directory,"Geometry",device)
            rates.append(speed)
            if device=="cuda-0":
                resources[precision] = allocation
        delta = abs(grids[0].astype(float)-grids[1])
        j,i = np.unravel_index(np.nanargmax(delta),delta.shape)
        peak = float(np.nanmax(abs(grids[1])))
        samples = field_samples(references(label),"flux",0,grids,probes)
        timings = timing_rows(*rates)
        diagnostics = []
        vals = {"precision-gap":100*float(delta[j,i])/peak,"speed-ratio":timings[-1][3]}
        for index, (precision, short, suffix) in enumerate(zip(PRECISIONS,("fp32","fp64"),("","-64"),strict=True)):
            measured = [s for s in samples if s[short+"_error"] is not None]
            worst = max(measured,key=lambda s:s[short+"_error"])
            error = worst[short+"_error"]
            wrong = grids[index][VALID & (grids[index]<0)]
            max_wrong = float(-np.min(wrong)) if wrong.size else 0.
            diagnostics.append([int(wrong.size),max_wrong])
            nonfinite = int((~np.isfinite(grids[index][VALID])).sum()) + sum(
                int(not np.isfinite(v[0])) for v in probes[index].values())
            allocation = resources.get(precision,{})
            values = {"maple-error":error,"maple-peak":100*error/peak,
                      "maple-local":100*error/abs(worst["maple"]) if worst["maple"] else None,
                      "nonfinite":nonfinite,"sign":100*max_wrong/peak,
                      "registers":allocation.get("registers_per_thread"),
                      "local-memory":allocation.get("local_bytes_per_thread"),
                      "spill-load":allocation.get("offline_ptxas",{}).get("spill_load_bytes"),
                      "spill-store":allocation.get("offline_ptxas",{}).get("spill_store_bytes")}
            vals.update({name+suffix:value for name,value in values.items()})
            vals["throughput-"+short] = timings[-1][index+1]
            print(device, label, short, "Maple checks",len(measured),"error / peak (%)",100*error/peak,
                  "at gap, radius",worst["position"], "nonfinite", nonfinite)
        for name,value in vals.items():
            metrics[name]["values"][key] = value
        fields[key] = dict(label=label,kernel="Geometry",asset=port_field(bundle,device,key,grids),
                           gap_point=[int(i),int(j)],peak=peak,samples=samples,timings=timings,
                           diagnostics=diagnostics,resources=resources,
                           timingNote="One scalar per query and cylinder. Randomized interacting pairs. Median warmed wall time.",
                           resourceNote="CUDA allocations and offline spill counts for this single-output entry.")
    palettes = {p:[to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("viridis","magma")}
    return dict(device=device.replace("-",":"),chart=chart,profiles=[(k.removesuffix("-Geometry"),f["label"]) for k,f in fields.items()],
                kernels=["Geometry"],fields=fields,
                context=f"{VALID.sum():,} valid queries · unit support · cylinder radius and distance to its axis",
                geometry=[],metrics=metrics,palettes=palettes,
                x=GAPS.tolist(),y=RADII.tolist(),resources=(
                    "<section><p>CUDA allocations come from the driver. Achieved occupancy and executed spill traffic were not measured.</p></section>"
                    if device=="cuda-0" else ""))


def axis_figure():
    """Show the one-dimensional coaxial slice separately from the off-axis chart."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    axis_dir = OUT.parent/"cylinder-axis"
    device = axis_dir/"cuda-0-float32"
    with (device/"signed-errors.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["support"])==1]
    fig, axes = plt.subplots(1,3,figsize=(13,4.6),width_ratios=[1,1,1.25],layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for ax,term,title in zip(axes,("occupancy","laplacian"),("Occupancy λ","Direct Laplacian h²L₀")):
        for color,kernel in zip(colors,KERNELS):
            pairs = sorted((float(r["radius"]),float(r["value"])) for r in rows
                           if r["term"]==term and r["kernel"]==kernel)
            ax.plot(*zip(*pairs),color=color,label=kernel,linewidth=1.6)
        ax.set(xlabel="Cylinder radius R/h",title=title,xlim=(0,1))
        ax.grid(alpha=.22)
    axes[0].legend(frameon=False,fontsize=8)
    maxima = []
    for dev in ("cpu","cuda-0"):
        summary = json.loads((axis_dir/(dev+"-float32")/"summary.json").read_text())
        maxima.extend([[summary[k][term]["max_error_percent_of_peak"] for k in KERNELS]
                       for term in ("occupancy","laplacian")])
    ax = axes[2]
    values = np.asarray(maxima).T
    ax.imshow(values,aspect="auto",norm=LogNorm(1e-5,.1),cmap="magma")
    for (i,j),value in np.ndenumerate(values):
        ax.text(j,i,f"{value:.1g}",ha="center",va="center",fontsize=8,
                color="black" if value>.006 else "white")
    ax.set_xticks(range(4),["CPU λ","CPU L₀","GPU λ","GPU L₀"])
    ax.set_yticks(range(len(KERNELS)),KERNELS)
    ax.set_title("FP32 error / Maple peak (%)")
    fig.suptitle("Queries on the cylinder axis",fontsize=16)
    path = OUT/"cylinder-axis.png"
    fig.savefig(path,dpi=135)
    plt.close(fig)
    return path


def report():
    bundle = OUT/"inventory"
    chart = dict(title="Infinite cylinder integral inventory",termHeading="Cylinder term",
                 axes=["Signed gap (d − R)/h","Cylinder radius R/h"],sampleColumns=["Signed gap / h","Radius / h"],
                 contactX=0,gridNote=" · dashed line at wall contact · gray outside the physical chart.",
                 timingTitle="Timing by batch size",batchHeading="Interactions",defaultMetric="maple-peak",
                 defaultQuantity="peak",defaultField="support-volume-Geometry",extraMetrics=EXTRA_METRICS,
                 cudaMetrics=["registers","local-memory","spill-load","spill-store"])
    devices=[]
    for dev in DEVICES:
        (bundle/"fields"/dev).mkdir(parents=True,exist_ok=True)
        devices.append(device_report(dev,chart,bundle))
    template = Path(__file__).parent/"straight_moments/edge_report.html"
    axis_image = base64.b64encode(axis_figure().read_bytes()).decode("ascii")
    appendix = (f'<section><h2>Kernel-weighted terms on the axis</h2><img width="1400" style="max-width:100%;height:auto" '
                f'alt="Axis occupancy and Laplacian curves with FP32 errors by kernel" src="data:image/png;base64,{axis_image}">'
                '<p>Lines show GPU FP32 values at unit support. Each percentage divides the largest sampled absolute error '
                'by the largest absolute Maple value of that same kernel and term, with the Laplacian scaled by h². '
                'The axis sweep includes 79 queries per kernel and precision.</p></section>')
    if (GRADIENT_RESULTS/GRADIENT_REPORT).is_file():
        appendix += (
            f'<section><h2>Off-axis Wendland2 gradient</h2><p>Explore the '
            f'<a href="../{GRADIENT_RESULTS.name}/{GRADIENT_REPORT}">cylinder gradient measurements</a>, '
            'including spatial reference errors, the clipped assembly with a supplied Appell value and '
            'the whole-ring CUDA timing sweep.</p></section>'
        )
    page = template.read_text().replace('</main>',appendix+'</main>')
    return standalone_report(bundle,page,devices,path=OUT/"cylinder-inventory.html")


if __name__=="__main__":
    print(report())
