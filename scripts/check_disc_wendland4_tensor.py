"""Compare the factored Wendland4 tensor with archived fields and Maple."""
import csv

import numpy as np

from check_disc_inventory import FIELDS, OUT, ROOT, reference, run_reference
from check_disc_moments import GAPS, RADII
from disc_inventory_report import DEVICES, PRECISIONS, VALID, cost, grid_index, location

FOLDER = ROOT/"results/disc-wendland4-tensor"
KERNEL = "Wendland4"
AXIAL_HESSIAN = 3
RUNS = {"before": FOLDER/"before", "factored": OUT/"tensor"}


def fields(folder, device, precision):
    with np.load(folder/device/precision/(KERNEL+".npz")) as data:
        grid, tests, values = (data[key] for key in ("fields", "tests", "values"))
    width = len(FIELDS["tensor"])
    if grid.shape != (*VALID.shape,width) or values.shape != (len(tests),width):
        raise ValueError(f"Unexpected tensor field shape in {folder}/{device}/{precision}")
    if not (np.isfinite(grid[VALID]).all() and np.isfinite(values).all()):
        raise ValueError(f"Nonfinite tensor values in {folder}/{device}/{precision}")
    return grid,dict(zip(map(tuple,tests),values,strict=True))


def extrema(pair):
    (low,low_probes),(high,high_probes) = pair
    delta = np.abs(low.astype(float)-high)
    peak = np.nanmax(np.abs(high),axis=(0,1))
    shared = sorted(low_probes.keys() & high_probes.keys())
    probe_delta = np.abs(np.array([low_probes[p].astype(float)-high_probes[p] for p in shared]))
    points = set()
    for j in np.flatnonzero(peak):
        i,k = np.unravel_index(np.nanargmax(delta[:,:,j]),VALID.shape)
        points.add(location(i,k))
        points.add(shared[np.argmax(probe_delta[:,j])])
    return points


def summarize(runs, exact):
    with (FOLDER/"maple-comparison.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("variant","device","precision","radius","distance","component",
                         "value","maple","absolute_error","fraction_of_peak"))
        for (variant,device), pair in runs.items():
            peak = np.nanmax(np.abs(pair[1][0]),axis=(0,1))
            for precision,(grid,probes) in zip(PRECISIONS,pair,strict=True):
                worst = np.zeros(len(peak))
                for (r,d),values in exact.items():
                    measured = probes.get((r,d))
                    if measured is None and (index := grid_index(r,d)) is not None:
                        measured = grid[index]
                    if measured is None:
                        continue
                    for j,label in enumerate(FIELDS["tensor"]):
                        target = values["tensor",j]
                        error = abs(float(measured[j])-target)
                        if peak[j] == 0 and target != 0:
                            raise ValueError(f"Zero field with resolved Maple value for {label} at {(r,d)}")
                        fraction = error/peak[j] if peak[j] else np.nan
                        if peak[j]:
                            worst[j] = max(worst[j],fraction)
                        writer.writerow((variant,device,precision,r,d,label,measured[j],target,error,fraction))
                i = int(np.argmax(worst))
                print(f"{variant} {device} {precision}: radial Hessian xx {100*worst[AXIAL_HESSIAN]:.6g}% "
                      f"of peak, all components max {100*worst[i]:.6g}% ({FIELDS['tensor'][i]})")
                if device == "cuda-0":
                    rates,resources = cost(RUNS[variant]/device/precision,KERNEL,device)
                    print(f"  Batch rates (M/s): {[(n,rates[n][0]) for n in sorted(rates)]}. "
                          f"{resources['registers_per_thread']} registers/thread, "
                          f"{resources['local_bytes_per_thread']} local bytes/thread.")


def plot(runs):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

    figure, axes = plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout="constrained")
    for row,device in enumerate(DEVICES):
        for col,variant in enumerate(RUNS):
            (low,_),(high,_) = runs[variant,device]
            low = low[:,:,AXIAL_HESSIAN].astype(float)
            high = high[:,:,AXIAL_HESSIAN]
            delta = 100*np.abs(low-high)/np.nanmax(np.abs(high))
            i,j = np.unravel_index(np.nanargmax(delta),VALID.shape)
            ax = axes[row,col]
            image = ax.pcolormesh(GAPS,RADII,np.maximum(delta,1e-7),
                                  cmap="magma",norm=LogNorm(1e-7,0.2),shading="nearest")
            ax.scatter(GAPS[j],RADII[i],marker="x",color="cyan",s=30)
            ax.set_title(f"{device.upper()} · {variant}")
    figure.supxlabel("Signed gap (d − R) / h")
    figure.supylabel("Disc radius R / h")
    figure.colorbar(image,ax=axes,label="FP32–FP64 difference (% of FP64 field peak)")
    figure.suptitle("Wendland4 radial Hessian xx")
    figure.savefig(FOLDER/"radial-hessian-xx.png",dpi=155)
    plt.close(figure)


if __name__ == "__main__":
    runs = {(variant,device):[fields(folder,device,p) for p in PRECISIONS]
            for variant,folder in RUNS.items() for device in DEVICES}
    for device in DEVICES:
        for (_,old_probes),(_,new_probes) in zip(runs["before",device],runs["factored",device],strict=True):
            if old_probes.keys() != new_probes.keys():
                raise ValueError(f"Unmatched before and after tensor probes on {device}")
    points = set().union(*(extrema(pair) for pair in runs.values()))
    run_reference(KERNEL,points)
    exact = reference(KERNEL)
    if not points <= exact.keys():
        raise ValueError("Missing Maple checks at tensor extrema")
    summarize(runs,exact)
    plot(runs)
