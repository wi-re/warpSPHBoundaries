"""Build the self-contained straight-edge inventory viewer for a solid finite cylinder."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex

from check_capped_cylinder import HALF_LENGTH, KERNELS, OUT, POSITIONS, RADII
from check_capped_cylinder_rim import OFFSETS, OUT as RIM_OUT, POSITIONS as RIM_POSITIONS, RADIUS
from disc_inventory_report import DEVICES, PRECISIONS, EXTRA_METRICS, metric_definitions, port_field
from straight_moments.edge_report import standalone_report

LABELS = {"occupancy": "Occupancy", "axial-gradient": "Axial gradient hGz"}


def references(directory, shape, pass_marker):
    log = (directory / "maple.log").read_text()
    if pass_marker not in log or "Error," in log:
        raise ValueError("Maple reference is incomplete")
    grids = {k: np.full(shape, np.nan) for k in KERNELS}
    for line in log.splitlines():
        if line.startswith("FIELD "):
            _, kernel, i, j, *values = line.split()
            row, column = int(i), int(j) + shape[1]//2
            if len(values) != shape[2] or not (0 <= row < shape[0] and 0 <= column < shape[1]):
                raise ValueError("Maple field columns or indices do not match the chart")
            if np.isfinite(grids[kernel][row, column, 0]):
                raise ValueError("duplicate Maple sample")
            grids[kernel][row, column] = [float(v) for v in values]
    if not all(np.isfinite(grid).all() for grid in grids.values()):
        raise ValueError("missing Maple field values")
    return grids


def build_field(bundle, metrics, device, kernel, term, label, reference, positions, transverse, rim):
    key = term + "-" + kernel
    peak = float(np.max(abs(reference)))
    fields, rates, resources, diagnostics, probes = [], [], {}, [], {}
    errors_at = []
    for index, prec in enumerate(PRECISIONS):
        folder = bundle.parent / device / prec / kernel
        values = np.load(folder / (term+".npy"))
        if values.shape != reference.shape or not np.isfinite(values).all():
            raise ValueError(f"{folder}/{term} has nonfinite values or the wrong chart")
        fields.append(values)
        error = abs(values.astype(float) - reference)
        i, j = np.unravel_index(np.argmax(error), error.shape)
        errors_at.append((int(i), int(j)))
        magnitude = float(error[i, j])
        suffix, short = ("", "fp32") if index == 0 else ("-64", "fp64")
        sign = -np.sign(positions) if term == "axial-gradient" else np.ones_like(positions)
        violations = abs(values[(values*sign < 0) | ((sign == 0) & (values != 0))])
        worst_sign = float(violations.max(initial=0))
        diagnostics.append([len(violations), worst_sign])
        for label, value in {"maple-error": magnitude, "maple-peak": 100*magnitude/peak,
                             "maple-local": 100*magnitude/abs(reference[i,j]) if reference[i,j] else None,
                             "nonfinite": 0, "sign": 100*worst_sign/peak}.items():
            metrics[label+suffix]["values"][key] = value
        with (folder / "throughput.csv").open() as stream:
            rates.append({int(r["endpoint_evaluations"]): float(r["million_endpoints_per_s"])
                          for r in csv.DictReader(stream) if r["function"] == term})
        metrics["throughput-"+short]["values"][key] = rates[-1][max(rates[-1])]
        with (folder / "controls.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["term"] != term:
                    continue
                lo, hi = float(row["lower"]), float(row["upper"])
                exact, actual = float(row["maple"]), float(row["value"])
                if not np.isfinite(actual):
                    raise ValueError(f"nonfinite control {row}")
                description = f"{row['case']} · length {(hi-lo):g} h"
                if rim:
                    description += f" · radius {row['radius']} h"
                ordinate = float(row["distance" if rim else "radius"])
                sample = probes.setdefault(row["case"], dict(sample=description, position=[-(lo+hi)/2, ordinate], maple=exact))
                sample[short] = actual
                sample[short+"_error"] = abs(exact-actual)
        if device == "cuda-0":
            allocation = json.loads((folder.parent / term / "inventory-resources.json").read_text())
            timed = json.loads((folder / "resources.json").read_text())[term]
            if allocation["compiled_sha256"] != timed["compiled_sha256"]:
                raise ValueError("timing and resource captures used different modules")
            resources[prec] = allocation
            spill = allocation.get("offline_ptxas", {})
            for metric, value in (("registers", allocation["registers_per_thread"]),
                                  ("local-memory", allocation["local_bytes_per_thread"]),
                                  ("spill-load", spill.get("spill_load_bytes")),
                                  ("spill-store", spill.get("spill_store_bytes"))):
                metrics[metric+suffix]["values"][key] = value

    gap = abs(fields[0].astype(float)-fields[1])
    gi, gj = np.unravel_index(np.argmax(gap), gap.shape)
    metrics["precision-gap"]["values"][key] = float(100*gap[gi,gj]/peak)
    timings = [[n, rates[0][n], rates[1][n], rates[0][n]/rates[1][n]] for n in sorted(rates[0])]
    metrics["speed-ratio"]["values"][key] = timings[-1][3]
    samples = []
    for i,j in dict.fromkeys(errors_at):
        row = dict(sample="Largest absolute error", position=[float(positions[j]), float(transverse[i])],
                   maple=float(reference[i,j]))
        for short, field in zip(("fp32","fp64"), fields, strict=True):
            row[short] = float(field[i,j])
            row[short+"_error"] = abs(row[short]-row["maple"])
        samples.append(row)
    return dict(label=label, kernel=kernel, asset=port_field(bundle, device, key, [*fields, reference]),
                peak=peak, samples=samples, gap_point=[int(gj),int(gi)], diagnostics=diagnostics,
                probes=list(probes.values()), probeNote="Additional cap lengths. Position is measured from the cylinder midpoint.",
                referenceNote="Every grid cell has an independent Maple reference stored in binary64. Percent of peak divides absolute error by the largest absolute Maple value of this term and kernel on this grid.",
                timings=timings, timingColumns=["Interactions","FP32 M/s","FP64 M/s","Speed ratio ×"],
                timingNote="Median warmed wall time on randomized interacting queries.",
                resources=resources, resourceNote="Each term has one CUDA entry shared across radial kernels. The driver reports allocations. Offline assembly supplies spill counts where available.")


def report(rim=False):
    labels = {"upper-cap": "Upper cap surface trace hC", "axial-gradient": "Axial gradient hGz"} if rim else LABELS
    positions, transverse = (RIM_POSITIONS, OFFSETS) if rim else (POSITIONS, RADII)
    directory = RIM_OUT if rim else OUT
    y_label = "Distance to axis / h" if rim else "Cylinder radius / h"
    pass_marker = "PASS capped-cylinder off-axis gradient" if rim else "PASS capped cylinder axis reference"
    refs = references(directory, (len(transverse),len(positions),len(labels)), pass_marker)
    bundle = directory / "inventory"
    devices = []
    chart = dict(title="Capped cylinder · off-axis cap and gradient" if rim else "Capped cylinder · coaxial terms", termHeading="Solid cylinder term",
                 axes=["Axial query position / h", y_label], sampleColumns=["Query z / h", y_label],
                 gridNote=" · cap planes at z/h = ±0.625", contactX=0.625, defaultMetric="maple-peak",
                 defaultField=next(iter(labels))+"-Wendland2", defaultQuantity="maple", extraMetrics=EXTRA_METRICS,
                 cudaMetrics=["registers","local-memory","spill-load","spill-store"])
    if rim:
        chart["cylinderOutline"] = dict(lower=-HALF_LENGTH, upper=HALF_LENGTH, radius=RADIUS)
        chart["gridNote"] = " · dashed outline shows both caps and the cylindrical side"
    palettes = {p: [to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("magma","viridis")}
    for device in DEVICES:
        (bundle / "fields" / device).mkdir(parents=True, exist_ok=True)
        metrics = metric_definitions()
        for metric in metrics.values():
            for prop in ("title","unit"):
                metric[prop] = metric[prop].replace("FP64 grid peak","Maple grid peak").replace("disc interactions","query–cylinder interactions")
        fields = {term+"-"+k: build_field(bundle, metrics, device, k, term, labels[term], refs[k][:,:,i], positions, transverse, rim)
                  for i,term in enumerate(labels) for k in KERNELS}
        devices.append(dict(device=device.replace("-", ":"), chart=chart, fields=fields, profiles=list(labels.items()),
                            kernels=list(KERNELS), palettes=palettes, geometry=[], metrics=metrics,
                            context=("Meridional query plane · radius 0.75 h · length 1.25 h · 5,145 geometries per field"
                                     if rim else "Queries on the axis · cylinder length 1.25 h · 8,569 geometries per field"),
                            x=positions.tolist(), y=transverse.tolist(), resources=""))
    template = (Path(__file__).parent / "straight_moments/edge_report.html").read_text()
    filename = "capped-cylinder-rim.html" if rim else "capped-cylinder.html"
    return standalone_report(bundle, template, devices, path=directory/filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rim", action="store_true")
    print(report(parser.parse_args().rim))
