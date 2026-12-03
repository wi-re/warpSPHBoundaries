"""Build the self-contained straight-edge inventory viewer for a solid finite cylinder."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex

from check_capped_cylinder import KERNELS, OUT, POSITIONS, RADII
from disc_inventory_report import DEVICES, PRECISIONS, EXTRA_METRICS, metric_definitions, port_field
from straight_moments.edge_report import standalone_report

LABELS = {"occupancy": "Occupancy", "axial-gradient": "Axial gradient hGz"}


def references():
    log = (OUT / "maple.log").read_text()
    if "PASS capped cylinder axis reference" not in log or "Error," in log:
        raise ValueError("Maple reference is incomplete")
    shape = (len(RADII), len(POSITIONS), len(LABELS))
    grids = {k: np.full(shape, np.nan) for k in KERNELS}
    for line in log.splitlines():
        if line.startswith("FIELD "):
            _, kernel, i, j, mass, gz = line.split()
            row, column = int(i), int(j) + len(POSITIONS)//2
            if np.isfinite(grids[kernel][row, column, 0]):
                raise ValueError("duplicate Maple sample")
            grids[kernel][row, column] = [float(mass), float(gz)]
    if not all(np.isfinite(grid).all() for grid in grids.values()):
        raise ValueError("missing Maple field values")
    return grids


def build_field(bundle, metrics, device, kernel, term, reference):
    key = term + "-" + kernel
    peak = float(np.max(abs(reference)))
    fields, rates, resources, diagnostics, probes = [], [], {}, [], {}
    errors_at = []
    for index, prec in enumerate(PRECISIONS):
        folder = OUT / device / prec / kernel
        values = np.load(folder / (term+".npy"))
        if values.shape != reference.shape or not np.isfinite(values).all():
            raise ValueError(f"{folder}/{term} has nonfinite values or the wrong chart")
        fields.append(values)
        error = abs(values.astype(float) - reference)
        i, j = np.unravel_index(np.argmax(error), error.shape)
        errors_at.append((int(i), int(j)))
        magnitude = float(error[i, j])
        suffix, short = ("", "fp32") if index == 0 else ("-64", "fp64")
        sign = np.ones_like(POSITIONS) if term == "occupancy" else -np.sign(POSITIONS)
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
                sample = probes.setdefault(row["case"], dict(sample=f"{row['case']} · length {(hi-lo):g} h",
                    position=[-(lo+hi)/2, float(row["radius"])], maple=exact))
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
        row = dict(sample="Largest absolute error", position=[float(POSITIONS[j]), float(RADII[i])],
                   maple=float(reference[i,j]))
        for short, field in zip(("fp32","fp64"), fields, strict=True):
            row[short] = float(field[i,j])
            row[short+"_error"] = abs(row[short]-row["maple"])
        samples.append(row)
    return dict(label=LABELS[term], kernel=kernel, asset=port_field(bundle, device, key, [*fields, reference]),
                peak=peak, samples=samples, gap_point=[int(gj),int(gi)], diagnostics=diagnostics,
                probes=list(probes.values()), probeNote="Additional cap lengths. Position is measured from the cylinder midpoint.",
                referenceNote="Every grid cell has a 48-digit Maple spherical-shell reference stored in binary64. Percent of peak divides absolute error by the largest absolute Maple value of this term and kernel on this grid.",
                timings=timings, timingColumns=["Interactions","FP32 M/s","FP64 M/s","Speed ratio ×"],
                timingNote="Median warmed wall time over five repeats on randomized interacting queries.",
                resources=resources, resourceNote="Each term has one CUDA entry shared across radial kernels. The driver reports allocations. Offline assembly supplies spill counts where available.")


def report():
    refs = references()
    bundle = OUT / "inventory"
    devices = []
    chart = dict(title="Capped cylinder · coaxial terms", termHeading="Solid cylinder term",
                 axes=["Axial query position / h", "Cylinder radius / h"], sampleColumns=["Query z / h","Radius / h"],
                 gridNote=" · cap planes at z/h = ±0.625", contactX=0.625, defaultMetric="maple-peak",
                 defaultField="occupancy-Wendland2", defaultQuantity="maple", extraMetrics=EXTRA_METRICS,
                 cudaMetrics=["registers","local-memory","spill-load","spill-store"])
    palettes = {p: [to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("magma","viridis")}
    for device in DEVICES:
        (bundle / "fields" / device).mkdir(parents=True, exist_ok=True)
        metrics = metric_definitions()
        for metric in metrics.values():
            for prop in ("title","unit"):
                metric[prop] = metric[prop].replace("FP64 grid peak","Maple grid peak").replace("disc interactions","query–cylinder interactions")
        fields = {term+"-"+k: build_field(bundle, metrics, device, k, term, refs[k][:,:,i])
                  for i,term in enumerate(LABELS) for k in KERNELS}
        devices.append(dict(device=device.replace("-", ":"), chart=chart, fields=fields, profiles=list(LABELS.items()),
                            kernels=list(KERNELS), palettes=palettes, geometry=[], metrics=metrics,
                            context="Queries on the axis · cylinder length 1.25 h · 8,569 geometries per field",
                            x=POSITIONS.tolist(), y=RADII.tolist(), resources=""))
    template = (Path(__file__).parent / "straight_moments/edge_report.html").read_text()
    return standalone_report(bundle, template, devices, path=OUT/"capped-cylinder.html")


if __name__ == "__main__":
    print(report())
