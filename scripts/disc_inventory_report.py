"""Build a portable matrix of disc fields with sampled Maple errors and kernel costs."""
import csv
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from check_disc_inventory import FIELDS, KERNELS, OUT, QUADRATIC_LABELS, ROOT, reference, reference_rows
from check_disc_moments import GAPS, RADII

DEVICES = ("cuda-0", "cpu")
PRECISIONS = ("float32", "float64")
VALID = RADII[:,None] + GAPS >= 0
FLUX = ("Radial gradient", "Direct Laplacian")
FACTORED = ROOT / "results/disc-factored"
# Sign of these particular chart components follows directly from their integrands
# or angular symmetry. Leave sign-changing components unrestricted.
NONNEGATIVE = {"Occupancy","Morris scalar","Gradient moment xx","Gradient moment yy",
               "Exposed angle","Exposed length","Exposed first moment y","Exposed W",
               "Exposed yW","Exposed cone","Lens area","Half-plane area","Cutoff length",
               "Cutoff W","Cutoff K1"}
NONPOSITIVE = {"Radial gradient","First mass moment x","Cone gradient x",
               "Projected xx","Projected yy","Approach projected xx","Approach projected yy"}
ZERO = {"Projected xy","Radial Hessian xy","Cone gradient y"}


def sign_check(label, values):
    if label in NONNEGATIVE:
        violation = -values
    elif label in NONPOSITIVE:
        violation = values
    elif label in ZERO:
        violation = abs(values)
    else:
        return None
    wrong=violation[np.isfinite(violation) & (violation>0)]
    return [int(wrong.size),float(wrong.max()) if wrong.size else 0.]



def location(i,j):
    return float(RADII[i]),float(RADII[i]+GAPS[j])


def measurement_path(group, label, kernel):
    if group == "volume":
        return OUT / group / label.lower().replace(" ", "-")
    return FACTORED / kernel if group == "flux" else OUT / group


def read_run(group, labels, kernel, device, precision):
    # Stack measured scalar columns only in the offline report, in Maple's order.
    sources = labels if group == "volume" else labels[:1]
    grids, values = [], []
    tests = None
    for label in sources:
        directory = measurement_path(group, label, kernel) / device / precision
        with np.load(directory / (kernel+".npz")) as ds:
            if tests is not None and not np.array_equal(tests, ds["tests"]):
                raise ValueError(f"Unmatched probes for {kernel} {label}")
            tests = ds["tests"]
            field, measured = ds["fields"], ds["values"]
            width = 1 if group == "volume" else len(labels)
            if field.shape != (*VALID.shape,width) or measured.shape != (len(tests),width):
                raise ValueError(f"Unexpected measurement width in {directory}/{kernel}.npz")
            grids.append(field)
            values.append(measured)
    grid = grids[0] if len(grids)==1 else np.concatenate(grids,axis=2)
    probes = values[0] if len(values)==1 else np.concatenate(values,axis=1)
    return grid, dict(zip(map(tuple, tests), probes, strict=True))


def extrema(name):
    """Check family extrema and each new quadratic Laplacian component."""
    selected = set()
    for dev in DEVICES:
        for group in FIELDS:
            a,low = read_run(group,FIELDS[group],name,dev,"float32")
            b,high = read_run(group,FIELDS[group],name,dev,"float64")
            invalid = ~np.isfinite(a+b) & VALID[:,:,None]
            for slot in range(a.shape[-1]):
                where = np.argwhere(invalid[:,:,slot])
                if len(where):
                    selected.add(location(*where[0]))
            peak = np.nanmax(abs(b),axis=(0,1))
            gap = abs(a.astype(float)-b)/np.where(peak>0,peak,1)
            gap[~np.isfinite(gap)] = -1
            # Exact dyadic probes shared by both precisions, including nearby
            # tangencies that do not land on the regular grid.
            shared = sorted(high.keys() & low.keys())
            diff = np.array([abs(low[p].astype(float)-high[p]) for p in shared])
            scaled = diff/np.where(peak>0,peak,1)
            scaled[~np.isfinite(scaled)] = np.inf
            i,j,_ = np.unravel_index(np.argmax(gap),gap.shape)
            selected.add(location(i,j))
            selected.add(shared[np.unravel_index(np.argmax(scaled),scaled.shape)[0]])
            if group == "volume":
                for label in QUADRATIC_LABELS:
                    slot = FIELDS[group].index(label)
                    i,j = np.unravel_index(np.argmax(gap[:,:,slot]),gap.shape[:2])
                    selected.add(location(i,j))
                    selected.add(shared[np.argmax(scaled[:,slot])])
    return sorted(selected-set(reference_rows(name,name)))


def grid_index(r,d):
    i,j=round(r*32)-1,round((d-r)*256)+256
    if 0<=i<len(RADII) and 0<=j<len(GAPS) and location(i,j)==(r,d):
        return i,j
    return None


@lru_cache(maxsize=None)
def cost(directory, kernel, device, request=None):
    with (directory / kernel / "throughput.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    if request is not None and {row["function"] for row in trials} != {request}:
        raise ValueError(f"Timings in {directory/kernel} do not identify the requested scalar {request}")
    resources = {}
    if device == "cuda-0":
        receipt = directory / kernel / "inventory-resources.json"
        if request is None and not receipt.is_file():
            receipt = directory / "inventory-resources.json"
        resources = json.loads(receipt.read_text())
        timed_entry, = json.loads((directory / kernel / "resources.json").read_text()).values()
        if timed_entry["compiled_sha256"] != resources["compiled_sha256"]:
            raise ValueError(f"CUDA timings and allocation refer to different binaries in {directory/kernel}")
    rates = {int(r["endpoint_evaluations"]): (float(r["million_endpoints_per_s"]),
             float(r["cuda_event_ms"]) if r["cuda_event_ms"] else None) for r in trials}
    resources["million_per_second"] = rates[max(rates)][0]
    return rates, resources


def metric_definitions():
    definitions = {}

    def add(key, title, description, unit, limits, palette):
        definitions[key] = dict(title=title, description=description, unit=unit,
                                limits=limits, palette=palette, values={})

    add("speed-ratio", "FP32 / FP64 throughput", "Single-output requests measured at the largest warmed batch on the selected device.",
        "Speed ratio (×)", (.5, 100), "viridis")
    add("precision-gap", "Peak FP32–FP64 disagreement", "Maximum over the valid dense grid.",
        "Percent of the FP64 grid peak", (1e-6, 1), "magma")
    for suffix, precision in (("", "FP32"), ("-64", "FP64")):
        limits = (1e-6, 1) if not suffix else (1e-15, 1e-7)
        for metric, scale in (("peak", "the FP64 grid peak"), ("local", "the local Maple magnitude")):
            add("maple-"+metric+suffix, f"{precision} error / {scale}", "At the largest sampled absolute error.",
                f"Percent of {scale}", limits if metric=="peak" else (limits[0],100), "magma")
        add("maple-error"+suffix, f"{precision} absolute error against Maple", "Largest sampled absolute error.",
            "Normalized units", (limits[0]*.01, limits[1]), "magma")
        add("throughput-"+precision.lower(), f"{precision} single-output throughput",
            "Each measured cell writes one scalar per interaction. Dashes indicate that single-output timing is unavailable.",
            "Million disc interactions/s", (.01,1000), "viridis")
        for metric,title,lo,hi in (("registers","registers per thread",8,256),
                                   ("local-memory","local bytes per thread",1,8192),
                                   ("spill-load","offline spill load bytes",1,1e5),
                                   ("spill-store","offline spill store bytes",1,1e5)):
            add(metric+suffix, f"{precision} {title}", "Allocated or reported by the compiler for the single-output CUDA entry.",
                title, (lo,hi), "viridis")
        add("sign"+suffix, f"{precision} wrong-sign magnitude", "Largest grid sign violation where the integral has a known sign.",
            "Percent of the FP64 grid peak", limits, "magma")
        add("nonfinite"+suffix, f"{precision} nonfinite evaluations", "Valid grid cells plus the separate probes, including repeated locations.",
            "Count", (1,1e5), "magma")
    return definitions


def field_samples(references, group, slot, grids, probes):
    samples = []
    for (radius,distance), row in references.items():
        idx = grid_index(radius,distance)
        exact = row[slot] if group == "flux" else row[group,slot]
        sample = {"sample":"Grid" if idx is not None else "Off-grid probe",
                  "position":[distance-radius, radius], "maple":exact}
        for grid, values, precision in zip(grids,probes,("fp32","fp64"),strict=True):
            v = values.get((radius,distance))
            value = v[slot] if v is not None else grid[idx] if idx is not None else None
            finite = value is not None and np.isfinite(value)
            if value is not None and not finite:
                sample[precision+"_status"] = "Nonfinite"
            sample[precision] = float(value) if finite else None
            sample[precision+"_error"] = abs(float(value)-exact) if finite else None
        if any(sample[p] is not None or p+"_status" in sample for p in ("fp32","fp64")):
            samples.append(sample)
    return samples


def timing_rows(low,high):
    if low.keys()!=high.keys():
        raise ValueError("Unmatched FP32 and FP64 batch sizes")
    return [[n, low[n][0], high[n][0], low[n][0]/high[n][0], low[n][1], high[n][1]]
            for n in sorted(low)]


def port_field(bundle, device, key, grids):
    from straight_moments.edge_report import packed
    # The source arrays already run by signed gap within each radius row.
    pair = [packed(np.ascontiguousarray(grid)) for grid in grids]
    payload = json.dumps(pair,separators=(",",":"))
    asset_id = hashlib.sha256(payload.encode("ascii")).hexdigest()
    path = bundle / "fields" / device / (key+".js")
    path.write_text("document.currentScript.fieldData="+payload+";")
    return asset_id


EXTRA_METRICS = [("local-memory","Single-output local bytes / thread"),
                 ("spill-load","Single-output offline spill load bytes"),("spill-store","Single-output offline spill store bytes"),
                 ("nonfinite","Nonfinite evaluations"),("sign","Wrong-sign magnitude / grid peak (%)")]


def profile_data(bundle, payload, kernel, device):
    refs = reference(kernel)
    with (FACTORED/kernel/("reference-"+kernel+".csv")).open() as stream:
        flux_refs = {(float(r["rho"]),float(r["d"])):[float(r["gradient"]),float(r["laplacian"])]
                     for r in csv.DictReader(stream)}
    for group,labels in {"flux":FLUX,**FIELDS}.items():
        runs, probes = zip(*(read_run(group,labels,kernel,device,p) for p in PRECISIONS), strict=True)
        parts = {}
        if group == "surface" and device == "cuda-0":
            for part, slots in (("arc",slice(0,10)), ("coverage",slice(10,12)), ("cutoff",slice(12,20))):
                part_rates, part_resources, differences = [], {}, []
                for run, precision in zip(runs, PRECISIONS, strict=True):
                    directory = OUT/"surface-parts"/part/device/precision
                    speed, part_resources[precision] = cost(directory,kernel,device)
                    part_rates.append(speed)
                    with np.load(directory/(kernel+".npz")) as separate:
                        fields = separate["fields"]
                    shared = run[:,:,slots]
                    delta = abs(fields - shared)
                    maxima = np.nanmax(np.where(np.isfinite(delta), delta, np.nan), axis=(0,1))
                    mask_changes = np.sum(np.isfinite(fields) != np.isfinite(shared), axis=(0,1))
                    differences.append([[float(v) if np.isfinite(v) else None, int(n)]
                                        for v,n in zip(maxima, mask_changes, strict=True)])
                for i in range(slots.start, slots.stop):
                    parts[i] = dict(partTitle=f"Separate {part} entry", partTimings=timing_rows(*part_rates),
                                    partNote="Measured outputs · "+", ".join(labels[slots]),
                                    partResources=part_resources,
                                    partComparison=[values[i-slots.start] for values in differences])
        for slot,label in enumerate(labels):
            key = label.lower().replace(" ","-")+"-"+kernel
            grids = [run[:,:,slot] for run in runs]
            finite = grids[1][np.isfinite(grids[1])]
            peak = float(np.max(abs(finite))) if finite.size else None
            difference = abs(grids[0].astype(float)-grids[1])
            valid_gap = np.isfinite(difference) & VALID
            j,i = np.unravel_index(np.argmax(np.where(valid_gap, difference, -1)), difference.shape)
            gap = float(difference[j,i]) if valid_gap.any() else None
            samples = field_samples(flux_refs if group=="flux" else refs,group,slot,grids,probes)
            scalar_entry = group == "volume"
            outputs = [label] if scalar_entry else labels
            resources = {}
            timing = []
            if device == "cuda-0" or scalar_entry:
                rates = []
                for precision in PRECISIONS:
                    directory = measurement_path(group,label,kernel) / device / precision
                    speed, resources[precision] = cost(directory,kernel,device,
                                                      label.lower().replace(" ","-") if scalar_entry else None)
                    rates.append(speed)
                timing = timing_rows(*rates)
            scope = ("Scalar request" if scalar_entry else f"Combined {group} diagnostic") + " · " + ", ".join(outputs)
            note = "Warmed wall time." if timing else "CPU field validation only."
            field = dict(label=label,kernel=kernel,peak=peak, gap_point=[int(i),int(j)],
                         asset=port_field(bundle,device,key,grids),samples=samples,timings=timing,
                         resources=resources if device=="cuda-0" else {},
                         timingNote=f"{scope}. Writes {len(outputs)} {'scalar' if scalar_entry else 'scalars'} per interaction. {note}",
                         resourceNote=(f"CUDA entry specialized for {kernel}, {label}. Register and local-memory counts "
                                       "apply to this scalar request and smoothing kernel."
                                       if scalar_entry else f"{scope}. Resources cover this entire entry."),
                         diagnostics=[])
            field.update(parts.get(slot, {}))
            payload["fields"][key] = field
            values = {"speed-ratio":timing[-1][3] if scalar_entry and timing else None, "precision-gap":100*gap/peak if peak and gap is not None else None}
            for index,(precision,column,suffix) in enumerate(zip(PRECISIONS,("fp32","fp64"),("","-64"),strict=True)):
                rows = [r for r in samples if r[column+"_error"] is not None]
                worst = max(rows, key=lambda r:r[column+"_error"], default=None)
                error = worst[column+"_error"] if worst else None
                signature = sign_check(label,grids[index][VALID])
                count = int(np.count_nonzero(~np.isfinite(grids[index][VALID])))
                count += sum(int(not np.isfinite(v[slot])) for v in probes[index].values())
                field["diagnostics"].append(signature)
                vals = {"maple-error": error,"maple-local":100*error/abs(worst["maple"]) if worst and worst["maple"] else None,
                        "maple-peak":100*error/peak if peak and error is not None else None,"nonfinite":count,
                        "sign":100*signature[1]/peak if signature and peak else None}
                values["throughput-"+column] = timing[-1][1+index] if scalar_entry and timing else None
                r = resources.get(precision,{}) if scalar_entry else {}
                vals.update(registers=r.get("registers_per_thread"), **{"local-memory":r.get("local_bytes_per_thread"),
                    "spill-load":r.get("offline_ptxas",{}).get("spill_load_bytes"),
                    "spill-store":r.get("offline_ptxas",{}).get("spill_store_bytes")})
                values.update({m+suffix:v for m,v in vals.items()})
            for metric,v in values.items():
                payload["metrics"][metric]["values"][key]=v


def report():
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    from straight_moments.edge_report import archive_report, local_report, standalone_report
    template = (Path(__file__).parent/"straight_moments/edge_report.html").read_text()
    bundle = OUT/"disc-inventory"
    chart = dict(title="Disc integral inventory",termHeading="Disc term",axes=["Signed gap (d − R)/h","Disc radius R/h"],
                 sampleColumns=["Signed gap / h","Disc radius R/h"],contactX=0,
                 gridNote=" · dashed line at wall contact · gray outside the physical chart.",
                 timingTitle="Timing by batch size",batchHeading="Interactions",
                 defaultMetric="maple-peak",defaultQuantity="peak",defaultField="radial-hessian-xx-Wendland6",
                 registerLabel="Registers / thread · single-output CUDA entry",extraMetrics=EXTRA_METRICS,
                 cudaMetrics=["registers","local-memory","spill-load","spill-store"])
    profiles = [(label.lower().replace(" ","-"),label) for labels in (FLUX,*FIELDS.values()) for label in labels]
    palettes = {p:[to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("viridis","magma")}
    devices = []
    for kernel in KERNELS:
        missing = set(extrema(kernel)) - reference(kernel).keys()
        if missing:
            raise ValueError(f"Run the extrema reference pass for {kernel}: {len(missing)} missing probes")
    for device in DEVICES:
        (bundle/"fields"/device).mkdir(parents=True,exist_ok=True)
        code = device.replace("-",":")
        payload = dict(device=code,chart=chart,context=f"{code} · unit support · {VALID.sum():,} valid queries · disc centre on the negative x-axis",
                       profiles=profiles,geometry=[],kernels=KERNELS,x=GAPS.tolist(),y=RADII.tolist(),fields={},
                       metrics=metric_definitions(),palettes=palettes,
                       resources='<section id="resources"><h2>CUDA resources</h2><p>Matrix cost cells cover single-output requests. The detail panel names every output written by the measured launch. Combined flux, tensor and surface costs appear with the measurement details. Achieved occupancy and executed spill traffic were not measured.</p></section>' if device=="cuda-0" else "")
        for kernel in KERNELS:
            profile_data(bundle,payload,kernel,device)
        if device == "cuda-0":
            # Several profiles may use the same compiled program. Component selectors
            # should not imply that any single component owns those registers.
            profiles_by_binary = defaultdict(set)
            for field in payload["fields"].values():
                for resource in field["resources"].values():
                    profiles_by_binary[resource["compiled_sha256"]].add(field["kernel"])
            for field in payload["fields"].values():
                if field["label"] in FIELDS["volume"]:
                    continue
                for precision, resource in field["resources"].items():
                    measured_profiles = profiles_by_binary[resource["compiled_sha256"]]
                    label = "FP32" if precision == "float32" else "FP64"
                    field["resourceNote"] += f" {label} binary measured for " + ", ".join(sorted(measured_profiles)) + "."
        devices.append(payload)
    entry = local_report(bundle, template, devices)
    assets = (bundle / "fields" / d["device"].replace(":", "-") / (key + ".js")
              for d in devices for key in d["fields"])
    archive = archive_report(bundle, entry, assets)
    print(f"{archive} ({archive.stat().st_size/1e6:.1f} MB)", flush=True)
    for kernel in (*KERNELS,None):
        suffix = "-"+kernel if kernel else ""
        path = standalone_report(bundle,template,devices,kernel,path=OUT/("disc-inventory"+suffix+".html"))
        print(f"{path} ({path.stat().st_size/1e6:.1f} MB)")

    # Compact portable views of individual measurements.
    for request, kernel, filename in (
        ("radial-hessian-xx", "Wendland6", "disc-hessian-xx-Wendland6.html"),
        ("occupancy", "B7", "disc-occupancy-B7.html"),
        ("quadratic-laplacian-trace", "Wendland6", "disc-quadratic-laplacian-trace-Wendland6.html"),
    ):
        key = request+"-"+kernel
        focus = [dict(d, profiles=[(request, d["fields"][key]["label"])],
                      fields={key: d["fields"][key]}) for d in devices]
        standalone_report(bundle, template, focus, kernel, path=OUT/filename)
