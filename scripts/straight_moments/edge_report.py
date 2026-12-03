"""Offline, navigable view of the measured edge fields and GPU resources."""
import base64
import csv
from html import escape
from pathlib import Path
import zipfile
import zlib
import json

from plot_straight_edge_fields import field_key
from straight_moments.edge_inventory import GEOMETRY, KERNELS, PROFILES


def resource_section(args):
    if not args.device.startswith("cuda"):
        return ""
    prefix = args.device.replace(":", "-")
    captures = []
    for precision in ("float32", "float64"):
        path = args.output / f"{prefix}-{precision}" / "inventory-resources.json"
        captures.append(json.loads(path.read_text()) if path.exists() else {})
    rows = []
    def row(title, values):
        rows.append("<tr><th>" + title + "</th>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    for title, key in (
        ("Threads / block", "block_dim"), ("Registers / thread", "registers_per_thread"),
        ("Local bytes / thread", "local_bytes_per_thread"), ("Static shared bytes / block", "static_shared_bytes"),
        ("Dynamic shared bytes / block", "dynamic_shared_bytes"), ("Explicit global scratch bytes", "global_scratch_bytes"),
        ("Theoretical occupancy (%)", "theoretical_occupancy_percent"),
    ):
        row(title, [f"{c[key]:.3g}" if isinstance(c.get(key), float) else c.get(key, "—") for c in captures])
    for title, key in (("Offline stack bytes / thread", "stack_frame_bytes"),
                       ("Offline spill store bytes", "spill_store_bytes"), ("Offline spill load bytes", "spill_load_bytes")):
        row(title, [c.get("offline_ptxas", {}).get(key, "—") for c in captures])
    denial = args.output / f"{prefix}-float32" / "nsight-counters.log"
    reason = "Hardware counters were not collected."
    if denial.exists() and "ERR_NVGPUCTRPERM" in denial.read_text():
        reason = "Nsight Compute reported ERR_NVGPUCTRPERM. This account cannot read achieved occupancy or local-memory traffic."
    return f"""<section id="resources"><h2>Shared grid kernel resources</h2><p>{escape(captures[0].get('device_name', 'CUDA device'))}.
    The field plots and grid-size timing sweep use one runtime-dispatched kernel per precision. The CUDA driver reports its allocations and occupancy ceiling.
    Scratch counts explicit temporary global arrays and excludes inputs and output. Spill counts come from offline ptxas on the loaded PTX.</p>
    <table class="numbers"><thead><tr><th>Resource</th><th>FP32</th><th>FP64</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table><p>{reason} Local allocation measures capacity. Executed loads and stores depend on the branch.</p></section>"""


def packed(array):
    """Losslessly predict mirror and neighbor bit patterns, then deflate byte planes."""
    words = array.view(f"<u{array.itemsize}").copy()
    h, w = words.shape
    words[(h + 1)//2:] ^= words[:h//2][::-1]
    words[:, (w + 1)//2:] ^= words[:, :w//2][:, ::-1]
    words[:, 1:] ^= words[:, :-1].copy()
    planes = words.view("u1").reshape(-1, array.itemsize).T.tobytes()
    return base64.b64encode(zlib.compress(planes, level=3)).decode("ascii")


def write_html(folder, args, context, maps, spots, summary, timings):
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    device = args.device.replace(":", "-")
    length = f"length-{args.length:g}"
    prefixes = {p: args.output / f"{device}-{p}" for p in timings}
    field_summary = {r["field"]: r for r in summary}
    metrics = {name: dict(title=title, description=subtitle, values=values, unit=unit,
                          limits=limits, palette=palette)
               for name, title, subtitle, values, unit, limits, palette in maps}
    samples = {}
    for r in spots:
        if r.get("maple"):
            samples.setdefault(field_key(r["kind"], r["kernel"]), []).append(
                {k: (v if k == "sample" else float(v)) for k, v in r.items() if k not in ("kind", "kernel")})
    # FP64 comparisons inherit the binary64 reference rounding in spots.csv.
    for suffix in ("peak", "local", "error"):
        if f"maple-{suffix}" not in metrics:
            continue
        metric = metrics[f"maple-{suffix}"].copy()
        metric.update(title=metric["title"].replace("FP32", "FP64"), values={},
                      limits=(1e-15, 1e-7) if suffix != "error" else (1e-18, 1e-10))
        for key, rows in samples.items():
            r = max(rows, key=lambda a: a["fp64_error"])
            scale = {"peak": float(field_summary[key]["peak_fp64"]), "local": abs(r["maple"]), "error": 1}[suffix]
            if scale:
                metric["values"][key] = r["fp64_error"] / scale * (1 if suffix == "error" else 100)
        metrics[f"maple-{suffix}-64"] = metric

    sizes = {}
    for precision, directory in prefixes.items():
        first = next(iter(timings[precision].values()))
        for path in sorted(directory.glob(f"{length}-*x*-timing.csv")):
            with path.open() as stream:
                for r in csv.DictReader(stream):
                    sizes.setdefault((r["nx"], r["ny"]), {}).setdefault(precision, {})[r["field"]] = r
        sizes.setdefault((first["nx"], first["ny"]), {})[precision] = timings[precision]

    fields = {}
    bundle = args.output / f"edge-report-{length}"
    asset_dir = bundle / "fields" / device
    asset_dir.mkdir(parents=True, exist_ok=True)
    with np.load(prefixes["float32"] / f"{length}.npz") as low, np.load(prefixes["float64"] / f"{length}.npz") as high:
        x, y = low["x"], low["y"]
        if not all(np.array_equal(low[k], high[k]) for k in ("x", "y", "upper")):
            raise ValueError("The report requires identical chart inputs at both precisions")
        for kernel in (*KERNELS, ""):
            for i, (kind, label) in enumerate(PROFILES if kernel else GEOMETRY):
                key = field_key(kind, kernel)
                arrays = [low[key].astype("<f4", copy=False), high[key].astype("<f8", copy=False)]
                resources = {}
                asset = asset_dir / f"{key}.js"
                staged = asset.with_suffix(".tmp")
                pair = [packed(array) for array in arrays]
                staged.write_text("document.currentScript.fieldData=" + json.dumps(pair) + ";")
                staged.replace(asset)
                for precision in prefixes:
                    resource_path = prefixes[precision] / "field-resources" / key / "inventory-resources.json"
                    if resource_path.exists():
                        capture = json.loads(resource_path.read_text())
                        resources[precision] = {name: capture.get(name) for name in (
                            "registers_per_thread", "local_bytes_per_thread", "static_shared_bytes",
                            "dynamic_shared_bytes", "global_scratch_bytes", "theoretical_occupancy_percent",
                            "offline_ptxas", "million_per_second", "max_absolute_change_from_shared_grid", "grid")}
                iy, ix = np.unravel_index(np.abs(arrays[0].astype(np.float64) - arrays[1]).argmax(), arrays[0].shape)
                speeds = []
                for (nx, ny), pair in sorted(sizes.items(), key=lambda item: int(item[0][0])*int(item[0][1])):
                    if all(key in pair.get(p, {}) for p in ("float32", "float64")):
                        a, b = [pair[p][key] for p in ("float32","float64")]
                        speeds.append([f"{nx} × {ny}", a["million_per_second"], b["million_per_second"],
                                       float(a["million_per_second"])/float(b["million_per_second"]),
                                       a["cuda_event_ms"] or None, b["cuda_event_ms"] or None])
                fields[key] = dict(label=label, kernel=kernel, page=f"{kernel or 'geometry'}-{1+i//5}.png",
                                   peak=float(field_summary[key]["peak_fp64"]), timings=speeds, samples=samples.get(key, []),
                                   gap_point=[int(ix), int(iy)], resources=resources)
    payload = dict(device=args.device, context=context, length=args.length, folder=folder.name, metrics=metrics,
                   palettes={p:[to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("viridis","magma")},
                   profiles=PROFILES, geometry=GEOMETRY, kernels=KERNELS, resources=resource_section(args),
                   fields=fields, x=x.tolist(), y=y.tolist())
    (folder / "report-data.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    target = publish_report(args.output, length)
    (folder / "index.html").write_text(f'<meta charset="utf-8"><a href="../{target.name}#{device}">Open the interactive edge report</a>')


def standalone_report(bundle, template, devices, kernel=None, path=None):
    """Stream measured grids into a portable HTML, with the opening field first."""
    initial, remaining = [], []
    views = []
    for device in devices:
        fields = {key: field for key, field in device["fields"].items()
                  if kernel is None or field["kernel"] in (kernel, "")}
        view = dict(device, fields=fields)
        if kernel is not None:
            context = kernel + (" and geometry" if device["geometry"] else "")
            view.update(kernels=[kernel], context=f"{device['context']} · {context}",
                        metrics={name: dict(metric, values={key: val for key, val in metric["values"].items()
                                                           if key in fields})
                                 for name, metric in device["metrics"].items()})
        views.append(view)
        preferred = device.get("chart", {}).get("defaultField", "weighted-Wendland6")
        first = preferred if preferred in fields else next(iter(fields))
        device_id = device["device"].replace(":", "-")
        for key in fields:
            asset_id = fields[key].get("asset", f"{device_id}-{key}")
            (initial if key == first else remaining).append((device_id,key,asset_id))

    written = set()
    def write_fields(stream, pairs):
        for device_id, key, asset_id in pairs:
            if asset_id in written:
                continue
            written.add(asset_id)
            asset = (bundle / "fields" / device_id / f"{key}.js").read_text()
            prefix = "document.currentScript.fieldData="
            if not asset.startswith(prefix) or not asset.endswith(";"):
                raise ValueError(f"Unexpected field asset for {device_id}/{key}")
            stream.write(f'<script type="application/json" id="grid-{asset_id}">')
            stream.write(asset[len(prefix):-1])
            stream.write("</script>\n")

    document = template.replace("{{DATA}}", json.dumps(views, separators=(",", ":"), allow_nan=False))
    head, body = document.split("{{INITIAL_GRIDS}}")
    ui, end = body.split("{{OTHER_GRIDS}}")
    suffix = f"-{kernel}" if kernel is not None else ""
    path = path or bundle.parent / f"{bundle.name}{suffix}-portable.html"
    staged = path.with_suffix(".tmp")
    with staged.open("w") as stream:
        stream.write(head)
        stream.write('<span hidden id="inline-grids"></span>\n')
        write_fields(stream, initial)
        stream.write(ui)
        write_fields(stream, remaining)
        stream.write(end)
    staged.replace(path)
    return path


def local_report(bundle, template, devices):
    entry = bundle / "index.html"
    staged = entry.with_suffix(".tmp")
    local_template = template.replace("{{INITIAL_GRIDS}}", "").replace("{{OTHER_GRIDS}}", "")
    staged.write_text(local_template.replace("{{DATA}}", json.dumps(devices, separators=(",", ":"), allow_nan=False)))
    staged.replace(entry)
    return entry


def archive_report(bundle, entry, assets):
    archive = bundle.parent / (bundle.name + ".zip")
    staged = archive.with_suffix(".tmp")
    with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for path in [entry, *assets]:
            package.write(path, path.relative_to(bundle.parent))
    staged.replace(archive)
    return archive


def publish_report(output, length):
    from filelock import FileLock

    # CPU and CUDA overviews may finish together. Enumerate complete fragments
    # and replace the shared report under the same publication lock.
    with FileLock(output / f".edge-report-{length}.lock"):
        bundle = output / f"edge-report-{length}"
        devices = []
        assets = []
        for path in sorted(output.glob(f"plots-*-{length}/report-data.json")):
            device = json.loads(path.read_text())
            folder = bundle / "fields" / device["device"].replace(":", "-")
            paths = [folder / f"{key}.js" for key in device["fields"]]
            if all(p.is_file() for p in paths):
                assets.extend(paths)
                devices.append(device)
        if not devices:
            raise ValueError("No measured devices have a complete set of field files")
        template = Path(__file__).with_name("edge_report.html").read_text()
        entry = local_report(bundle, template, devices)
        archive_report(bundle, entry, assets)
        for kernel in devices[0]["kernels"]:
            standalone_report(bundle, template, devices, kernel)
        return standalone_report(bundle, template, devices)
