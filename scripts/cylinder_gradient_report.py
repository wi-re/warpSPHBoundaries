"""Publish the measured Wendland2 cylinder gradient in the offline edge viewer."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

from matplotlib import colormaps
from matplotlib.colors import to_hex
import numpy as np

from check_disc_moments import GAPS, RADII, ROOT
from disc_inventory_report import DEVICES, PRECISIONS, metric_definitions, port_field, timing_rows
from straight_moments.edge_report import standalone_report


OUT = ROOT / "results/cylinder-gradient"
FILENAME = "cylinder-gradient.html"
PLANAR_PEAK = 1.5
REGIMES = ("clipped", "whole")
LABELS = {"clipped": "Clipped assembly with supplied F₃", "whole": "Whole-ring gradient"}
GAPS_GRID, RADII_GRID = np.meshgrid(GAPS, RADII)
DISTANCES = RADII_GRID + GAPS_GRID
WHOLE = (DISTANCES >= 0) & (DISTANCES + RADII_GRID <= 1)
CLIPPED = (DISTANCES >= 0) & (DISTANCES + RADII_GRID >= 1)
WHOLE_ROWS = RADII <= 1


def maple_grid(path):
    """Read complete FIELD lines, preserving the gaps in an in-progress sweep."""
    result = np.full(RADII_GRID.shape, np.nan)
    if not path.exists():
        return result, False
    source = path.read_text()
    complete_lines = source[: source.rfind("\n")].splitlines()
    for line in complete_lines:
        if not line.startswith("FIELD "):
            continue
        _, radius_index, gap_index, value = line.split()
        i = int(radius_index) - 1
        j = int(gap_index) + len(GAPS) // 2
        if not (0 <= i < len(RADII) and 0 <= j < len(GAPS)):
            raise ValueError(f"Unexpected reference grid coordinate in {line}")
        result[i, j] = float(value)
    return result, "PASS whole ring and clipped controls" in complete_lines


def reference_grid(path, mask, rows):
    radii = RADII[rows]
    if not path.is_file():
        return np.full((len(radii), len(GAPS)), np.nan)
    with np.load(path, allow_pickle=False) as data:
        reference = data["gradient"]
        if reference.shape == RADII_GRID.shape:
            expected_radii = RADII
            reference = reference[rows]
        elif reference.shape == (len(radii), len(GAPS)):
            expected_radii = radii
        else:
            raise ValueError(f"Unexpected reference field shape in {path}")
        if ("radius" in data and not np.array_equal(data["radius"], expected_radii) or
                "gap" in data and not np.array_equal(data["gap"], GAPS)):
            raise ValueError(f"Reference axes do not match the inventory chart in {path}")
    return np.where(mask[rows], reference, np.nan)


def whole_grid(measurements):
    """Join the raw query pairs to exact chart coordinates without interpolation."""
    radius = measurements[:, 0].astype(float)
    distance = measurements[:, 1].astype(float)
    gap = distance - radius
    radius_index = np.rint(radius * 32).astype(int) - 1
    gap_index = np.rint(gap * 256).astype(int) + len(GAPS) // 2
    inside = ((radius_index >= 0) & (radius_index < len(RADII)) &
              (gap_index >= 0) & (gap_index < len(GAPS)))
    idx = np.flatnonzero(inside)
    i, j = radius_index[idx], gap_index[idx]
    exact = (RADII[i] == radius[idx]) & (DISTANCES[i, j] == distance[idx]) & WHOLE[i, j]
    grid = np.full(RADII_GRID.shape, np.nan, dtype=measurements.dtype)
    grid[i[exact], j[exact]] = measurements[idx[exact], 2]
    return grid


def physical_grid(path, regime):
    raw = np.load(path, allow_pickle=False)
    if regime == "whole":
        if raw.ndim != 2 or raw.shape[1] != 3:
            raise ValueError(f"Expected radius, distance and gradient columns in {path}")
        grid = whole_grid(raw)[WHOLE_ROWS]
        physical = raw[:, 2]
    else:
        if raw.shape != RADII_GRID.shape:
            raise ValueError(f"Unexpected cylinder field dimensions: {path}")
        grid = raw
        physical = raw[CLIPPED]
    return grid, physical, raw if regime == "whole" else None


def costs(directory, device):
    path = directory / "throughput.csv"
    if not path.is_file():
        return {}, {}
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    function, = {row["function"] for row in rows}
    allocation = directory / "resources.json"
    resources = json.loads(allocation.read_text())[function] if device == "cuda-0" and allocation.is_file() else {}
    if device == "cpu":
        return {int(row["endpoint_evaluations"]): (float(row["million_endpoints_per_s"]),
                                                  float(row["wall_ms"])) for row in rows}, resources
    speeds = {int(row["endpoint_evaluations"]): (float(row["million_endpoints_per_s"]),
              float(row["cuda_event_ms"]) if row["cuda_event_ms"] else None) for row in rows}
    return speeds, resources


def worst_indices(values):
    finite = np.isfinite(values)
    if not finite.any():
        return None
    return np.unravel_index(np.argmax(np.where(finite, values, -np.inf)), values.shape)


def sample_rows(grids, reference, witness, radii, worst):
    indices = dict.fromkeys((index for index in worst if index is not None), "Chart query")
    witness_index = worst_indices(abs(reference - witness))
    if witness_index is not None:
        indices[witness_index] = "Largest direct Maple witness difference"
    samples = []
    for (i, j), label in indices.items():
        alternate = float(witness[i, j])
        row = {"sample": label, "position": [float(GAPS[j]), float(radii[i])],
               "maple": float(reference[i, j]), "witness": alternate if np.isfinite(alternate) else None}
        for precision, grid in zip(("fp32", "fp64"), grids, strict=True):
            actual = float(grid[i, j])
            row[precision] = actual if np.isfinite(actual) else None
            row[precision + "_error"] = abs(actual - row["maple"]) if np.isfinite(actual) else None
        samples.append(row)
    return samples


def selected_controls(device, raw_fields, captures):
    checks = {}
    selected_gap = "off-side-rim" if device == "cuda-0" else "cpu-off-side-rim"
    for row in captures:
        if row["device"].replace(":", "-") != device:
            continue
        if row["label"] == "largest-negative":
            precision = row["precision"].replace("float", "FP")
            checks[f"Largest negative · {precision}"] = row
        elif row["label"] == selected_gap:
            checks["Largest FP32–FP64 difference"] = row
    samples = []
    for label, check in checks.items():
        radius, distance, exact = (float(check[key]) for key in ("radius", "distance", "reference"))
        row = {"sample": label, "position": [distance - radius, radius], "maple": exact}
        for precision, field in zip(("fp32", "fp64"), raw_fields, strict=True):
            actual = field[(field[:, 0].astype(float) == radius) & (field[:, 1].astype(float) == distance), 2]
            value = float(actual[0]) if actual.size else np.nan
            row[precision] = value if np.isfinite(value) else None
            row[precision + "_error"] = abs(value - exact) if np.isfinite(value) else None
            if actual.size and not np.isfinite(value):
                row[precision + "_status"] = "Nonfinite"
        if any(row[precision] is not None or precision + "_status" in row for precision in ("fp32", "fp64")):
            samples.append(row)
    return samples


def field_data(device, regime, paths, reference, witness, bundle, metrics, captures):
    packs = [physical_grid(path, regime) for path in paths]
    grids, physical, raw_fields = zip(*packs, strict=True)
    whole = regime == "whole"
    key = regime + "-Wendland2"
    radii = RADII[WHOLE_ROWS] if whole else RADII
    gap = abs(grids[0].astype(float) - grids[1])
    gap_point = worst_indices(gap)
    if gap_point is None:
        raise ValueError(f"No paired finite samples for {device}/{regime}")
    errors = [abs(grid.astype(float) - reference) for grid in grids]
    worst = [worst_indices(error) for error in errors]
    samples = sample_rows(grids, reference, witness, radii, worst)
    metrics["precision-gap"]["values"][key] = 100 * float(gap[gap_point]) / PLANAR_PEAK

    diagnostics = []
    for suffix, error, index, values in zip(("", "-64"), errors, worst, physical, strict=True):
        negative = values[np.isfinite(values) & (values < 0)]
        magnitude = float(-negative.min()) if negative.size else 0.
        diagnostics.append([int(negative.size), magnitude])
        peak_error = float(error[index]) if index is not None else None
        local = abs(float(reference[index])) if index is not None else 0.
        figures = {"maple-error": peak_error, "maple-peak": (
                   100 * peak_error / PLANAR_PEAK if peak_error is not None else None),
                   "maple-local": 100 * peak_error / local if local else None,
                   "nonfinite": int(np.count_nonzero(~np.isfinite(values))),
                   "sign": 100 * magnitude / PLANAR_PEAK}
        for metric, value in figures.items():
            metrics[metric + suffix]["values"][key] = value

    speeds, resources, timing_columns, timing_title = [], {}, None, None
    if whole:
        rates = []
        for precision, path in zip(PRECISIONS, paths, strict=True):
            result, allocation = costs(path.parent, device)
            rates.append(result)
            if allocation:
                resources[precision] = allocation
                suffix = "" if precision == "float32" else "-64"
                metrics["registers" + suffix]["values"][key] = allocation.get("registers_per_thread")
                metrics["local-memory" + suffix]["values"][key] = allocation.get("local_bytes_per_thread")
                for direction in ("load", "store"):
                    metrics[f"spill-{direction}{suffix}"]["values"][key] = allocation.get(
                        "offline_ptxas", {}).get(f"spill_{direction}_bytes")
        if all(rates) and device == "cpu":
            sizes = sorted(rates[0].keys() & rates[1].keys())
            speeds = [[size, rates[0][size][0], rates[1][size][0], rates[0][size][1], rates[1][size][1]]
                      for size in sizes]
            timing_columns = ["Interactions", "FP32 M/s", "FP64 M/s", "FP32 wall ms", "FP64 wall ms"]
            timing_title = "Warp CPU timing diagnostic"
        elif all(rates):
            speeds = timing_rows(*rates)
            timing_columns = ["Interactions", "FP32 M/s", "FP64 M/s", "Speed ratio ×", "FP32 event ms", "FP64 event ms"]
            for precision, column in (("fp32", 1), ("fp64", 2)):
                metrics["throughput-" + precision]["values"][key] = speeds[-1][column]
            metrics["speed-ratio"]["values"][key] = speeds[-1][3]

    have_reference = np.isfinite(reference).any()
    arrays = [np.asarray(grid, dtype=dtype) for grid, dtype in zip(grids, ("<f4", "<f8"), strict=True)]
    if have_reference:
        arrays.append(np.asarray(reference, dtype="<f8"))
    asset = port_field(bundle, device, key, arrays)
    counts = [int(np.isfinite(error).sum()) for error in errors]
    observations = ", ".join(f"{count:,} {prec.upper()}" for count, prec in zip(counts, ("FP32", "FP64")))
    source = ("high-precision mpmath evaluation of the Maple-verified real endpoints" if whole else
              "high-precision mpmath evaluation of the Maple-verified clipped formula")
    reference_note = (f"Comparison against the {source} at {observations} chart positions. "
                      "The table shows the largest absolute error for each precision and the largest witness difference. "
                      "The planar peak is 1.5 at unit support. "
                      "Local percentages use the nonzero reference magnitude. Stored reference values are binary64. "
                      "The direct Maple column shows a separate analytic cross-check where available.")
    if whole:
        note = ("Measured whole-ring gradient. The chart shows the exact radius–gap subset of the measured sweep. "
                "Unmatched reference samples remain blank.")
        if not have_reference:
            note += " The real-endpoint reference field is unavailable."
        if device == "cpu":
            timing_note = ("Median warmed, single-threaded Warp CPU measurements for each diagnostic batch."
                           if speeds else "CPU batch timings are unavailable for this selection.")
        else:
            timing_note = ("One whole-ring gradient per queried cylinder. Randomized pairs, median warmed CUDA wall time and CUDA event time."
                           if speeds else "CUDA timing is unavailable for this selection.")
    else:
        note = ("Only the geometric arguments and final scaling run on Warp. "
                "Shifted Appell F₃ values are supplied offline at the represented arguments.")
        timing_title = "Clipped-gradient timing"
        timing_note = "No complete clipped-gradient timing. Evaluation of the supplied shifted Appell F₃ is outside this measurement."
    return key, dict(
        label=LABELS[regime], kernel="Wendland2", asset=asset, y=radii.tolist(),
        peak=PLANAR_PEAK, gap_point=[int(gap_point[1]), int(gap_point[0])], samples=samples,
        timings=speeds, resources=resources, diagnostics=diagnostics, note=note,
        diagnosticsTitle="Captured sign check",
        probes=selected_controls(device, raw_fields, captures) if whole else [],
        probeNote="These Maple-checked controls are joined to the raw measurements by exact radius and distance. Their errors are separate from the chart summaries.",
        referenceLabel="mpmath", probeReferenceLabel="Maple", witnessLabel="Direct Maple witness",
        referenceNote=reference_note, timingNote=timing_note,
        timingTitle=timing_title, timingColumns=timing_columns,
        resourceNote="CUDA driver allocations for the timed whole-ring gradient. Offline compiler spill counts are shown when present. Achieved occupancy and executed spill traffic are unavailable.",
    ), counts


def definitions():
    metrics = metric_definitions()
    for precision in ("fp32", "fp64"):
        metrics[f"throughput-{precision}"]["unit"] = "Million query–cylinder interactions/s"
        metrics[f"throughput-{precision}"]["description"] = "Warmed standalone whole-ring gradient entry where measured."
    metrics["precision-gap"]["unit"] = "Percent of the planar peak (1.5)"
    for suffix, precision in (("", "FP32"), ("-64", "FP64")):
        metrics["maple-peak" + suffix].update(title=precision + " error / planar peak",
                                            unit="Percent of planar peak (1.5)")
        metrics["maple-error" + suffix]["title"] = precision + " absolute reference error"
        metrics["maple-local" + suffix]["title"] = precision + " error / local reference magnitude"
        metrics["maple-local" + suffix]["unit"] = "Percent of local reference magnitude"
        metrics["sign" + suffix]["unit"] = "Percent of the planar peak (1.5)"
        metrics["nonfinite" + suffix]["description"] = "Count in the captured physical measurements, including any off-grid controls."
    return metrics


def report(output):
    direct, maple_receipt = maple_grid(output / "direct-maple.log")
    referenced = int(np.count_nonzero(WHOLE & np.isfinite(direct)))
    expected = int(WHOLE.sum())
    completed = maple_receipt and referenced == expected
    references = {"clipped": reference_grid(output / "clipped-reference.npz", CLIPPED, slice(None)),
                  "whole": reference_grid(output / "whole-reference.npz", WHOLE, WHOLE_ROWS)}
    witnesses = {"clipped": np.where(CLIPPED, direct, np.nan),
                 "whole": np.where(WHOLE, direct, np.nan)[WHOLE_ROWS]}
    probes = output / "whole" / "maple-probes.csv"
    captures = []
    if probes.is_file():
        with probes.open() as stream:
            captures = list(csv.DictReader(stream))
    bundle = output / "report"
    chart = dict(
        title="Infinite-cylinder Wendland2 gradient",
        termHeading="Measurement", axes=["Signed gap (d − R)/h", "Cylinder radius R/h"],
        sampleColumns=["Signed gap / h", "Radius / h"], contactX=0,
        gridNote=" · dashed wall-contact line · gray cells are unavailable for the selected quantity.",
        timingTitle="CUDA throughput by interaction count", batchHeading="Interactions",
        defaultMetric="maple-peak", defaultQuantity="maple", defaultField="clipped-Wendland2",
        peakLabel="planar peak", referenceLabel="reference",
        extraMetrics=[("nonfinite", "Nonfinite values"), ("sign", "Wrong-sign magnitude / planar peak (%)"),
                      ("local-memory", "CUDA local bytes / thread"), ("spill-load", "Offline CUDA spill load bytes"),
                      ("spill-store", "Offline CUDA spill store bytes")],
        cudaMetrics=["throughput", "speed-ratio", "registers", "local-memory", "spill-load", "spill-store"],
    )
    palettes = {p: [to_hex(colormaps[p](i / 63)) for i in range(64)] for p in ("viridis", "magma")}
    coverage, devices = [], []
    for device in DEVICES:
        (bundle / "fields" / device).mkdir(parents=True, exist_ok=True)
        metrics, fields = definitions(), {}
        for regime in REGIMES:
            paths = [output / regime / device / precision / "field.npy" for precision in PRECISIONS]
            captured = ["Available" if path.is_file() else "Unavailable" for path in paths]
            counts = ["—", "—"]
            errors = ["—", "—"]
            if all(path.is_file() for path in paths):
                key, info, counts = field_data(device, regime, paths, references[regime], witnesses[regime],
                                               bundle, metrics, captures)
                fields[key] = info
                for i, suffix in enumerate(("", "-64")):
                    value = metrics["maple-peak" + suffix]["values"][key]
                    if value is not None:
                        errors[i] = f"{value:.4g}%"
            coverage.append([device.replace("-", ":").upper(), LABELS[regime], *captured,
                             *(f"{count:,}" if isinstance(count, int) else count for count in counts), *errors])
        if fields:
            devices.append(dict(
                device=device.replace("-", ":"), chart=chart, fields=fields, metrics=metrics,
                profiles=[(key.split("-")[0], info["label"]) for key, info in fields.items()],
                kernels=["Wendland2"], geometry=[], palettes=palettes, x=GAPS.tolist(), y=RADII.tolist(),
                context="Unit support · gradient along the direction from query to cylinder axis · planar peak 1.5",
                resources=('<section id="resources"><h2>CUDA resource scope</h2><p>Driver allocations describe '
                           'the measured whole-ring entry. Hardware counters and complete clipped throughput are unavailable.</p></section>'
                           if any(field["resources"] for field in fields.values()) else ""),
            ))
    if not devices:
        raise ValueError(f"No matching FP32/FP64 cylinder gradient fields in {output}")
    heads = ["Device", "Measurement", "FP32 file", "FP64 file", "FP32 chart checks", "FP64 chart checks",
             "FP32 max |error| / peak", "FP64 max |error| / peak"]
    table = ("<div class='scroll'><table><thead><tr>" + "".join(f"<th scope='col'>{h}</th>" for h in heads) +
             "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>"
                                             for row in coverage) + "</tbody></table></div>")
    witness_rows = []
    for regime in REGIMES:
        reference, witness = references[regime], witnesses[regime]
        both = np.isfinite(reference) & np.isfinite(witness)
        count = int(both.sum())
        difference = f"{np.max(abs(reference[both] - witness[both])):.3g}" if count else "—"
        witness_rows.append(f"<tr><th scope='row'>{regime.capitalize()}</th><td>{count:,}</td><td>{difference}</td></tr>")
    witness_table = ("<h3>Direct Maple cross-checks</h3><div class='scroll'><table><thead><tr>"
                     "<th scope='col'>Chart</th><th scope='col'>Matching references</th>"
                     "<th scope='col'>Max absolute difference</th></tr></thead><tbody>"
                     + "".join(witness_rows) + "</tbody></table></div>")
    status = "complete" if completed else "incomplete"
    template = (Path(__file__).parent / "straight_moments" / "edge_report.html").read_text()
    template = template.replace("</style>", "#plot{min-height:190px}\n</style>")
    appendix = (
        "<section id='coverage'><h2>Measurement coverage</h2><p>Both precision files are required to open a field. "
        "Counts include only chart positions with a reference and a finite measurement. Gray cells carry no error value.</p>"
        + table + witness_table +
        f"<p>The direct Maple sweep is {status} with {referenced:,} of {expected:,} whole-ring chart witnesses available. "
        "Direct continuation can lose digits. The spatial error panels use the high-precision mpmath fields.</p>"
        "<p>The report contains standalone experiments at unit support. Consumer qualification remains open.</p></section>"
    )
    return standalone_report(bundle, template.replace("</main>", appendix + "</main>"),
                             devices, path=output / FILENAME)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    print(report(parser.parse_args().output))
