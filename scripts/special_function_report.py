"""Build an offline evaluation report from standalone special-function sweeps."""

import argparse
import base64
import csv
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
from urllib.parse import quote
import zlib

from special_function_metrics import binary_format, error_ratio, ulp_width


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FUNCTIONS = {
    "RF": {"name": "Rꜰ", "title": "Carlson first kind", "formula": "Rꜰ(X, Y, 1)"},
    "RD": {"name": "Rᴅ", "title": "Carlson second kind", "formula": "Rᴅ(X, Y, 1)"},
    "F": {"name": "F", "title": "Legendre first kind", "formula": "F(φ | m)", "angle": True},
    "E": {"name": "E", "title": "Legendre second kind", "formula": "E(φ | m)", "angle": True},
    "ImLi2": {"name": "Im Li₂", "title": "Imaginary dilogarithm", "formula": "Im Li₂(x + iy) · x² + y² ≤ 1"},
    "RC": {"name": "R꜀", "title": "Carlson reduction", "formula": "R꜀(a², b²)", "axes": ["a", "b"],
           "log_output": True},
    "RJCap": {"name": "Rᴊ cap", "title": "Carlson third kind", "formula": "Rᴊ(X, Y, 1, P) · 0 ≤ X ≤ P ≤ Y ≤ 1",
              "axes": ["P", "Y"], "extra": "X", "log_output": True},
    "RJCylinder": {"name": "Rᴊ cylinder", "title": "Carlson third kind", "formula": "Rᴊ(0, rq, r, 1) · q = 1 − m, r = a/U",
                   "axes": ["q", "r"], "log_output": True},
    "Hyp2F1": {"name": "₂F₁", "title": "Gauss hypergeometric function", "formula": "₂F₁(a, b; c; z)",
               "axes": ["z", "b"], "parameters": ["a", "c"], "coverage": True},
    "CappedCylinderLog": {"name": "Cap ℒ", "title": "Capped-cylinder logarithmic period", "formula": "ℒ(g, q, z)",
                          "axes": ["g", "z"], "parameters": ["q"], "coverage": True},
    "CappedCylinderK7": {"name": "Cylinder K₇", "title": "Capped-cylinder logarithmic seed", "formula": "K₇(g, q, c)",
                         "axes": ["g", "c"], "parameters": ["q"], "coverage": True},
    "AppellLogClipped": {"name": "ℒ clipped", "title": "Cylinder Appell log weight", "formula": "ℒ · clipped half-arc",
                       "axes": ["a/s", "(s−a)/(b−a)"]},
    "AppellAngle0Clipped": {"name": "H𝒯₀ clipped", "title": "Cylinder Appell inverse-radius weight",
                          "formula": "H𝒯₀ · clipped half-arc", "axes": ["a/s", "(s−a)/(b−a)"], "log_output": True},
    "AppellAngle1Clipped": {"name": "𝒯₁/H clipped", "title": "Cylinder Appell radius weight",
                          "formula": "𝒯₁/H · clipped half-arc", "axes": ["a/s", "(s−a)/(b−a)"]},
    "AppellAngle0Whole": {"name": "H𝒯₀ whole", "title": "Cylinder Appell inverse-radius weight",
                        "formula": "H𝒯₀ · whole half-ring", "axes": ["a/b", "b/s"], "log_output": True},
    "AppellAngle1Whole": {"name": "𝒯₁/H whole", "title": "Cylinder Appell radius weight",
                        "formula": "𝒯₁/H · whole half-ring", "axes": ["a/b", "b/s"]},
    "AppellLogWhole": {"name": "ℒ whole", "title": "Cylinder Appell log weight", "formula": "ℒ · whole half-ring",
                     "axes": ["a/b", "b/s"]},
}
ELLIPTIC_WORK = ("rounds", "ops", "divisions", "square roots")
SAMPLE_COLUMNS = (
    "x", "y", "sine", "output", "reference", "signed", "relative", "rounds", "ops", "divisions",
    "square_roots", "ulp", "log_abs", "logs", "atan2", "status", "exact_signed", "normal_reference", "extra",
    "shared_ops", "parameter_a", "parameter_c", "parameter_q",
)


def elliptic_charts(meta, samples):
    index = {}
    for i, (x, y, *_) in enumerate(samples):
        index.setdefault((x, y), i)
    views = {}
    for kind, label in (("linear", "Linear X and Y"), ("log32", "Log₂ X and Y · 2⁻³² to 1"),
                        ("log", "Log₂ X and Y · full positive range")):
        logarithmic = kind != "linear"
        levels = meta["log_levels" if logarithmic else "linear_levels"]
        if kind == "log32":
            levels = [value for value in levels if value >= 2**-32]
        views[kind] = {
            "label": label,
            "shape": "triangle",
            "log": logarithmic,
            "x": levels,
            "y": levels,
            "vertices": [[index[x, y] for x in levels[:j+1]] for j, y in enumerate(levels)],
            "zero_x": [index[0, y] for y in levels] if logarithmic else [],
        }
    return views


def optional_number(value):
    result = None if value is None or value == "" else float(value)
    return result if result is not None and math.isfinite(result) else None


def unpack_point(row, binary, normal_min, limit):
    reference = Decimal(row["maple"])
    got = float(row["actual"])
    rounded = Decimal.from_float(got)
    status = row.get("status") or "pass"
    rel = optional_number(row.get("relative_error"))
    signed = log_abs = ulps = None
    if reference.is_finite() and rounded.is_finite():
        signed = rounded - reference
        absolute = abs(signed)
        if absolute:
            exponent = absolute.adjusted()
            log_abs = exponent + math.log10(float(absolute.scaleb(-exponent)))
        if row.get("ulp_error"):
            ulps = optional_number(row["ulp_error"])
        else:
            fraction = abs(Fraction(reference))
            ulps = optional_number(error_ratio(Fraction(absolute), ulp_width(fraction, *binary)))
        if reference.is_zero():
            rel = None
            if rounded != reference:
                status = "incorrect zero limit"
        elif limit["metric"] == "relative" and Decimal(row["relative_error"]) > limit["value"]:
            status = "over relative error limit"
    elif status in ("unsupported", "outside real domain") and rounded.is_nan():
        pass
    elif status == "expected overflow" and rounded == Decimal("Infinity") and reference.is_finite():
        pass
    elif rounded.is_nan() or reference.is_nan() or rounded != reference:
        status = "nonfinite mismatch"
    else:
        status = "expected singularity"
    output = got if math.isfinite(got) else str(rounded)
    return [
        float(row["x"]), float(row["y"]), optional_number(row.get("sine")), output, str(reference),
        optional_number(signed), rel, optional_number(row.get("rounds")),
        optional_number(row.get("estimated_ops")), optional_number(row.get("divisions", row.get("estimated_divides"))),
        optional_number(row.get("estimated_sqrts")), ulps, log_abs, optional_number(row.get("logs")),
        optional_number(row.get("atan2")), status, str(signed) if signed else ("0" if signed is not None else None),
        reference.is_finite() and reference.copy_abs() >= normal_min, optional_number(row.get("extra")),
        optional_number(row.get("shared_estimated_ops")),
        optional_number(row.get("a")), optional_number(row.get("c")), optional_number(row.get("q")),
    ]


def file_link(path, output):
    return quote(os.path.relpath(path, output.parent))


def read_scaling(folder):
    resources_file = folder / "resources.json"
    resources = json.loads(resources_file.read_text()) if resources_file.exists() else {}
    functions = {}
    with (folder / "throughput.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            name = row["function"]
            function = functions.setdefault(name, {"scaling": [], "resources": resources.get(name)})
            fields = ("wall_ms", "million_endpoints_per_s", "cuda_event_ms", "wall_min_ms",
                      "wall_max_ms", "cuda_event_min_ms", "cuda_event_max_ms")
            function["scaling"].append([
                int(row["endpoint_evaluations"]), *(optional_number(row.get(field)) for field in fields),
            ])
    for function in functions.values():
        function["scaling"].sort()
    return functions


def read_run(folder, output):
    meta = json.loads((folder / "run.json").read_text())
    if meta.get("isolated") is False:
        raise ValueError(f"{folder} contains a paired benchmark")
    legacy = "linear_levels" in meta
    binary = binary_format(meta["precision"])
    normal_min = Decimal.from_float(2.0**binary[1])
    limit = meta.get("accuracy_limit", {"metric": "relative", "value": 12 * 2**-binary[0]})
    cuda = meta["device"].startswith("cuda")
    work_file = folder / "benchmark-work.json"
    work = json.loads(work_file.read_text()) if work_file.is_file() else {"sample_count": 0}
    functions = read_scaling(folder) if cuda else {}
    for function in functions.values():
        function["samples"] = []
    with (folder / "accuracy.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        if "function" not in reader.fieldnames:
            if not functions:
                with (folder / "throughput.csv").open(newline="") as legacy_timing:
                    names = {row["function"] for row in csv.DictReader(legacy_timing)}
                if len(names) == 1:
                    functions[names.pop()] = {"samples": [], "scaling": [], "resources": None}
            if len(functions) != 1:
                raise ValueError(f"Accuracy rows in {folder} require a function column")
        default = next(iter(functions), None)
        for row in reader:
            name = row.get("function", default)
            if not cuda and name not in functions:
                functions[name] = {"samples": [], "scaling": [], "resources": None}
            functions[name]["samples"].append(unpack_point(row, binary, normal_min, limit))
    for name, entries in functions.items():
        if not entries["samples"] or (cuda and not entries["scaling"]):
            raise ValueError(f"{folder} has no accuracy or scaling measurements for {name}")
        entries["charts"] = elliptic_charts(meta, entries["samples"]) if legacy else meta["charts"]
        means = (dict(zip(ELLIPTIC_WORK, work["mean_work"][name], strict=True)) if legacy else
                 work.get("mean_work", {}).get(name, work.get("mean", {})))
        entries["work"] = {"sample_count": work["sample_count"] if means else 0, "mean": means}

    work_label = "Randomized sample" if "Hyp2F1" in functions else "Work estimates"
    raw = {"Accuracy CSV": "accuracy.csv", "Run metadata": "run.json",
           work_label: "benchmark-work.json", "Reference values": "maple-values.csv"}
    if cuda:
        raw.update({"Scaling CSV": "throughput.csv", "Timing trials": "timing-trials.csv",
                    "CUDA resources": "resources.json", "Shared timing trials": "shared/timing-trials.csv",
                    "Shared CUDA resources": "shared/resources.json", "CUDA counter check": "counters.log",
                    "Offline CUDA assembler": "allocation/ptxas.log"})
    if not any(function["work"]["mean"] for function in functions.values()):
        del raw[work_label]
    combined = folder / "shared"
    shared = read_scaling(combined)["AppellShared"] if cuda and (combined / "throughput.csv").is_file() else None
    if shared is not None:
        means = work.get("shared_mean", {})
        shared["work"] = {"sample_count": work["sample_count"] if means else 0, "mean": means}
    new_only = None
    if meta.get("coverage_benchmark"):
        raw["Input pool classification"] = "coverage-pool.json"
        extra = folder / "new-only"
        if (extra / "throughput.csv").is_file():
            name, = functions
            new_only = read_scaling(extra)[name]
            raw.update({"Newly supported scaling CSV": "new-only/throughput.csv",
                        "Newly supported timing trials": "new-only/timing-trials.csv",
                        "Newly supported CUDA resources": "new-only/resources.json"})
    return {
        "meta": {key: meta[key] for key in ("device", "device_name", "precision", "repeats", "warp")},
        "limit": limit,
        "workload": meta.get("workload", "Uniform random pairs in 0 ≤ X ≤ Y ≤ 1" if legacy else
                             "Uniform random x, y on the unit disk" if "ImLi2" in functions else
                             "Standalone endpoint inputs"),
        "seed": meta.get("random_seed", 104729),
        "reference_method": meta.get("reference_method"),
        "files": {label: file_link(folder / name, output) for label, name in raw.items() if (folder / name).is_file()},
        "functions": functions,
        "shared": shared,
        "coverage_benchmark": bool(meta.get("coverage_benchmark")),
        "new_only": new_only,
    }


def main(default_inputs=None, default_output=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, help="Directory containing run subdirectories; repeatable")
    parser.add_argument("--compare", action="append", nargs=2, metavar=("LABEL", "DIRECTORY"),
                        help="Label a directory of runs for comparison; repeatable")
    parser.add_argument("--output", type=Path, default=default_output or RESULTS / "special-functions" / "index.html")
    args = parser.parse_args()
    inputs = [(path, None) for path in args.input or ()]
    inputs.extend((Path(path), label) for label, path in args.compare or ())
    if not inputs:
        inputs = [(path, None) for path in default_inputs or (RESULTS / "carlson" / "isolated", RESULTS / "dilogarithm",
                                                              RESULTS / "carlson-third", RESULTS / "appell-cylinder",
                                                              RESULTS / "capped-cylinder-log-warp",
                                                              RESULTS / "capped-cylinder-k7")]
        if default_inputs is None:
            gauss = RESULTS / "gauss-hypergeometric"
            for directory in ("gauss-integer-gap-coverage", "gauss-near-one-coverage", "gauss-matched-coverage"):
                matched = RESULTS / directory
                if not all(any((matched / variant).glob("cuda-*/run.json")) for variant in ("baseline", "current")):
                    continue
                inputs.extend(((matched / "baseline", "Baseline"), (matched / "current", "Current")))
                if directory == "gauss-matched-coverage":
                    inputs.extend((folder, "Current") for folder in gauss.glob("cpu-*") if folder.is_dir())
                break
            else:
                inputs.append((gauss, None))
    folders = {
        path.parent: label for base, label in inputs
        for path in ([base / "run.json"] if (base / "run.json").is_file() else base.glob("*/run.json"))
    }
    if not folders:
        parser.error("No run.json files found. Run the standalone evaluators or supply --input.")
    runs = []
    for folder, label in sorted(folders.items()):
        run = read_run(folder, args.output)
        run["meta"]["label"] = label
        runs.append(run)
    definitions = {
        name: FUNCTIONS.get(name, {"name": name, "title": name, "formula": ""})
        for name in dict.fromkeys([*FUNCTIONS, *(name for run in runs for name in run["functions"])])
        if any(name in run["functions"] for run in runs)
    }
    initial = next(iter(definitions)) if default_inputs or args.compare else next(reversed(definitions))
    payload = {"runs": runs, "functions": definitions, "columns": SAMPLE_COLUMNS, "initial": initial}
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    encoded = base64.b64encode(zlib.compress(data, level=3)).decode("ascii")
    template = Path(__file__).with_suffix(".html.in").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("@@RESULTS@@", encoded))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
