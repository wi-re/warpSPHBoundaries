"""Build an offline report from the one-output elliptic benchmarks."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = ("RF", "RD", "F", "E")


def read_run(folder):
    meta = json.loads((folder / "run.json").read_text())
    if not meta["isolated"]:
        raise ValueError(f"{folder} contains a two-output benchmark")

    functions = {name: {"samples": [], "scaling": []} for name in FUNCTIONS}
    with (folder / "accuracy.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            function = row["function"]
            actual, reference = Decimal(row["actual"]), Decimal(row["maple"])
            if actual.is_finite() and reference.is_finite():
                difference = float(Decimal.from_float(float(actual)) - reference)
            else:
                difference = None
            reported_error = Decimal(row["relative_error"])
            relative = (float(reported_error)
                        if reference.is_finite() and reference and reported_error.is_finite() else None)
            functions[function]["samples"].append([
                float(row["x"]), float(row["y"]), float(row["sine"]),
                float(actual) if actual.is_finite() else str(actual),
                format(reference, ".22g"), difference, relative,
            ])

    with (folder / "throughput.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            functions[row["function"]]["scaling"].append([
                int(row["endpoint_evaluations"]), float(row["wall_ms"]),
                float(row["million_endpoints_per_s"]),
                float(row["cuda_event_ms"]) if row["cuda_event_ms"] else None,
            ])

    path = folder / "resources.json"
    resources = json.loads(path.read_text()) if path.exists() else {}
    for name, entries in functions.items():
        if not entries["samples"] or not entries["scaling"]:
            raise ValueError(f"{folder} has no accuracy or scaling measurements for {name}")
        entries["scaling"].sort()
        entries["resources"] = resources.get(name)
    return {"meta": meta, "functions": functions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/carlson/isolated")
    parser.add_argument("--output", type=Path, default=ROOT / "results/carlson/elliptic-report.html")
    args = parser.parse_args()
    runs = [read_run(meta.parent) for meta in sorted(args.input.glob("*/run.json"))]
    if not runs:
        parser.error(f"No isolated runs in {args.input}. Run check_carlson.py --isolated first.")
    data = json.dumps(runs, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html.in").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("@@RESULTS@@", data))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
