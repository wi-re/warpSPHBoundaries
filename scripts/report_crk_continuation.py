"""Summarize frozen support errors and export measured gas patch forces for Maple 94."""

import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import mean
import sys

from export_crk_reflection import exact
from update_crk_support import ANALYTIC_BRANCHES


def report(base):
    case, precision, faces, frames = json.loads(Path(base + ".json").read_text())
    print(case, precision, len(frames), "frames")
    with Path(base + "-93.csv").open() as stream:
        active = [r for r in csv.DictReader(stream) if r["branch"] != "bulk"]
    for normal in (-1, 1):
        for model in ("gas", *ANALYTIC_BRANCHES, "sampled"):
            prefix = model + "_" if model in ("sampled", "gas") else ""
            rows = [r for r in active if int(r["normal"]) == normal
                    and r["branch"] == ("count" if prefix else model)]
            for stage in (("trial",) if model == "sampled" else ("trial", "kept")):
                differences = [abs(float(r[prefix + stage])/float(r["mirror_" + stage])-1) for r in rows]
                worst = rows[differences.index(max(differences))]
                print(normal, model, stage, len(rows), "mean and peak relative H error",
                      mean(differences), max(differences), "time/row", worst["time"], worst["row"])
    patches = []
    errors = dict.fromkeys(("partition", "gradient", "slope"), 0.)
    with Path(base + "-post.csv").open() as stream:
        groups = groupby(csv.DictReader(stream), key=lambda r: (int(r["frame"]), r["branch"]))
        expected = ((i, b) for i in range(len(frames)) for b in ("gas", *ANALYTIC_BRANCHES))
        for (key, records), target in zip(groups, expected, strict=True):
            if key != target:
                raise ValueError("Unmatched frame or preparation")
            index, model = key
            time, initial = frames[index]
            rows = list(records)
            for r, source in zip(rows, initial, strict=True):
                if (int(r["row"]) != source[0] or list(exact(r["x"])) != source[1]
                        or list(exact(r["time"])) != time):
                    raise ValueError("Mismatched archived row")
            for field in errors:
                errors[field] = max(errors[field], max(abs(float(r[field])) for r in rows))
            print(index, model, "density range", min(float(r["rho"]) for r in rows),
                  max(float(r["rho"]) for r in rows), "minimum pressure", min(float(r["p"]) for r in rows))
            for n, (num, den) in zip((-1, 1), faces, strict=True):
                incident = []
                outside = 0.
                for r in rows:
                    x = float(r["x"])
                    if n*x < 0:
                        continue
                    if abs(x-num/den) < float(r["H"]):
                        incident.append([exact(r["unit_force"]), exact(r["eos_force"])])
                    else:
                        outside = max(outside, abs(float(r["eos_force"])))
                patches.append([index, model, n, time, exact(outside), incident])
    print("Peak reproduction residuals", errors)
    Path(base + "-patch.json").write_text(json.dumps([case, patches], separators=(",", ":")))


if __name__ == "__main__":
    report(sys.argv[1])
