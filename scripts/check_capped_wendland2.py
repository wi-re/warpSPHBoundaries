"""Export the original Wendland2-only physical controls. See check_capped_solid.py for measurements."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import mpmath as mp

from capped_flux_euler_reference import read


OUT = Path(__file__).resolve().parents[1] / "results/capped-wendland2"
TERMS = ("occupancy", "gradient-x", "laplacian")
KERNEL = "Wendland2"


def reference():
    log = OUT / "maple.log"
    points = {}
    for line in log.read_text().splitlines():
        if line.startswith("GEOMETRY "):
            _, name, *point = line.split()
            if name in points or len(point) != 4:
                raise ValueError(f"Invalid Maple control geometry {line}")
            points[name] = point
    lower, _ = read(log, 32)
    higher, _ = read(log, 48)
    expected = {(name, KERNEL, term) for name in points for term in TERMS}
    if not expected or lower.keys() != higher.keys() or higher.keys() != expected:
        raise ValueError("Missing assembled Maple controls")
    delta = max(abs(higher[key] - lower[key]) for key in expected)
    if delta > mp.mpf("1e-21"):
        raise ArithmeticError("Maple Euler references did not converge")
    sources = {name: "Maple full Euler" for name in points}
    sources.update(ball="Maple spherical slices", plane="Maple spherical slices",
                   disjoint="Exact empty intersection", coaxial="Maple exact coaxial")
    radius, distance, lo, hi = points["mixed"]
    points["mixed-reflected"] = [radius, distance, str(-Fraction(hi)), str(-Fraction(lo))]
    sources["mixed-reflected"] = "Axial reflection of mixed Maple reference"
    with (OUT / "reference.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("term", "case", "radius", "distance", "lower", "upper", "reference",
                         "reference_delta", "source"))
        for case, point in points.items():
            for term in TERMS:
                key = ("mixed" if case == "mixed-reflected" else case, KERNEL, term)
                writer.writerow((term, case, *point, mp.nstr(higher[key], 35),
                                 mp.nstr(abs(higher[key] - lower[key]), 6), sources[case]))
    print(f"{len(expected)} independent references, maximum 32/48-digit change {mp.nstr(delta, 6)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("reference",))
    parser.parse_args()
    reference()
