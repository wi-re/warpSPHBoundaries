"""Check normalized capped-log reductions against Maple-exported Euler panels."""

import csv
from collections import defaultdict
from pathlib import Path

import mpmath as mp

from capped_side_euler_reference import periods


OUT = Path(__file__).resolve().parents[1] / "results" / "capped-log-period"


def load_controls(path: Path):
    inputs, elementary, independent = {}, {}, {}
    panels = defaultdict(list)
    far, defects = [], []
    lines = path.read_text().splitlines()
    if not any(line.startswith("PASS ") for line in lines) or any("Error," in line for line in lines):
        raise ValueError("Incomplete Maple cap-log derivation")
    for line in lines:
        match line.split():
            case ["PERIOD", name, g, q, z]:
                inputs[name] = (g, q, z)
            case ["ATOM", name, *spec]:
                panels[name].append(tuple(spec))
            case ["EXACT", name, value]:
                elementary[name] = value
            case ["CHECK", name, value]:
                independent[name] = value
            case ["FAR", name, terms, value, tail]:
                far.append((name, int(terms), value, tail))
            case ["DEFECT", u, c, value]:
                defects.append((u, c, value))
    if set(inputs) != set(panels) | set(elementary) or set(panels) & set(elementary):
        raise ValueError("Every control requires either Euler panels or an exact boundary value")
    if not far or not defects or not independent:
        raise ValueError("Missing comparison controls from Maple")
    return inputs, panels, elementary, independent, far, defects


def evaluate(inputs, panels, elementary, digits):
    with mp.workdps(digits):
        values = {name: mp.mpf(value) for name, value in elementary.items()}
        for name, specs in panels.items():
            _, _, z = inputs[name]
            values[name] = mp.sign(mp.mpf(z))*mp.fsum(periods(spec, digits)[1][0] for spec in specs)
        return values


def main():
    inputs, panels, elementary, independent, far, defects = load_controls(OUT / "maple.log")
    lower = evaluate(inputs, panels, elementary, 35)
    reference = evaluate(inputs, panels, elementary, 55)

    with mp.workdps(55):
        tolerance = mp.mpf("1e-28")
        precision_difference = max(abs(reference[name]-lower[name]) for name in reference)
        if precision_difference > tolerance:
            raise ArithmeticError(f"Euler reference did not converge: {precision_difference}")
        for name, value in independent.items():
            if abs(reference[name]-mp.mpf(value)) > tolerance:
                raise ArithmeticError(f"{name} disagrees with its independent exact limit")
        if reference["mixed"] != -reference["mixed-reflected"] or reference["mixed"] <= 0:
            raise ArithmeticError("Mixed period failed radial reflection or signed cap orientation")
        if not reference["mixed"] < reference["saturated"]:
            raise ArithmeticError("Mixed cap must remove a positive part of the saturated period")
        if not reference["far-tangent-before"] > reference["far-tangent"] > reference["far-tangent-after"]:
            raise ArithmeticError("Increasing far-rim distance must reduce the period across tangency")
        _, q_axis, z_axis = map(mp.mpf, inputs["near-axis"])
        radial_upper = (1-q_axis)/q_axis
        axis_lower = mp.pi*mp.asinh(z_axis/radial_upper)
        if not axis_lower < reference["near-axis"] < reference["axis"]:
            raise ArithmeticError("Near-axis whole-cap period must lie between its endpoint logs")

        errors = defaultdict(list)
        with (OUT / "far-rim.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case", "terms", "reference_scaled", "approximation", "relative_error", "tail_bound"))
            for name, terms, approximation, tail in far:
                _, q, _ = inputs[name]
                q = mp.mpf(q)
                scaled = ((1-q)/q)*reference[name]
                approximation, tail = mp.mpf(approximation), mp.mpf(tail)
                error = (scaled-approximation)/scaled
                if not -tolerance <= error <= tail+tolerance:
                    raise ArithmeticError(f"{name} with {terms} terms violates the positive tail bound: {error}")
                errors[terms].append(abs(error))
                writer.writerow((name, terms, scaled, approximation, abs(error), tail))

        worst_defect = mp.mpf(0)
        with (OUT / "cap-defect.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("u", "cap_height", "maple", "rationalized", "relative_error"))
            for u, c, expected in defects:
                radius2, c_value, expected = mp.mpf(u), mp.mpf(c), mp.mpf(expected)
                delta = 1-c_value**2-radius2
                divisor = mp.sqrt((1-radius2)*(radius2+c_value**2))+c_value
                actual = mp.asinh(delta/divisor)
                if expected == 0 and actual != 0:
                    raise ArithmeticError("The cap defect at the cap/sphere junction must vanish exactly")
                error = abs(actual-expected)/expected if expected else mp.mpf(0)
                worst_defect = max(worst_defect, error)
                writer.writerow((u, c, expected, actual, error))
        if worst_defect > tolerance:
            raise ArithmeticError(f"Rationalized cap defect disagrees with Maple: {worst_defect}")

        with (OUT / "values.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("case", "g", "q", "z", "period"))
            writer.writerows((name, *inputs[name], reference[name]) for name in inputs)
        print(f"{len(inputs)} normalized periods, precision difference {mp.nstr(precision_difference, 5)}")
        print(f"Mixed period {mp.nstr(reference['mixed'], 22)}")
        print(f"{len(defects)} cap-defect checks, maximum relative difference {mp.nstr(worst_defect, 5)}")
        for terms, observed in sorted(errors.items()):
            print(f"Far-rim series with {terms} terms, maximum relative error {mp.nstr(max(observed), 5)}")


if __name__ == "__main__":
    main()
