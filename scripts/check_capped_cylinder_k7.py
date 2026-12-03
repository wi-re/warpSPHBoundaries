"""Check K7 against independent Maple Euler panels and the tangency dilogarithm."""

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import math
import random
import subprocess

import mpmath as mp
import warp as wp
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.capped_cylinder_k7 import capped_cylinder_k7

from capped_side_euler_reference import periods
from check_capped_cylinder_log import SEED, run
from check_straight_moments import ROOT, typed


NAME = "CappedCylinderK7"
OUT = ROOT / "results" / "capped-cylinder-k7"


@wp.kernel(enable_backward=False)
def evaluate(points: wp.array2d(dtype=scalar_t), values: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    values[i, 0] = capped_cylinder_k7(points[i, 0], points[i, 1], points[i, 2])


def grid(precision):
    indices = {}

    def add(g, q, c):
        point = tuple(typed(value, precision) for value in (g, q, c))
        return indices.setdefault(point, len(indices))

    gaps = [i/8 for i in range(8)]
    heights = [0., .03125, .0625, .125, .25, .375, .5, .625, .75,
               .8125, .84375, .875, .9375, 1.]
    charts = {}
    for key, q, label in (("radius", 1/9, "Far rim · q = 1/9"),
                          ("clipped", .375, "Clipped rim · q = 3/8"),
                          ("mixed-witness", 4/9, "Mixed witness slice · q = 4/9"),
                          ("tangent", .5, "Far tangency · q = 1/2")):
        charts[key] = {"label": label, "shape": "rect", "x": gaps, "y": heights,
                       "parameters": {"q": typed(q, precision)},
                       "vertices": [[add(g,q,c) for g in gaps] for c in heights]}
    required = {add(.25, 1/(1.25+2*radius), 1.) for radius in (1.,2.,4.,8.,16.,32.,64.,128.)}
    required.update(add(*point) for point in (
        (0., .5, 1.), (.25, .5, 1.), (.875, .5, 1.), (1-2**-8, .375, 1.),
        (.25, 2.**-24, 1.), (0., .375, .875), (.25, .5, .875), (.25, .375, .875),
        (-.25, .375, .875), (0., .5, 0.),
        (.25, 1/9, .5), (.25, 4/9, .5), (0., 1/9, 2.**-24), (0., 1/9, .03125),
        (1-2.**-8, .375, .0625), (.25, .5, .6875), (.25, .375, .8125),
    ))
    rng = random.Random(SEED+1)
    for _ in range(48):
        add(*sample(rng, precision))
        required.add(add(*sample_active(rng, precision)))
    for a in (.0625, .125, .25, .5):
        for kappa in (.5, .6, .624):
            far = math.sqrt(a+(1-a)/kappa)
            for c in (.0625, .25, .5, .75, .8125, .875):
                required.add(add(math.sqrt(a), 1/(1+far), c))
    return list(indices), charts, required


def reference(points, executable, folder):
    source = folder / "reference.mpl"
    calls = [f'emit("grid{i}",{",".join(str(Fraction(value)) for value in point)}):'
             for i, point in enumerate(points)]
    source.write_text("\n".join(['read "maple/capped_log_k7.mpl":', *calls, "quit:", ""]))
    receipt = folder / "maple.log"
    with receipt.open("w") as stream:
        subprocess.run([executable, "-q", str(source)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    lines = receipt.read_text().splitlines()
    if not any(line.startswith("PASS ") for line in lines) or any("Error," in line for line in lines):
        raise ValueError("Incomplete independent Maple export")
    panels, exact, checks = defaultdict(list), {}, {}
    for line in lines:
        if line.startswith("ATOM "):
            header, coefficients = line.split("|")
            _, case, *parameters = header.split()
            panels[case].append((tuple(parameters), coefficients.split()))
        elif line.startswith(("EXACT ", "CHECK ")):
            name, case, value = line.split()
            (exact if name == "EXACT" else checks)[case] = value
    names = [f"grid{i}" for i in range(len(points))]
    if set(names) != set(panels) | set(exact) or not checks:
        raise ValueError("K7 references are missing exact inputs or tangent controls")

    def evaluate_euler(digits):
        with mp.workdps(digits):
            result = {}
            for case in names:
                if case in exact:
                    result[case] = mp.mpf(exact[case])
                else:
                    result[case] = mp.fsum(mp.fdot(tuple(map(mp.mpf, coeffs)), periods(spec,digits)[1])
                                          for spec, coeffs in panels[case])
            return result

    lower = evaluate_euler(44)
    values = evaluate_euler(60)
    with mp.workdps(60):
        if max(abs(lower[name]-values[name]) for name in names) > mp.mpf("1e-24"):
            raise ArithmeticError("K7 Euler oracle did not converge at the represented inputs")
        for name, value in checks.items():
            if abs(values[name]-mp.mpf(value)) > mp.mpf("1e-24"):
                raise ArithmeticError("Independent Ti2 normalization differs from K7 Euler panels")
        return [Decimal(mp.nstr(values[name], 48)) for name in names]


def sample(rng, precision):
    g = rng.uniform(-.375, .375)
    q = .5 if rng.randrange(5) == 0 else rng.uniform(.015,.44)
    cap = rng.uniform(.83,.93) if rng.randrange(3) == 0 else 1.
    return tuple(typed(value, precision) for value in (g, q, cap))


def sample_active(rng, precision):
    g = rng.uniform(-.95, .95)
    q = rng.uniform(.015, .38)
    height = min(math.sqrt((1-abs(g))*(1+abs(g))), math.sqrt(2/3))
    return tuple(typed(value, precision) for value in (g, q, height*rng.uniform(.015, .995)))


if __name__ == "__main__":
    run(NAME, OUT, grid, reference, sample, evaluate,
        "Finite randomized saturated, high-cap and far-tangent baseline inputs",
        new_only=(sample_active, "Finite randomized newly supported active-cap K7 inputs"))
