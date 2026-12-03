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
from check_straight_moments import ROOT, adjacent, typed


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
                          ("mixed-witness", 4/9, "Mixed witness · q = 4/9"),
                          ("wide", 15/32, "Wide clipped rim · q = 15/32"),
                          ("tangent", .5, "Far tangency · q = 1/2"),
                          ("whole", 5/8, "Whole rim · q = 5/8")):
        q = typed(q, precision)
        axis = [g for g in gaps if (1+Fraction(g))*Fraction(q) < 1]
        charts[key] = {"label": label, "shape": "rect", "x": axis, "y": heights,
                       "parameters": {"q": q},
                       "vertices": [[add(g,q,c) for g in axis] for c in heights]}
    for radius in (1.,2.,4.,8.,16.,32.,64.,128.):
        add(.25, 1/(1.25+2*radius), 1.)
    for point in (
        (0., .5, 1.), (.25, .5, 1.), (.875, .5, 1.), (1-2**-8, .375, 1.),
        (.25, 2.**-24, 1.), (0., .375, .875), (.25, .5, .875), (.25, .375, .875),
        (-.25, .375, .875), (0., .5, 0.),
        (.25, 1/9, .5), (.25, 4/9, .5), (0., 1/9, 2.**-24), (0., 1/9, .03125),
        (1-2.**-8, .375, .0625), (.25, .5, .6875), (.25, .375, .8125),
        (.25, 15/32, .5), (.25, 15/32, 1.), (.25, .5, .25), (1., .375, .5),
        (.125, .625, .5), (.125, .625, .875), (.125, .625, 1.),
        (-.125, .625, .875), (0., .625, .5), (.125, .625, 0.),
    ):
        add(*point)
    rng = random.Random(SEED+1)
    for _ in range(48):
        add(*sample(rng, precision))
        add(*sample_active(rng, precision))
    for a in (.0625, .125, .25, .5):
        for kappa in (.5, .6, .624, .625, .626, .875, .99):
            far = math.sqrt(a+(1-a)/kappa)
            for c in (.0625, .25, .5, .75, .8125, .875):
                add(math.sqrt(a), 1/(1+far), c)
    for _ in range(48):
        add(*sample_extended(rng, precision))
    for g in (0., .25, .875, adjacent(1., -1, precision)):
        for q in (adjacent(.5, -1, precision), .5, adjacent(.5, 1, precision),
                  adjacent(typed(1/(1+g), precision), -1, precision), 2.**-80):
            if (1+Fraction(g))*Fraction(q) >= 1:
                continue
            far = (1-Fraction(q))/Fraction(q)
            for height2 in (max(Fraction(0), 1-far**2), 1-Fraction(g)**2):
                height = typed(math.sqrt(height2), precision)
                add(g, q, height)
                if height > 0.:
                    for direction in (-1, 1):
                        add(g, q, adjacent(height, direction, precision))
            add(g, q, 2.**-30)
    return list(indices), charts, set(indices.values())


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
            _, case, *parameters = line.split()
            panels[case].append(tuple(parameters))
        elif line.startswith(("EXACT ", "CHECK ")):
            name, case, value = line.split()
            (exact if name == "EXACT" else checks)[case] = value
    names = [f"grid{i}" for i in range(len(points))]
    if set(names) != set(panels) | set(exact) or not checks:
        raise ValueError("K7 references are missing exact inputs or tangent controls")

    def evaluate_euler(digits):
        result = {}
        for case in names:
            if case in exact:
                result[case] = mp.mpf(exact[case])
                continue
            # A thin interval can lose leading digits when forming its two
            # square-root endpoints, before evaluating its Euler moments.
            extra = 0
            for spec in panels[case]:
                lo, hi = map(Fraction, spec[:2])
                ratio = hi/(hi-lo)
                ratio_bits = ratio.numerator.bit_length()-ratio.denominator.bit_length()
                extra = max(extra, math.ceil(ratio_bits*math.log10(2)))
            working = digits+extra
            with mp.workdps(working):
                result[case] = mp.fsum(periods(spec,working)[1][0] for spec in panels[case])
        return result

    lower = evaluate_euler(44)
    values = evaluate_euler(60)
    with mp.workdps(60):
        if max(abs(lower[name]-values[name])/abs(values[name])
               for name in names if values[name]) > mp.mpf("1e-24"):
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


def sample_extended(rng, precision):
    g = rng.uniform(-.875, .875)
    near = abs(g)
    near_height = math.sqrt((1-near)*(1+near))
    rim = rng.randrange(3)
    if rim == 0:
        kappa = rng.uniform(.65, .9999)
        q = 1/(1+math.sqrt(g*g+(1-g*g)/kappa))
        c = rng.uniform(.005, 1.2)
    elif rim == 1:
        q = .5
        c = near_height*rng.uniform(.005, .6)
    else:
        far = rng.uniform(near+1e-4*(1-near), 1-.0001)
        q = 1/(1+far)
        c = rng.uniform(.005, 1.2)
    return tuple(typed(value, precision) for value in (g, q, c))


if __name__ == "__main__":
    run(NAME, OUT, grid, reference, sample, evaluate,
        "Finite randomized saturated, high-cap and far-tangent baseline inputs",
        new_only=(sample_extended, "Randomized wide, shallow tangent and whole-rim K7 inputs"))
