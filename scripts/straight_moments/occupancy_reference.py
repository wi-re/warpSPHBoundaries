"""Dense Wendland6 reference from Maple's elementary endpoint reduction."""

from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import os
import subprocess

from check_straight_moments import ROOT


def endpoint_coefficients(heights, maple, folder):
    source = ['read "maple/moment_reference.mpl":', 'read "maple/grazing_occupancy.mpl":',
              'Digits := 105:', 'W := profiles["Wendland6"]:',
              'H := W[1]*int(expand(s*W[3](s,1/2)),s=r..1):']
    for height in heights:
        source.append(f'b := OccupancyCap:-EndpointCoefficients({Fraction(height)},H,r):')
        source.append('printf("ROW"): for v in b do printf(" %.96e",evalf(v)) end do: printf("\\n"):')
    program = folder / "domain-reference.mpl"
    program.write_text("\n".join(source + ["quit:"]) + "\n")
    completed = subprocess.run([maple, "-q", str(program.resolve())], cwd=ROOT, capture_output=True, text=True)
    log = folder / "domain-reference.log"
    log.write_text(completed.stdout + completed.stderr)
    rows = [line.split()[1:] for line in completed.stdout.splitlines() if line.startswith("ROW ")]
    if completed.returncode or "Error," in (completed.stdout + completed.stderr) or len(rows) != len(heights):
        raise RuntimeError(f"Incomplete Maple coefficients. See {log}")
    return rows


def flux_row(args):
    import mpmath as mp

    height, lower, upper, row = args
    with mp.workdps(88):
        angle, inverse, *poly = map(mp.mpf, row)
        a = mp.mpf(height)
        chord = mp.sqrt((1-a)*(1+a))
        chord_float = float(chord)
        polynomial = poly[::-1]
        values = {0.0: mp.mpf(0)}

        def evaluate(s):
            t = s / (mp.sqrt(a*a+s*s) + a)
            rational = mp.polyval(polynomial, 1 / (1-t*t))
            return 2*(angle*mp.atan(t) + inverse*mp.atanh(t) + t*rational)

        rim = evaluate(chord)

        def primitive(endpoint):
            distance = abs(endpoint)
            if distance > chord_float:
                mass = rim
            else:
                if distance not in values:
                    values[distance] = evaluate(min(mp.mpf(distance), chord))
                mass = values[distance]
            return -mass if endpoint < 0 else mass

        return [float(primitive(hi)-primitive(lo)) for lo, hi in zip(lower, upper, strict=True)]


def occupancy_reference(x, y, upper, maple, folder):
    import numpy as np

    heights = sorted({abs(float(d)) for d in y if 0 < abs(d) < 1})
    coefficients = endpoint_coefficients(heights, maple, folder)
    lower, upper = (-x).tolist(), upper.tolist()
    tasks = [(h, lower, upper, c) for h, c in zip(heights, coefficients, strict=True)]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        computed = dict(zip(heights, pool.map(flux_row, tasks, chunksize=4), strict=True))
    result = np.zeros((len(y), len(x)))
    for i, height in enumerate(map(float, y)):
        if 0 < abs(height) < 1:
            result[i] = computed[abs(height)]
            if height < 0:
                result[i] *= -1
    return result
