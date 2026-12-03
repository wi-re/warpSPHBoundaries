"""Offline real endpoint reference for the Wendland2 solid cylinder gradient."""
from fractions import Fraction

import mpmath as mp
import numpy as np

from check_disc_moments import GAPS, RADII
from cylinder_appell_reference import whole_moments
from cylinder_gradient_reference import OUT


def whole_gradient(radius, distance):
    if distance + radius > 1 or min(distance, radius) < 0:
        raise ValueError("the real whole-ring formula requires 0 <= d+R <= 1")
    if not radius or not distance:
        return mp.mpf(0)

    a = (distance - radius)**2
    b = (distance + radius)**2
    span = 4 * distance * radius
    height = 1 - a
    m = span / height
    half = mp.mpf("0.5")

    # Leave (1-t) in the measure so all four moments exist at m=1.
    def moment(j):
        if m == 1:
            return 1 / (j + half)
        return mp.beta(j + half, 1 + half) * mp.hyp2f1(half, j + half, j + 2, m)

    moments = [moment(j) for j in range(4)]
    if a == 0:
        weighted = [value / span for value in moments]
    else:
        if m == 1:
            pole = 2 * mp.atan(mp.sqrt(span / a)) / mp.sqrt(span * a)
        else:
            pole = (2 / span) * (b * mp.ellippi(-span / a, m) / a - mp.ellipk(m))
        weighted = []
        for value in moments:
            pole = (value - a * pole) / span
            weighted.append(pole)

    # Eliminate the log polynomial in descending degree as in Maple's reduced().
    # Its original coefficient is -3/2*t*(1-t)*(a+span*t)*(a+4+span*t).
    u0, u1, u2 = a * (a + 4), span * (2*a + 4), span**2
    remainder = [mp.mpf(0), -3*half*u0, -3*half*(u1-u0), -3*half*(u2-u1), 3*half*u2]
    primitive = [mp.mpf(0)] * 4
    for j in reversed(range(4)):
        primitive[j] = -remainder[j+1] / (j+1)
        remainder[j] -= (j + half) * primitive[j]
    profile = [height * (2 + 13*a), span * (13*height - 2 - 13*a), -13*span**2]
    algebraic = (mp.fdot(profile, moments[1:]) + span * mp.fdot(primitive, weighted)) / (2 * mp.sqrt(height))
    if m == 1:
        ratio = min(distance, radius) / max(distance, radius)
        angular_log = 4 * mp.im(mp.polylog(2, 1j * mp.sqrt(ratio)))
    else:
        angular_log = whole_moments(a / b, b)[0]
    return 80 * distance * radius**2 * (21 / (2*mp.pi)) * (algebraic + remainder[0]*angular_log)


def check_volume_controls():
    log = (OUT.parent / "cylinder-gradient-appell" / "maple.log").read_text()
    if "PASS shifted cylinder gradient" not in log or "Error," in log:
        raise ValueError("incomplete Maple volume checks")
    checked = set()
    for line in log.splitlines():
        if line.startswith("BULK "):
            _, d, r, volume, tail = line.split()
            distance, radius = map(Fraction, (d, r))
            point = [mp.mpf(v.numerator) / v.denominator for v in (radius, distance)]
            error = abs(whole_gradient(*point) - mp.mpf(volume))
            # 96-term offline angular log, with a 2^-95 axial factor budget.
            # Check 23 decimal places in the physical component at these controls.
            if error > mp.mpf(tail) + mp.mpf("1e-23"):
                raise ValueError(f"real endpoints disagree with volume at d={d}, R={r}: {error}")
            checked.add((distance, radius))
    if len(checked) != 3:
        raise ValueError("expected three independent bulk controls")


def generate():
    mp.mp.dps = 65
    check_volume_controls()
    field = np.full((len(RADII), len(GAPS)), np.nan)
    for i, radius in enumerate(RADII):
        for j, gap in enumerate(GAPS):
            distance = radius + gap
            if distance >= 0 and distance + radius <= 1:
                field[i, j] = float(whole_gradient(mp.mpf(float(radius)), mp.mpf(float(distance))))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "whole-reference.npz", radius=RADII, gap=GAPS, gradient=field)
    print("Real whole-ring reference cells:", np.isfinite(field).sum())


if __name__ == "__main__":
    generate()
