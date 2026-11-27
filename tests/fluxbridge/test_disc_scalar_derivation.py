"""CPU-only feasibility check against the frozen independent volume-shell oracle."""
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest


FIXTURE = Path(__file__).parents[1] / "fixtures" / "fluxbridge-diskbox-v1.json"
CASES = [
    case for case in json.loads(FIXTURE.read_text())["cases"]
    if case["kind"] == "disk" and case["kernel"] == "w2"
]
COEFFICIENTS = (1, 0, -10, 20, -15, 4)


def circle_mass(radius, signed_distance):
    """Exact arc reduction evaluated at diagnostic precision, support one."""
    R = radius
    D = R + signed_distance
    if D >= 1 + R:
        return mp.mpf(0)
    if R >= 1 + D:
        return mp.mpf(1)
    if D == 0:
        return 14 * sum(c * R**(k + 2) / (k + 2) for k, c in enumerate(COEFFICIENTS))

    A, B = R**2 + D**2, 2 * R * D
    phi, theta = mp.pi, mp.mpf(0)
    if D + R > 1:
        phi = mp.acos((A - 1) / B)
        theta = mp.acos((1 + D**2 - R**2) / (2 * D))

    gap = abs(D - R)
    powers = {0: phi}
    if gap:
        parameter = -2 * B / gap**2
        powers[-1] = 2 * mp.ellipf(phi / 2, parameter) / gap
        powers[1] = 2 * gap * mp.ellipe(phi / 2, parameter)
    else:
        powers[1] = 4 * R * (1 - mp.cos(phi / 2))
    radius_at_end = mp.sqrt(gap**2 + 2 * B * mp.sin(phi / 2)**2)
    for k in range(6):
        lower = 0 if k < 1 or (k == 1 and gap == 0) else k * (B**2 - A**2) * powers[k - 2]
        powers[k + 2] = (2 * (k + 1) * A * powers[k] + lower
                         - 2 * B * mp.sin(phi) * radius_at_end**k) / (k + 2)
    return (theta + 7 * sum(c * (powers[k + 2] + (R**2 - D**2) * powers[k]) / (k + 2)
                            for k, c in enumerate(COEFFICIENTS))) / mp.pi


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"R{c['radius']}_d{c['distance']}")
def test_disc_c2_mass_arc_identity(case):
    with mp.workdps(100):
        mass = circle_mass(mp.mpf(case["radius"]), mp.mpf(case["distance"]))
        assert abs(mass - mp.mpf(case["invariants"][0])) < mp.mpf("1e-55")


def elliptic_seeds(half_angle, gap_squared, scale, dtype):
    """Legendre F/E in homogeneous Carlson form; one shared duplication loop."""
    sine = np.sin(half_angle)
    x = gap_squared * np.cos(half_angle)**dtype(2)
    y = gap_squared + scale * sine * sine
    z = gap_squared
    factor, accumulated = dtype(1), dtype(0)
    tolerance = dtype(.001 if dtype == np.float32 else .00001)
    for _ in range(24):
        mean_f = (x + y + z) / dtype(3)
        mean_d = (x + y + dtype(3) * z) / dtype(5)
        df = [dtype(1) - v / mean_f for v in (x, y, z)]
        dd = [dtype(1) - v / mean_d for v in (x, y, z)]
        if max(abs(v) for v in df + dd) < tolerance:
            break
        sx, sy, sz = np.sqrt(x), np.sqrt(y), np.sqrt(z)
        lam = sx * sy + sz * (sx + sy)
        accumulated += factor / (sz * (z + lam))
        factor /= dtype(4)
        x, y, z = ((v + lam) / dtype(4) for v in (x, y, z))
    else:
        raise ArithmeticError("Carlson duplication did not converge on this fixture")

    delta_f = sum((v * v for v in df), start=dtype(0))
    delta_d = dd[0] * dd[0] + dd[1] * dd[1] + dtype(3) * dd[2] * dd[2]
    rf = (dtype(1) + delta_f / dtype(20)) / np.sqrt(mean_f)
    rd = dtype(3) * accumulated + factor * (dtype(1) + dtype(3 / 28) * delta_d) / (mean_d * np.sqrt(mean_d))
    return dtype(2) * sine * rf, dtype(2) * gap_squared * sine * (rf + scale * sine * sine * rd / dtype(3))


def short_arc_powers(z, gap, scale, dtype):
    """Analytic binomial expansion of the geometric Jacobian on the short arc."""
    eta = z * z / scale
    gap_squared = gap * gap
    coefficient, eta_power = dtype(1), dtype(1)
    totals = np.zeros(8, dtype=dtype)
    cap = 22 if dtype == np.float32 else 46
    cutoff = dtype(1e-9 if dtype == np.float32 else 1e-18)
    # At exact surface the k=1 lower contribution vanishes identically.
    lower = np.arcsinh(z / gap) if gap else dtype(0)
    for j in range(cap):
        if j:
            lower = (z / scale * eta_power - dtype(2*j - 1) * (gap_squared / scale) * lower) / dtype(2*j)
            eta_power *= eta
        moments = {-1: lower, 0: z * eta_power / dtype(2*j + 1)}
        for k in range(1, 8):
            moments[k] = (z * eta_power + dtype(k) * gap_squared * moments[k - 2]) / dtype(2*j + 1 + k)
        for k in range(8):
            totals[k] += coefficient * moments[k]
        if eta_power < cutoff:
            break
        coefficient *= dtype(2*j + 1) / dtype(2*j + 2)
    return dtype(2) * totals / np.sqrt(scale)


def machine_mass(radius, center_distance, dtype):
    """CPU numerical diagnostic. Inputs and intermediate arithmetic use dtype."""
    R, D = dtype(radius), dtype(center_distance)
    one, pi = dtype(1), dtype(np.pi)
    gap = abs(D - R)
    kappa = (R - D) * (R + D)
    if D >= one + R:
        return dtype(0)
    if R >= one + D:
        return one
    if D == 0:
        return sum((dtype(14*c) * R**dtype(k + 2) / dtype(k + 2)
                    for k, c in enumerate(COEFFICIENTS)), start=dtype(0))

    scale = dtype(4) * D * R
    gap_squared = gap * gap
    mean_squared = gap_squared + scale / dtype(2)
    if D + R <= one:
        phi, theta, eta, end = pi, dtype(0), one, D + R
    else:
        z = np.sqrt((one - gap) * (one + gap))
        far = np.sqrt((R + D - one) * (R + D + one))
        phi = dtype(2) * np.arctan2(z, far)
        theta = np.arctan2(z * far, one - kappa)
        eta, end = z * z / scale, one
    if eta <= dtype(.375) and gap_squared <= scale:
        powers = short_arc_powers(z, gap, scale, dtype)
    else:
        powers = {0: phi}
        if gap:
            powers[-1], powers[1] = elliptic_seeds(phi / dtype(2), gap_squared, scale, dtype)
        else:
            powers[1] = dtype(8) * R * np.sin(phi / dtype(4))**dtype(2)
        for k in range(6):
            lower = dtype(0) if k == 0 or (k == 1 and gap == 0) else -dtype(k) * kappa * kappa * powers[k - 2]
            powers[k + 2] = (dtype(2*(k+1)) * mean_squared * powers[k] + lower
                             - scale * np.sin(phi) * end**dtype(k)) / dtype(k + 2)

    solid = sum((dtype(c) * (powers[k + 2] + kappa * powers[k]) / dtype(k + 2)
                 for k, c in enumerate(COEFFICIENTS)), start=dtype(0))
    return (theta + dtype(7) * solid) / pi


@pytest.mark.parametrize("dtype,budget", [(np.float32, 1e-5), (np.float64, 1e-10)])
def test_machine_disc_scalar_against_frozen_volume_integrals(dtype, budget):
    for case in CASES:
        radius = dtype(case["radius"])
        value = machine_mass(radius, radius + dtype(case["distance"]), dtype)
        assert value.dtype == np.dtype(dtype)
        ref = float(case["invariants"][0])
        assert abs(float(value) - ref) / (1 + abs(ref)) <= budget, case


@pytest.mark.parametrize("dtype,budget", [(np.float32, 1e-5), (np.float64, 1e-10)])
def test_machine_disc_scalar_across_arc_sizes(dtype, budget):
    for radius in (.125, .25, .5, .75, 1., 1.5, 2., 4., 8., 16.):
        for distance in (-.875, -.5, -.2, -.05, 0., .05, .2, .5, .875):
            center_distance = dtype(radius) + dtype(distance)
            if center_distance < 0:
                continue
            value = machine_mass(radius, center_distance, dtype)
            with mp.workdps(60):
                ref = float(circle_mass(mp.mpf(radius), mp.mpf(float(center_distance)) - radius))
            assert abs(float(value) - ref) / (1 + abs(ref)) <= budget, (radius, distance)
