"""Measure the internal C2 disc mass and check physical range near both tangencies."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHBoundaries.fluxbridge._disc_scalar import mass_function


@lru_cache(None)
def action(precision):
    real = getattr(wp, precision)
    mass = mass_function(precision)

    @wp.kernel(module="unique", enable_backward=False)
    def evaluate(radius: wp.array(dtype=real), distance: wp.array(dtype=real), result: wp.array(dtype=real)):
        i = wp.tid()
        result[i] = mass(radius[i], distance[i])

    return evaluate


@lru_cache(None)
def nodes(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1) / 2, w / 2


def oracle(radius, distance, order, profile="kernel"):
    """Independent validation via nonnegative radial shells, with the support set to one."""
    t, w = nodes(order)

    def shape(r):
        if profile == "support":
            return np.ones_like(r)
        return (7 / np.pi) * (1 - r)**4 * (1 + 4*r)

    full_radius = max(0, min(1, radius - distance))
    r = full_radius * t
    full = full_radius * np.sum(w * (2*np.pi) * r * shape(r))
    a, b = abs(radius - distance), min(1., radius + distance)
    if distance <= 0 or a >= b:
        return float(full)

    # Map both ends of the clipped interval smoothly. Heron's product retains
    # the small intersection angle; atan2 supplies the correct interior branch.
    r = a + (b-a) * np.sin(np.pi*t/2)**2
    jacobian = (b-a) * (np.pi/2) * np.sin(np.pi*t)
    area_squared = ((radius+distance-r) * (radius+distance+r)) * ((r-a) * (r+a))
    angle = np.arctan2(np.sqrt(area_squared), r*r + (distance-radius)*(distance+radius))
    return float(full + np.sum(w * jacobian * (2*angle) * r * shape(r)))


RADII = (.125, .25, .5, .75, 1., 1.5, 2., 4., 8., 16.)
OFFSETS = (-1., -.99, -.975, -.95, -.9, -.875, -.5, -.2, -.05, 0.,
           .05, .2, .5, .75, .875, .9, .925, .95, .975, .99, .995, 1.)


def run(device, grazing=False):
    result = {"device": str(device), "workload": "grazing" if grazing else "mixed", "accuracy": [], "performance": []}
    for precision in ("float32", "float64"):
        real = getattr(wp, precision)
        dtype = getattr(np, precision)
        cases = [(float(dtype(r)), float(dtype(r) + dtype(o)), o) for r in RADII for o in OFFSETS
                 if dtype(r) + dtype(o) >= 0]
        kernel = action(precision)

        def buffers(values):
            radius = wp.array(values[:, 0].copy(), dtype=real, device=device)
            distance = wp.array(values[:, 1].copy(), dtype=real, device=device)
            return [radius, distance, wp.empty(len(values), dtype=real, device=device)]

        arrays = buffers(np.asarray(cases, dtype=dtype))
        wp.launch(kernel, len(cases), inputs=arrays, device=device)
        for (radius, distance, offset), value in zip(cases, arrays[2].numpy().astype(float)):
            ref = oracle(radius, distance, 256)
            error = abs(value - ref)
            result["accuracy"].append(dict(
                precision=precision, radius=radius, distance=distance, offset=offset, value=value,
                truth=ref, quadrature_difference=abs(oracle(radius, distance, 128) - ref),
                scaled_error=error / (1 + ref), relative_error=error/ref if ref else None,
                in_range=bool(0 <= value <= 1),
            ))

        # Every timed input has a clipped lens. Exact full/empty cases would
        # inflate the measured rate because the primitive exits immediately.
        clipped = [(r, d) for r, d, o in cases if abs(d-r) < 1 and d+r > 1 and d > 0
                   and (.90 <= abs(o) <= .995 if grazing else abs(o) <= .875)]
        random = np.random.default_rng(128)
        for count in ((65536, 262144, 1048576) if device.is_cuda else (16384, 65536)):
            indices = random.integers(len(clipped), size=count)
            arrays = buffers(np.asarray(clipped, dtype=dtype)[indices])

            def launch():
                wp.launch(kernel, count, inputs=arrays, device=device)

            with wp.ScopedDevice(device):
                timed = measure(launch, device, 7)
                use = resources(kernel, device, 256)
            result["performance"].append(dict(
                precision=precision, n=count, mixed_count=len(clipped), **timed, resources=use,
                million_pairs_per_second=count / (timed["milliseconds"] * 1000),
            ))
    return result


def exterior_scan(device):
    """Refine the exterior offsets to check the transition to the tail formula."""
    result = []
    for precision in ("float32", "float64"):
        dtype = getattr(np, precision)
        real = getattr(wp, precision)
        cases = np.array([(radius, dtype(radius) + dtype(offset))
                          for radius in RADII for offset in np.linspace(0, 1, 201)], dtype=dtype)
        inputs = [wp.array(cases[:, i].copy(), dtype=real, device=device) for i in (0, 1)]
        out = wp.empty_like(inputs[0])
        wp.launch(action(precision), len(cases), inputs=inputs+[out], device=device)
        for (radius, distance), value in zip(cases.astype(float), out.numpy().astype(float)):
            reference = oracle(radius, distance, 256)
            error = abs(value-reference)
            result.append(dict(precision=precision, radius=radius, distance=distance,
                               value=value, truth=reference, in_range=bool(0 <= value <= 1),
                               scaled_error=error/(1+reference),
                               relative_error=error/reference if reference else None))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("output", type=Path)
    parser.add_argument("--exterior-scan", action="store_true", help="also check 201 exterior offsets per radius")
    parser.add_argument("--grazing", action="store_true", help="time only clipped overlaps at 0.90 to 0.995 support radii from the surface")
    args = parser.parse_args()
    result = run(wp.get_device(args.device), grazing=args.grazing)
    if args.exterior_scan:
        result["exterior_scan"] = exterior_scan(wp.get_device(args.device))
    args.output.write_text(json.dumps(result, indent=2))
    for precision in ("float32", "float64"):
        rows = [r for r in result["accuracy"] if r["precision"] == precision]
        print(precision, len(rows), "negative", sum(r["value"] < 0 for r in rows),
              "above one", sum(r["value"] > 1 for r in rows),
              "worst scaled error", max(r["scaled_error"] for r in rows))
    for row in result["performance"]:
        print(row["n"], row["precision"], row["million_pairs_per_second"], "M pairs/s")
