"""Measure an offline Warp SDF grid on the obstaclePair box and NACA 2412 contour."""

import argparse
import csv
from fractions import Fraction
import json
from math import atan2, ceil, degrees, hypot, isfinite
import os
from pathlib import Path
from shutil import which
from statistics import median
from struct import pack, unpack
import subprocess
from typing import NamedTuple

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from warpSPHBoundaries.fluxbridge.math.bounds import segment_distance_sq
from warpSPHBoundaries.fluxbridge.triangles.search import cross
from warpSPHBoundaries.fluxbridge.types.geometry import vec2

ROOT = Path(__file__).resolve().parents[1]
DX = 2 / 128  # obstaclePair's configured L / nx
RADIUS = 2 / 8


@wp.kernel(enable_backward=False)
def bake(contour: wp.array(dtype=vec2), origin: vec2, spacing: scalar_t,
         field: wp.array2d(dtype=scalar_t)):
    i, j = wp.tid()
    q = origin + spacing * vec2(scalar_t(i), scalar_t(j))
    nearest = scalar_t(wp.inf)
    winding = int(0)
    for k in range(contour.shape[0]):
        a, b = contour[k], contour[(k + 1) % contour.shape[0]]
        nearest = wp.min(nearest, segment_distance_sq(q, a, b))
        side = cross(b - a, q - a)
        if a[1] <= q[1] and b[1] > q[1] and side > scalar_t(0):
            winding += 1
        if b[1] <= q[1] and a[1] > q[1] and side < scalar_t(0):
            winding -= 1
    gap = wp.sqrt(nearest)
    if winding != 0:
        gap = -gap
    field[i, j] = gap


@wp.func
def bilinear(field: wp.array2d(dtype=scalar_t), i: int, j: int, s: scalar_t, t: scalar_t):
    return wp.lerp(wp.lerp(field[i, j], field[i + 1, j], s),
                   wp.lerp(field[i, j + 1], field[i + 1, j + 1], s), t)


@wp.kernel(enable_backward=False)
def query_wall(inputs: wp.array2d(dtype=scalar_t), field: wp.array2d(dtype=scalar_t),
               origin: vec2, spacing: scalar_t, dx: scalar_t, out: wp.array2d(dtype=scalar_t)):
    row = wp.tid()
    q = (vec2(inputs[row, 0], inputs[row, 1]) - origin) / spacing
    i, j = int(wp.floor(q[0])), int(wp.floor(q[1]))
    if i < 0 or j < 0 or i + 2 >= field.shape[0] or j + 2 >= field.shape[1]:
        for k in range(5):
            out[row, k] = scalar_t(wp.nan)
        return
    s, t = q[0] - scalar_t(i), q[1] - scalar_t(j)
    gap = bilinear(field, i, j, s, t)
    # Interpolating the forward differences of the four cell vertices is
    # equivalent to differencing the interpolant at q and q + spacing*axis.
    grad = vec2(bilinear(field, i + 1, j, s, t) - gap,
                bilinear(field, i, j + 1, s, t) - gap)
    normal = wp.normalize(grad)
    impulse = vec2(scalar_t(0))
    if gap < scalar_t(0.25) * dx:
        velocity = vec2(inputs[row, 2], inputs[row, 3])
        ramp = scalar_t(3) - scalar_t(4) * wp.clamp(scalar_t(0.5) + gap / dx, scalar_t(0.25), scalar_t(1))
        impulse = -ramp * wp.min(scalar_t(0), wp.dot(velocity, normal)) * normal
    out[row, 0] = gap
    out[row, 1] = normal[0]
    out[row, 2] = normal[1]
    out[row, 3] = impulse[0]
    out[row, 4] = impulse[1]


class Reference(NamedTuple):
    gap: float
    nx: float
    ny: float
    unique: bool
    active: bool
    dvx: float
    dvy: float


def represented(value):
    if scalar_t == wp.float32:
        return unpack("f", pack("f", value))[0]
    return float(value)


def box_controls():
    r = RADIUS
    contour = [(-r, -r), (r, -r), (r, r), (-r, r)]
    probes = [("face", (r + d * DX, 0, -1, 0)) for d in (0.125, 0, -0.5)]
    probes += [("interior", (r - 2*DX, r - 3*DX, -1, 0)), ("interior", (0, 0, -1, 0))]
    for x in (-1, 1):
        for y in (-1, 1):
            for s in (-0.5, -0.1, 0, 0.1, 0.2):
                for t in (-0.5, -0.1, 0, 0.1, 0.2):
                    probes.append(("corner", (x*(r + s*DX), y*(r + t*DX), -x, 0)))
    return contour, probes, [("face", i) for i in range(4)]


def naca_controls():
    # Reuse the existing authoring helper in this offline driver only. The
    # prototype kernels take the same closed directed contour for any shape.
    from warpSPH.geometry.naca import generate_naca_airfoil

    chord = 2 * RADIUS  # match the box's streamwise length
    points = generate_naca_airfoil("2412", num_points=300)
    contour = [(represented(chord*(x - 0.5)), represented(chord*y)) for x, y in points]
    if contour[0] == contour[-1]:
        contour.pop()
    selected = [("leading_edge", i) for i in (0, 2, 8, 590, 597, 598)]
    selected += [("mid_chord", i) for i in (65, 150, 230, 370, 450, 530)]
    selected += [("trailing_edge", i) for i in (285, 295, 298, 299, 300, 305, 315)]
    return contour, [], selected


def registered_box_probes(device):
    from warpSPH.cases import importCase
    from warpSPH.runner import RunConfiguration, run

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params
    result = run(case, params=params, nSteps=40, device=str(device), precision=scalar_t.__name__,
                 cudaGraph=True, plot=False, store=False, video=False, show=False, progress=False, quiet=True)
    if result.diverged or result.nSteps != 40 or result.ctx.spec.nx != 128:
        raise RuntimeError("The registered obstaclePair run did not reach its configured measurement step")
    state = result.state.state
    positions = state.positions - state.positions.new_tensor((0, RADIUS + 3*2/128))
    near = (positions.abs().amax(dim=1) - RADIUS).abs() < DX
    rows = (near & (state.kinds == 0)).nonzero().flatten()
    if not rows.numel():
        raise RuntimeError("No registered fluid particles near the box")
    rows = rows[::ceil(rows.numel() / 192)]
    return [("registered_box", (*position, *velocity)) for position, velocity in
            zip(positions[rows].tolist(), state.velocities[rows].tolist(), strict=True)]


def wall_probes(contour, selected, *, box):
    area = sum(a[0]*b[1] - a[1]*b[0] for a, b in zip(contour, contour[1:] + contour[:1]))
    side = 1 if area > 0 else -1
    probes = []
    distances = (-1, -0.5, -0.125, 0, 0.125, 0.225, 0.245, 0.25, 0.255, 0.275, 0.5, 1)
    fractions = (0.15, 0.37, 0.61, 0.83) if box else (0.23, 0.71)
    for label, i in selected:
        a, b = contour[i], contour[(i + 1) % len(contour)]
        ex, ey = b[0] - a[0], b[1] - a[1]
        length = hypot(ex, ey)
        nx, ny = side * ey / length, -side * ex / length
        for fraction in fractions:
            for distance in distances:
                # Alternate approach and recession on the same geometry.
                vx, vy = (-nx, -ny) if fraction < 0.75 else (nx, ny)
                qx = a[0] + fraction*ex + distance*DX*nx
                qy = a[1] + fraction*ey + distance*DX*ny
                probes.append((label, (qx, qy, vx, vy)))
    return probes


def maple_literal(value):
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(map(maple_literal, value)) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(Fraction(value))


def exact_reference(maple, contour, inputs, output):
    args = (contour, [row[:2] for row in inputs], [row[2:] for row in inputs], DX)
    source = ('read "maple/64_polygon_wall_contact.mpl":\nreportPolygonContacts('
              + ",".join(map(maple_literal, args)) + "):\nquit:\n")
    result = subprocess.run([maple, "-q"], cwd=ROOT, input=source, text=True,
                            capture_output=True, check=True, timeout=900)
    (output / "maple-input.mpl").write_text(source)
    (output / "maple.log").write_text(result.stdout + result.stderr)
    if "Error" in result.stdout or result.stderr:
        raise RuntimeError(f"Maple reference failed in {output / 'maple.log'}")
    rows = {}
    for line in result.stdout.splitlines():
        if line.startswith("CONTACT "):
            _, row, gap, nx, ny, unique, active, dvx, dvy = line.split()
            rows[int(row)] = Reference(float(gap), float(nx), float(ny), unique == "1",
                                       active == "1", float(dvx), float(dvy))
    if set(rows) != set(range(len(inputs))):
        raise RuntimeError(f"Incomplete Maple reference in {output / 'maple.log'}")
    return [rows[i] for i in range(len(inputs))]


def bake_grid(contour, divisor, device, repeats, *, padding_dx=2):
    spacing = DX / divisor
    axes = list(zip(*contour))
    # Offset both grid axes from the box edges to test interpolation off-node.
    padding = padding_dx * DX
    origin = tuple(min(axis) - padding - phase*spacing for axis, phase in zip(axes, (0.375, 0.625)))
    shape = tuple(ceil((max(axis) + padding - low)/spacing) + 3 for axis, low in zip(axes, origin))
    field = wp.empty(shape, dtype=scalar_t, device=device)
    anchors = vec2(*origin)
    command = wp.launch(bake, dim=shape, inputs=[wp.array(contour, dtype=vec2, device=device),
                        anchors, scalar_t(spacing)], outputs=[field], device=device, record_cmd=True)
    command.launch()
    wp.synchronize_device(device)
    start, end = wp.Event(device, enable_timing=True), wp.Event(device, enable_timing=True)
    timings = []
    for _ in range(repeats):
        wp.record_event(start)
        command.launch()
        wp.record_event(end)
        wp.synchronize_device(device)
        timings.append(wp.get_event_elapsed_time(start, end))
    return field, anchors, spacing, median(timings)


def accuracy(labels, inputs, reference, measured, destination):
    detail = []
    for label, row, ref, actual in zip(labels, inputs, reference, measured, strict=True):
        if not all(map(isfinite, actual)):
            raise RuntimeError(f"Invalid grid query at {label} {row}")
        gap, nx, ny, dvx, dvy = actual
        zero = nx == 0 and ny == 0
        angle = None
        if ref.unique and not zero:
            angle = degrees(atan2(abs(ref.nx*ny - ref.ny*nx), ref.nx*nx + ref.ny*ny))
        impulse_error = hypot(dvx - ref.dvx, dvy - ref.dvy) if ref.unique else None
        flip = (gap < DX/4) != ref.active
        detail.append(dict(region=label, x=row[0], y=row[1], vx=row[2], vy=row[3], gap=gap,
                           exact_gap=ref.gap, gap_error_dx=abs(gap - ref.gap)/DX, unique=ref.unique,
                           nx=nx, ny=ny, exact_nx=ref.nx, exact_ny=ref.ny, zero_normal=zero,
                           angle_deg=angle, dvx=dvx, dvy=dvy, exact_dvx=ref.dvx, exact_dvy=ref.dvy,
                           impulse_error=impulse_error, exact_impulse=hypot(ref.dvx, ref.dvy), cutoff_flip=flip,
                           cutoff_margin_dx=abs(ref.gap - DX/4)/DX if flip else 0.0))
    with (destination / "accuracy.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=detail[0])
        writer.writeheader()
        writer.writerows(detail)

    def summarize(rows):
        return dict(probes=len(rows), unique_normals=sum(r["unique"] for r in rows),
                    zero_normals=sum(r["zero_normal"] for r in rows),
                    zero_normals_at_unique_contact=sum(r["zero_normal"] and r["unique"] for r in rows),
                    max_gap_error_dx=max(r["gap_error_dx"] for r in rows),
                    max_angle_deg=max((r["angle_deg"] for r in rows if r["angle_deg"] is not None), default=None),
                    opposed_normals=sum(r["angle_deg"] is not None and r["angle_deg"] >= 90 for r in rows),
                    max_impulse_error=max((r["impulse_error"] for r in rows if r["impulse_error"] is not None), default=None),
                    peak_exact_impulse=max(r["exact_impulse"] for r in rows),
                    cutoff_flips=sum(r["cutoff_flip"] for r in rows),
                    max_cutoff_flip_margin_dx=max(r["cutoff_margin_dx"] for r in rows))

    return {region: summarize([r for r in detail if r["region"] == region or region == "all"])
            for region in ("all", *sorted(set(labels)))}


def run_shape(name, args, device):
    box = name == "box"
    contour, explicit, selected = box_controls() if box else naca_controls()
    contour = [tuple(map(represented, point)) for point in contour]
    if box:
        explicit.extend(registered_box_probes(device))
    labels, probes = zip(*(explicit + wall_probes(contour, selected, box=box)), strict=True)
    inputs = [tuple(map(represented, row)) for row in probes]
    directory = args.output / scalar_t.__name__ / name
    directory.mkdir(parents=True, exist_ok=True)
    reference = exact_reference(args.maple, contour, inputs, directory)
    queries = wp.array(inputs, dtype=scalar_t, device=device)
    measured = wp.empty((len(inputs), 5), dtype=scalar_t, device=device)
    repeats = ceil(max(args.batches) / len(inputs))
    batches = wp.array((inputs * repeats)[:max(args.batches)], dtype=scalar_t, device=device)

    for divisor in args.divisors:
        destination = directory / f"dx-over-{divisor}"
        destination.mkdir(exist_ok=True)
        field, origin, spacing, bake_ms = bake_grid(contour, divisor, device, args.repeats)
        grid_inputs = (field, origin, scalar_t(spacing), scalar_t(DX))
        wp.launch(query_wall, len(inputs), inputs=(queries, *grid_inputs), outputs=(measured,), device=device)
        summary = accuracy(labels, inputs, reference, measured.numpy().tolist(), destination)
        data = dict(geometry=name, precision=scalar_t.__name__, spacing_dx=spacing/DX, edges=len(contour),
                    grid_shape=field.shape, grid_bytes=field.size * wp.types.type_size_in_bytes(scalar_t),
                    bake_cuda_ms=bake_ms, accuracy=summary)
        (destination / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
        print(json.dumps(data), flush=True)
        time_evaluations(batches, device, args.batches, args.repeats, destination,
                         [("wall_sdf", query_wall, 5)], extra_inputs=grid_inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--maple", default=os.environ.get("MAPLE_BIN") or which("maple"))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "step13-sdf-grid")
    parser.add_argument("--shapes", nargs="+", choices=("box", "naca2412"), default=("box", "naca2412"))
    parser.add_argument("--divisors", nargs="+", type=int, default=(2, 4, 8))
    parser.add_argument("--batches", nargs="+", type=int, default=(4096, 65536, 1048576))
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.maple is None:
        parser.error("set --maple or MAPLE_BIN for the independent reference")
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("the SDF sweep measures CUDA query and bake times")
    if scalar_t not in (wp.float32, wp.float64):
        parser.error("use Core FP32 or FP64 for the sweep")
    for name in args.shapes:
        run_shape(name, args, device)


if __name__ == "__main__":
    main()
