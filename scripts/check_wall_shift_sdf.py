"""Compare the box's exterior SDF projection with Maple on registered shifts."""

import argparse
import csv
from dataclasses import replace
import json
from math import hypot, isfinite
import os
from pathlib import Path
from shutil import which
import subprocess
import sys

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from check_wall_sdf import DX, ROOT, bake_grid, box_controls, maple_literal, query_wall


def registered_shifts(device, steps):
    from warpSPH.cases import importCase
    from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
    from warpSPH.modules.shifting.transport import shiftTransport
    from warpSPH.runner import RunConfiguration, run

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant="circleBox").resolve(case).params
    completed = 0
    raw = captured = None

    def trace(frame, event, result):
        nonlocal raw
        if (event == "return" and frame.f_code is shiftTransport.__code__
                and completed == steps - 1 and result is not None):
            raw = frame.f_locals["self"].state.positions.clone(), result[0].clone()

    def post_step(ctx, system, step):
        nonlocal completed, captured
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        completed += 1
        if completed != steps:
            return
        positions, shift = raw
        _, radius, center = obstacleGeometry(ctx)[1]
        local = positions - positions.new_tensor(center)
        state = system.state
        near = (local.abs() <= radius + state.supports[:, None]).all(dim=1)
        rows = (near & (state.kinds == 0) & (shift != 0).any(dim=1)).nonzero().flatten()
        captured = local[rows].tolist(), state.supports[rows].tolist(), shift[rows].tolist()

    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        result = run(replace(case, postStep=post_step), params=params, nSteps=steps,
                     device=str(device), precision=scalar_t.__name__, cudaGraph=False,
                     plot=False, store=False, video=False, show=False, progress=False, quiet=True)
    finally:
        sys.setprofile(previous)
    if result.diverged or completed != steps or result.ctx.spec.nx != 128 or not captured or not captured[0]:
        raise RuntimeError("The registered case produced no usable unshifted box probes")
    return captured


def maple_shifts(maple, contour, positions, supports, shifts, output):
    edges = list(zip(contour, contour[1:] + contour[:1], strict=True))
    group = [edges, [0]*len(edges), [0]*len(edges)]
    # Positions are already in the static box chart, away from its periodic images.
    args = ",".join(map(maple_literal, (positions, supports, shifts, [group], [2, 2], [False, False])))
    source = f'read "maple/65_element_wall_shift.mpl":\nreportWallShifts({args}):\nquit:\n'
    process = subprocess.run([maple, "-q"], input=source, cwd=ROOT, text=True,
                             capture_output=True, timeout=180, check=True)
    (output / "maple-input.mpl").write_text(source)
    (output / "maple.log").write_text(process.stdout + process.stderr)
    rows = {}
    for line in process.stdout.splitlines():
        if line.startswith("SHIFT "):
            _, i, x, y, gap, active = line.split()
            rows[int(i)] = (float(x), float(y), float(gap), int(active) != 0)
    if process.stderr or "Error" in process.stdout or set(rows) != set(range(len(shifts))):
        raise RuntimeError("Incomplete Maple projection reference")
    return [rows[i] for i in range(len(shifts))]


def compare_grid(contour, positions, supports, shifts, reference, divisor, device, output):
    queries = wp.array([(*position, 0, 0) for position in positions], dtype=scalar_t, device=device)
    measured = wp.empty((len(positions), 5), dtype=scalar_t, device=device)
    field, origin, spacing, _ = bake_grid(contour, divisor, device, 3, padding_dx=5)
    wp.launch(query_wall, len(positions), inputs=[queries, field, origin, scalar_t(spacing), scalar_t(DX)],
              outputs=[measured], device=device)
    rows = []
    for position, support, shift, expected, sample in zip(positions, supports, shifts, reference,
                                                         measured.numpy().tolist(), strict=True):
        sx, sy = shift
        ex, ey, gap, active = expected
        grid_gap, nx, ny = sample[:3]
        if not all(map(isfinite, sample)):
            raise RuntimeError("The SDF does not cover a registered query")
        grid_active = 0 < grid_gap <= support
        inward = min(0, sx*nx + sy*ny) if grid_active else 0
        gx, gy = sx - inward*nx, sy - inward*ny
        rows.append(dict(x=position[0], y=position[1], support=support, sx=sx, sy=sy,
                         exact_x=ex, exact_y=ey, exact_gap=gap, exact_active=active,
                         grid_x=gx, grid_y=gy, grid_gap=grid_gap, grid_active=grid_active,
                         projected=hypot(sx - ex, sy - ey), error=hypot(gx - ex, gy - ey)))
    with (output / f"dx-over-{divisor}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    peak = max(row["projected"] for row in rows)
    if peak == 0 or any(row["exact_gap"] <= 0 for row in rows if row["exact_active"]):
        raise RuntimeError("The registered sample lacks resolved exterior shift removal")
    return dict(divisor=divisor, rows=len(rows), exact_contacts=sum(r["exact_active"] for r in rows),
                peak_removed_shift=peak, max_error=max(r["error"] for r in rows),
                relative_to_peak_removal=max(r["error"] for r in rows)/peak,
                support_decision_changes=sum(r["grid_active"] != r["exact_active"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--maple", default=os.environ.get("MAPLE_BIN") or which("maple"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "step13-normal-shift" / "sdf")
    args = parser.parse_args()
    if args.maple is None:
        parser.error("set --maple or MAPLE_BIN for the independent reference")
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("the grid comparison requires a CUDA device")
    output = args.output / scalar_t.__name__
    output.mkdir(parents=True, exist_ok=True)
    contour, *_ = box_controls()
    samples = registered_shifts(device, args.steps)
    reference = maple_shifts(args.maple, contour, *samples, output)
    summary = []
    for divisor in (8, 16, 32, 64):
        summary.append(compare_grid(contour, *samples, reference, divisor, device, output))
    text = json.dumps(summary, indent=2) + "\n"
    (output / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
