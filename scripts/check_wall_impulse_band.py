"""Measure sampled-wall impulses and containment in the registered obstaclePair case."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch
from warpSPH.cases import importCase
from warpSPH.cases.common.weaklyCompressible import shapeArgs, shapeSdf
from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from warpSPH.runner import RunConfiguration, run
from warpSPHCore import OperationDirection, OperationProperties, SupportScheme
from warpSPHCore.wp_type_config import scalar_t


def measure(variant, steps, device, mode, trace_shift):
    from warpSPH.modules.shifting.transport import shiftTransport
    from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs

    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    history, corrections, sdfs = [], [], []
    crossings = {}
    before_shift = None
    stages = []

    def trace(frame, event, values):
        nonlocal before_shift
        if event != "return" or values is None:
            return
        if frame.f_code is _deltaSPH_rhs.__code__:
            args = frame.f_locals
            stages.append((args["currentState"], args["adjacency"], args["dvdt_pressure"],
                           args["dvdt_diss"], args["dvdt_forcing"]))
        elif frame.f_code is shiftTransport.__code__:
            before_shift = frame.f_locals["self"].state.positions.detach().clone()

    def acceleration_at_crossing(ctx, rows, normals):
        scheme, config = ctx.schemeConfig, ctx.config
        properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                         operationMode=OperationDirection.BoundaryToFluid)
        result = []
        for state, adjacency, pressure, viscosity, forcing in stages:
            wall = computePressureSurfaceAwareWarp(
                state, properties, config.domain, pressureTerm=scheme.pressureForceTerm,
                queryPressures=state.pressures, querySurfaceMask=state.surfaceIndicators,
                adjacency=adjacency,
            )
            result.append(dict(pressure=(pressure[rows] * normals).sum(1).tolist(),
                               sampled_wall_pressure=(wall[rows] * normals).sum(1).tolist(),
                               viscosity=(viscosity[rows] * normals).sum(1).tolist(),
                               forcing=(forcing[rows] * normals).sum(1).tolist(),
                               density=state.densities[rows].tolist()))
        return result

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        if mode == "off":
            ctx.schemeConfig.mdbcNoPenShiftMode = "off"

    def observe(ctx, system, step):
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        if not sdfs:
            sdfs.extend(shapeSdf(kind, args=shapeArgs(kind, radius), offset=centre)
                        for kind, radius, centre in obstacleGeometry(ctx))
        assert ctx.schemeConfig.mdbcNoPenShiftMode == mode
        state = system.state
        dx = ctx.spec.L / ctx.spec.nx
        _, fluid, diagnostic = system.stepDiagnostics.raw
        # This mode updates velocity only. Recover the input velocity from the
        # sampled wall correction to the rounding of the accepted velocity.
        before = state.velocities
        if diagnostic is not None:
            impulse, active = diagnostic
            before = before - impulse
            corrections.append(torch.stack((active.any(dim=1).sum(), impulse.norm(dim=1).max())))
        summaries = []
        with torch.enable_grad():
            for body, sdf in enumerate(sdfs):
                gap, normal = sdf(state.positions)
                near = fluid & (gap < dx / 4)
                inside = fluid & (gap < 0)
                inward = -(normal * before).sum(dim=1)
                summaries.append(torch.stack((
                    gap.masked_fill(~fluid, torch.inf).min() / dx,
                    near.sum(),
                    inward.clamp_min(0).masked_fill(~near, 0).max(),
                    inside.sum(),
                )))
                if trace_shift and body not in crossings and bool(inside.any()):
                    rows = inside.nonzero().flatten()
                    prior_gap, _ = sdf(before_shift[rows])
                    crossings[body] = dict(
                        step=len(history) + 1, rows=rows.tolist(),
                        gaps_before_shift_over_dx=(prior_gap / dx).tolist(),
                        gaps_after_shift_over_dx=(gap[rows] / dx).tolist(),
                        positions_before_shift=before_shift[rows].tolist(),
                        positions_after_shift=state.positions[rows].tolist(),
                        velocities_before_impulse=before[rows].tolist(),
                        outward_acceleration_by_stage=acceleration_at_crossing(ctx, rows, normal[rows]),
                    )
        history.append(torch.stack(summaries))
        stages.clear()

    previous = sys.getprofile()
    if trace_shift:
        sys.setprofile(trace)
    try:
        result = run(replace(case, initialConditions=initialize, postStep=observe),
                     params=params, nSteps=steps, device=device,
                     precision=scalar_t.__name__, cudaGraph=False, plot=False, store=False,
                     video=False, show=False, progress=False, quiet=True)
    finally:
        if trace_shift:
            sys.setprofile(previous)
    if result.diverged or len(history) != steps or result.ctx.spec.nx != 128:
        raise RuntimeError("Expected a complete run at obstaclePair's configured resolution")
    bodies = []
    for readings in torch.stack(history).cpu().transpose(0, 1):
        gap, near, inward, inside = readings.unbind(1)
        inside_steps = (inside > 0).nonzero().flatten()
        bodies.append(dict(min_gap_over_dx=float(gap.min()), min_gap_step=int(gap.argmin()) + 1,
                           steps_in_impulse_band=int((near > 0).sum()),
                           steps_approaching_in_band=int((inward > 0).sum()),
                           max_approach_speed=float(inward.max()), steps_inside=len(inside_steps),
                           first_step_inside=int(inside_steps[0]) + 1 if len(inside_steps) else None,
                           max_rows_inside=int(inside.max())))
    applied = dict(steps_with_correction=0, corrected_row_steps=0, max_velocity_correction=0.0)
    if corrections:
        count, magnitude = torch.stack(corrections).cpu().unbind(1)
        applied = dict(steps_with_correction=int((count > 0).sum()), corrected_row_steps=int(count.sum()),
                       max_velocity_correction=float(magnitude.max()))
    return dict(variant=variant, mode=mode, nx=result.ctx.spec.nx, steps=steps,
                time=float(result.state.t), **applied, bodies=bodies, first_crossings=crossings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("default", "circleBox"), default="circleBox")
    parser.add_argument("--mode", choices=("impulse", "off"), default="impulse")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trace-shift", action="store_true",
                        help="Compare gaps immediately before and after shifting at the first crossing")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "results" / "step13-normal-shift")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    report = json.dumps(measure(args.variant, args.steps, args.device, args.mode, args.trace_shift),
                        indent=2) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"impulse-band-{args.variant}-{args.mode}-{args.steps}-{scalar_t.__name__}.json"
    (args.output / name).write_text(report)
    print(report, end="")
