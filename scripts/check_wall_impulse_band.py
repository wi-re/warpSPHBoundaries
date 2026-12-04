"""Locate near-wall, approaching fluid on the stock sampled obstaclePair cases."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from warpSPH.cases import importCase
from warpSPH.cases.common.weaklyCompressible import shapeArgs, shapeSdf
from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
from warpSPH.runner import RunConfiguration, run
from warpSPHCore.wp_type_config import scalar_t


def measure(variant, steps, device):
    case = importCase("obstaclePair")
    params = RunConfiguration(case=case.name, variant=variant).resolve(case).params
    history, sdfs = [], []

    def observe(ctx, system, step):
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        if not sdfs:
            sdfs.extend(shapeSdf(kind, args=shapeArgs(kind, radius), offset=centre)
                        for kind, radius, centre in obstacleGeometry(ctx))
        assert ctx.schemeConfig.mdbcNoPenShiftMode == "impulse"
        state = system.state
        dx = ctx.spec.L / ctx.spec.nx
        _, fluid, (impulse, active) = system.stepDiagnostics.raw
        # This mode updates velocity only. Recover the input velocity from the
        # sampled wall correction to the rounding of the accepted velocity.
        before = torch.where(active, state.velocities - impulse, state.velocities)
        summaries = []
        with torch.enable_grad():
            for sdf in sdfs:
                gap, normal = sdf(state.positions)
                near = fluid & (gap < dx / 4)
                inward = -(normal * before).sum(dim=1)
                summaries.append(torch.stack((
                    gap.masked_fill(~fluid, torch.inf).min() / dx,
                    near.sum(),
                    inward.clamp_min(0).masked_fill(~near, 0).max(),
                    (fluid & (gap < 0)).sum(),
                )))
        history.append(torch.stack(summaries))

    result = run(replace(case, postStep=observe), params=params, nSteps=steps, device=device,
                 precision=scalar_t.__name__, cudaGraph=False, plot=False, store=False,
                 video=False, show=False, progress=False, quiet=True)
    if result.diverged or len(history) != steps or result.ctx.spec.nx != 128:
        raise RuntimeError("Expected a complete run at obstaclePair's configured resolution")
    bodies = []
    for readings in torch.stack(history).cpu().transpose(0, 1):
        gap, near, inward, inside = readings.unbind(1)
        bodies.append(dict(min_gap_over_dx=float(gap.min()), min_gap_step=int(gap.argmin()) + 1,
                           steps_in_impulse_band=int((near > 0).sum()),
                           steps_approaching_in_band=int((inward > 0).sum()),
                           max_approach_speed=float(inward.max()), steps_inside=int((inside > 0).sum())))
    return dict(variant=variant, nx=result.ctx.spec.nx, steps=steps, bodies=bodies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("default", "circleBox"), default="circleBox")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "results" / "step13-normal-shift")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    report = json.dumps(measure(args.variant, args.steps, args.device), indent=2) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"impulse-band-{args.variant}-{scalar_t.__name__}.json").write_text(report)
    print(report, end="")
