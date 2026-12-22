"""Save the fourth registered reflected shock midpoint for the Maple 105 check."""

import argparse
import json
from pathlib import Path

from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def export(device, precision, destination):
    bootstrap(precision=precision)
    import warp as wp
    from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase as case
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=device, precision=precision, supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(ctx)
    for _ in range(4):
        step = ctx.integrator.function(state=system, f=ctx.stepFunction, dt=ctx.config.dt,
                                       config=ctx.config, schemeConfig=ctx.schemeConfig)
        if not step.step_status.successful:
            raise ValueError("Unsuccessful midpoint step")
        system = step.state
        ctx.config.dt = case.timestep(ctx, system)
    stage = step.stages[-1]
    _, gas, boundary, _ = stage.aux
    if boundary.status.item():
        raise ValueError("Invalid reflected midpoint")
    intervals = wp.to_torch(boundary.groups["intervals"].world_points)[:, :, 0].tolist()
    columns = (gas.positions[:, 0], gas.supports, gas.masses, gas.velocities[:, 0],
               gas.densities, stage.update.drhodt)
    rows = zip(*(column.tolist() for column in columns), strict=True)
    destination.write_text(json.dumps([case.name, precision, [list(map(exact, edge)) for edge in intervals],
                                       [list(map(exact, row)) for row in rows]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--precision", choices=["float32", "float64"], required=True)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.device, args.precision, args.destination)
