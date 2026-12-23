"""Export the registered bowShock initial wall loads and incident fields for Maple."""

import argparse
import json
from pathlib import Path

from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def export(precision, destination):
    runtime = bootstrap(precision=precision)
    import torch
    import warp as wp
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.rigidBody import BodyLoadChannel
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(runtime.device), precision=precision,
                                           supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(ctx)
    _, _, gas, boundary, loads = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
    if boundary.status.any() or gas.velocities.any() or gas.bodyVelocities[0].any():
        raise ValueError("Expected the registered resting gas and stationary outer box")
    edges = wp.to_torch(boundary.groups["polygons"].world_points)
    centre = wp.to_torch(boundary.groups["discs"].world_points)[0, 0]
    radius = wp.to_torch(boundary.groups["discs"].radii)[0]
    # Export a wider band than the support. Maple clips on the exact stored
    # coordinates, independently of the solver's adjacency and live-hit test.
    lower, upper = edges[:, 0].amin(dim=0), edges[:, 0].amax(dim=0)
    x = gas.positions
    box = torch.minimum(x - lower, upper - x).amin(dim=1)
    disc = torch.linalg.vector_norm(x - centre, dim=1) - radius
    nearby = torch.minimum(box, disc) < 2 * gas.supports
    columns = (x[:, 0], x[:, 1], gas.supports, gas.masses, gas.densities, gas.pressures)
    rows = zip(*(column[nearby].tolist() for column in columns), strict=True)
    pressure = loads.elements[BodyLoadChannel.pressure]
    observed = torch.cat((pressure["polygons"], pressure["discs"]))
    print(runtime, "gas", len(x), "export", int(nearby.sum()), "body reactions", observed.tolist())
    destination.write_text(json.dumps([
        case.name, precision, len(x),
        [[list(map(exact, point)) for point in edge] for edge in edges.tolist()],
        list(map(exact, [*centre.tolist(), radius.item(), gas.bodyVelocities[1, 0].item()])),
        [list(map(exact, row)) for row in rows],
        [list(map(exact, row)) for row in observed.tolist()],
    ]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=["float32", "float64"])
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.precision, args.destination)
