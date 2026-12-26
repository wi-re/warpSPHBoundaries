"""Export the registered bowShock initial wall loads and incident fields for Maple.

The incident rows store x, y, support, mass, density, pressure and fitted area.
The final JSON entry is the total gas mechanical power supplied by the walls.
All physical scalars are encoded as the exact ratios of stored values.
"""

import argparse
from pathlib import Path
import sys

from export_crk_planar_rows import write_capture
from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def export(precision, destination, device=None):
    runtime = bootstrap(precision=precision)
    import torch
    import warp as wp
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.modules.compressibleWall.crkTraction import evaluateWallTraction
    from warpSPH.modules.crk import computeCRKAccel
    from warpSPH.rigidBody import BodyLoadChannel
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=device or str(runtime.device), precision=precision,
                                           supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(ctx)
    fitted_areas, wall_powers = [], []

    # Read the gas operator's actual fitted areas independently of the wall
    # call. Keep the same untouched RHS evaluation for the physical loads.
    def observe(frame, event, result):
        if event != "return" or result is None:
            return
        if frame.f_code is computeCRKAccel.__code__:
            fitted_areas.append(frame.f_locals["stage"].volumes)
        elif frame.f_code is evaluateWallTraction.__code__:
            wall_powers.append(result[2])

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        _, _, gas, boundary, loads = ctx.stepFunction(system, ctx.config.dt, ctx.config, ctx.schemeConfig)
    finally:
        sys.setprofile(previous)
    if len(fitted_areas) != 1 or len(wall_powers) != 1:
        raise ValueError("Expected one gas acceleration and one wall traction evaluation")
    if boundary.status.any() or gas.velocities.any() or gas.bodyVelocities[0].any():
        raise ValueError("Expected the registered resting gas and stationary outer box")
    areas = fitted_areas[0]
    mechanical_power = torch.dot(gas.masses.double(), wall_powers[0].double()).item()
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
    columns = (x[:, 0], x[:, 1], gas.supports, gas.masses, gas.densities, gas.pressures, areas)
    rows = zip(*(column[nearby].tolist() for column in columns), strict=True)
    pressure = loads.elements[BodyLoadChannel.pressure]
    observed = torch.cat((pressure["polygons"], pressure["discs"]))
    print(runtime, "gas", len(x), "export", int(nearby.sum()), "element reactions", observed.tolist(),
          "mechanical power", mechanical_power)
    write_capture(destination, [
        case.name, precision, len(x),
        [[list(map(exact, point)) for point in edge] for edge in edges.tolist()],
        list(map(exact, [*centre.tolist(), radius.item(), gas.bodyVelocities[1, 0].item()])),
        [list(map(exact, row)) for row in rows],
        [list(map(exact, row)) for row in observed.tolist()],
        exact(mechanical_power),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("precision", choices=["float32", "float64"])
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device")
    args = parser.parse_args()
    export(args.precision, args.destination, args.device)
