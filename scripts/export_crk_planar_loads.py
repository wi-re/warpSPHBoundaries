"""Export the registered bowShock initial wall loads and incident fields for Maple.

The incident rows store x, y, support, mass, density, pressure and fitted area.
The final JSON entry is the total gas mechanical power supplied by the walls.
All physical scalars are encoded as the exact ratios of stored values.
"""

import argparse
import math
from pathlib import Path
import sys

from export_crk_planar_rows import write_capture
from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def export(precision, destination, device=None, replays=0):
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
    fitted_areas, wall_powers, frozen = [], [], {}

    # Read the gas operator's actual fitted areas independently of the wall
    # call. Keep the same untouched RHS evaluation for the physical loads.
    def observe(frame, event, result):
        if event != "return" or result is None:
            return
        if frame.f_code is computeCRKAccel.__code__:
            fitted_areas.append(frame.f_locals["stage"].volumes)
        elif frame.f_code is evaluateWallTraction.__code__:
            wall_powers.append(result[2])
            if replays:
                frozen.update({name: frame.f_locals[name] for name in (
                    "system", "config", "scheme", "continuation", "unitForce", "density", "volumes")})
                frozen["initial"] = result[0]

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
    if replays:
        # The registered vertical sides receive all the horizontal force
        # in their support bands, including at the box corners. Bound the
        # disc strip away from them before attributing that component.
        if min(centre[0] - lower[0], upper[0] - centre[0]) <= radius + 2 * gas.supports.max():
            raise ValueError("Disc and vertical wall support bands may overlap")
        initial = frozen.pop("initial")
        for side in (1, 3):
            active = (x[:, 0] - edges[side, 0, 0]).abs() < gas.supports
            torque = gas.positions[active, 1] * (gas.masses[active] * initial[active, 0])
            print("vertical element", side + 1, "summed row moments", math.fsum(torque.tolist()),
                  "sum of magnitudes", math.fsum(torque.abs().tolist()))
        for i in range(replays):
            rates, _, _, _, repeated = evaluateWallTraction(**frozen)
            if not torch.equal(rates, initial) or boundary.status.any():
                raise ValueError("Frozen traction replay changed particle forces or reported an error")
            moments = repeated.elements[BodyLoadChannel.pressure]["polygons"][:, 2]
            print("replay", i, "vertical moments", moments[1].item(), moments[3].item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("precision", choices=["float32", "float64"])
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--replays", type=int, default=0, help="Repeat the frozen traction to audit reduction order")
    args = parser.parse_args()
    export(args.precision, args.destination, args.device, args.replays)
