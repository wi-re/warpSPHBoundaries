"""Export exact stored inputs and measured forces from the first bowShock CRKSPH stage.

The JSON list is [case, precision, kernel, particle_count, edges, disc,
particles, probes]. Geometry matches export_crk_planar_loads.py. Each particle
row is [id, x, y, H, m, V, P, A, Bx, By, dAx, dAy, dBx/dx, dBy/dx, dBx/dy,
dBy/dy, rho]. Each probe is [label, id, gas_x, gas_y, wall_x, wall_y, total_x,
total_y, pressure_x, pressure_y, viscosity_x, viscosity_y]. Forces are in
the case's physical units on the gas. Gas measures the live combined
operator. The last four entries are sums of its separate pair outputs.
The top and bottom bands each probe the first 16 layers of a central column.
IDs are zero-based gas array rows. Scalars besides IDs and particle_count
are numerator-denominator pairs for the original floating-point values.

The optional --volumes JSON shares the first six entries and ends with one
[x, y, V, m, rho] row per gas particle in the original array order.
The optional --disc-band JSON shares the header and the strip particle row
format. It includes gas from R through R + 4 H_max about the disc centre.
"""

import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


FLAT_LAYERS = 16


def observe_initial_stage(ctx, system):
    from warpSPH.modules.compressibleWall.crkTraction import evaluateSurfaceTraction
    from warpSPH.modules.crk import computeCRKAccel
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    _requireElementBodies(ctx, system)
    _requireElementTerms(ctx, system)
    config = dict(config=ctx.config, schemeConfig=ctx.schemeConfig)
    dt = ctx.config.dt
    weights = tuple(map(float, ctx.integrator.function.butcherTableau.b))
    initializeSystem(system, dt, stageWeights=weights, **config)
    stage = system.initializeNewState(**config)
    stage.t = system.t
    recorded = {}

    # The RHS returns the updated gas and wall loads, while the fit is scoped to
    # the acceleration call. Observe its arguments and returns without replacing
    # the solver functions or rerunning either force operator.
    def observe(frame, event, value):
        if event != "return" or value is None:
            return
        if frame.f_code is computeCRKAccel.__code__:
            recorded["fit"] = frame.f_locals["stage"]
            recorded["gas"], pressure, viscosity = value
            if frame.f_locals["retainPairs"]:
                recorded["pairs"] = (pressure, viscosity)
            else:
                recorded["gas_inputs"] = copy(frame.f_locals["state"])
        elif frame.f_code is evaluateSurfaceTraction.__code__:
            recorded["wall"] = value[0]

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        update, (adjacency, gas, boundary, _) = evaluate_stage(
            0, system, stage, dt, ctx.stepFunction, stageIndex=0, **config)
    finally:
        sys.setprofile(previous)
    if boundary.status.any() or gas.kinds.any() or gas.velocities.any():
        raise ValueError("Expected an admitted first stage containing only gas at rest")
    if gas.bodyVelocities[0].any():
        raise ValueError("Expected a stationary outer box")
    fit = recorded["fit"]
    if fit.viscosityParams.meanVolumeWeights:
        raise ValueError("Expected the registered gas pair law with product volumes")
    if not (update.dvdt == recorded["gas"] + recorded["wall"]).all():
        raise ValueError("The stage acceleration differs from the observed gas and wall sum")
    pairs = recorded.get("pairs")
    if pairs is None:
        # Replay only to expose pair viscosity when the integrator recomputes
        # work directly. Keep the production gas acceleration in the export.
        replayed, pressure, viscosity = computeCRKAccel(
            recorded["gas_inputs"], ctx.config, ctx.schemeConfig, adjacency, replace(fit), retainPairs=True)
        pairs = pressure, viscosity
        difference = (replayed - recorded["gas"]).abs().max().item()
        print(f"Retained-pair replay maximum gas acceleration difference: {difference:.9g}")
    print(f"Maximum pair viscosity acceleration: {pairs[1][:adjacency.numEdges].abs().max().item():.9g}")
    return gas, boundary, fit, (recorded["gas"], recorded["wall"], update.dvdt), adjacency, pairs


def select_probes(positions, lower, nx, dx):
    import torch

    # The uppermost lattice point must be strictly below the wall. Use the
    # live lattice instead of inferring its last row from a rounded aspect ratio.
    top = round(float((positions[:, 1].max() - lower[1]) / dx) - 0.5)
    mid = (top + 1) // 2
    sites = {
        **{f"bottom-{d}": (nx // 2, d) for d in range(FLAT_LAYERS)},
        **{f"top-{d}": (nx // 2, top - d) for d in range(FLAT_LAYERS)},
        "side": (0, mid),
        "corner": (0, 0),
        "bulk": (nx // 2, mid),
    }
    for ix, iy in ((61, 93), (50, 77), (59, 84), (60, 98), (61, 94),
                   (62, 93), (63, 96), (64, 97)):
        sites[f"disc-{ix}-{iy}"] = (ix, iy)
    indices = []
    for label, site in sites.items():
        target = lower + (positions.new_tensor(site) + 0.5) * dx
        squared_distance = (positions - target).square().sum(dim=1)
        nearest = int(torch.argmin(squared_distance))
        if squared_distance[nearest] > (0.01 * dx) ** 2:
            raise ValueError(f"No registered lattice row for {label} at {site}")
        indices.append(nearest)
    return list(sites), indices


def write_capture(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as output:
        json.dump(contents, output, separators=(",", ":"))
        output.write("\n")


def exact_particle_rows(fields, indices):
    return [[index, *map(exact, values)] for index, values in
            zip(indices.tolist(), fields[indices].tolist(), strict=True)]


def export(precision, destination, device, volumes_destination=None, disc_band_destination=None):
    bootstrap(precision=precision)
    import torch
    import warp as wp
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=device, precision=precision,
                                           supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(ctx)
    gas, boundary, fit, accelerations, adjacency, pairs = observe_initial_stage(ctx, system)
    edges = wp.to_torch(boundary.groups["polygons"].world_points)
    centre = wp.to_torch(boundary.groups["discs"].world_points)[0, 0]
    radius = wp.to_torch(boundary.groups["discs"].radii)[0]
    lower = edges[:, 0].amin(dim=0)
    labels, indices = select_probes(gas.positions, lower, ctx.spec.nx, ctx.config.dx)
    device = gas.positions.device
    probe_rows = torch.tensor(indices, dtype=torch.long, device=device)
    starts = adjacency.edgeOffsets[probe_rows].tolist()
    counts = adjacency.numNeighbors[probe_rows].tolist()
    pair_accelerations = [
        torch.stack([terms[start:start + count].sum(dim=0)
                     for start, count in zip(starts, counts, strict=True)])
        for terms in pairs
    ]
    live_accelerations = [value[probe_rows] for value in accelerations]
    recorded_accelerations = torch.cat(live_accelerations + pair_accelerations, dim=1)
    recorded_forces = recorded_accelerations * gas.masses[probe_rows, None]

    # Export a geometric superset without consulting the solver's adjacency.
    # Both H_i and H_j are at most H_max. The extra margin makes the filter
    # insensitive to input rounding at a support rim. Maple selects live pairs.
    included = torch.zeros(len(gas.positions), dtype=torch.bool, device=device)
    largest_support = gas.supports.max()
    cutoff_squared = (2 * largest_support) ** 2
    for index in indices:
        included |= (gas.positions - gas.positions[index]).square().sum(dim=1) < cutoff_squared
    rows = included.nonzero().flatten()
    crk = fit.crkState
    fields = torch.column_stack((gas.positions, gas.supports, gas.masses, fit.volumes,
                                 gas.pressures, crk.A, crk.B, crk.gradA, crk.gradB.flatten(1), gas.densities))
    probes = [[label, index, *map(exact, forces)] for label, index, forces in
              zip(labels, indices, recorded_forces.tolist(), strict=True)]
    particles = exact_particle_rows(fields, rows)
    box = [[list(map(exact, point)) for point in edge] for edge in edges.tolist()]
    disc = list(map(exact, [*centre.tolist(), radius.item(), gas.bodyVelocities[1, 0].item()]))
    header = [case.name, precision, ctx.config.kernel.name, len(gas.positions), box, disc]
    write_capture(destination, [*header, particles, probes])
    if volumes_destination is not None:
        volume_fields = torch.column_stack((gas.positions, fit.volumes, gas.masses, gas.densities))
        volume_rows = [list(map(exact, values)) for values in volume_fields.tolist()]
        write_capture(volumes_destination, [*header, volume_rows])
        print(f"Exported {len(volume_rows)} full gas volume rows to {volumes_destination}")
    if disc_band_destination is not None:
        distance_squared = (gas.positions - centre).square().sum(dim=1)
        outer_radius = radius + 4 * largest_support
        band_indices = ((distance_squared >= radius.square()) &
                        (distance_squared <= outer_radius.square())).nonzero().flatten()
        band_rows = exact_particle_rows(fields, band_indices)
        write_capture(disc_band_destination, [*header, band_rows])
        print(f"Exported {len(band_rows)} disc-band gas rows for H_max={largest_support.item():.17g} "
              f"to {disc_band_destination}")
    print(f"{case.name} {precision}: {len(probes)} probes, {len(particles)} of {len(gas.positions)} gas rows")
    bottom_gaps = gas.positions[probe_rows[:FLAT_LAYERS], 1] - lower[1]
    top_gaps = edges[:, 0, 1].max() - gas.positions[probe_rows[FLAT_LAYERS:2 * FLAT_LAYERS], 1]
    for face, gaps in (("bottom", bottom_gaps), ("top", top_gaps)):
        first, last = gaps[[0, -1]].tolist()
        beyond_support = int((gaps > largest_support).sum())
        print(f"{face}: {FLAT_LAYERS} layers at gaps {first:.9g} to {last:.9g}, "
              f"{beyond_support} beyond the maximum live support ({largest_support.item():.9g})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("precision", choices=["float32", "float64"])
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--volumes", type=Path, help="Write a separate full-stage gas volume capture")
    parser.add_argument("--disc-band", type=Path, help="Write a separate disc annulus particle capture")
    args = parser.parse_args()
    outputs = [path.resolve() for path in (args.destination, args.volumes, args.disc_band) if path is not None]
    if len(set(outputs)) != len(outputs):
        parser.error("The captures need distinct destination paths.")
    export(args.precision, args.destination, args.device, args.volumes, args.disc_band)
