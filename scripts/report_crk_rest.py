"""Decompose the registered analytic closedBox RHS before the first drift.

This is an offline observation of one evaluation. The two wrappers retain
the solver's actual stage and force outputs without modifying any inputs.
"""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

from warpSPHBootstrap import bootstrap
from export_crk_reflection import exact


def report(device, precision, destination):
    bootstrap(precision=precision)
    import torch
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase as case
    from warpSPH.modules.compressibleWall import crkTraction
    from warpSPH.modules.crk.analytic import completeGather
    from warpSPH.modules.crk.operators import computeCRKAccel
    from warpSPH.rigidBody import BodyLoadChannel
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPHCore import OperationProperties, SupportScheme, WarpOperation, warpOperation

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="intervals"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=device, precision=precision, supportMode="KernelMeanSymmetric"))
    cfg, params = ctx.config, ctx.schemeConfig
    rho0, p0 = ctx.param("rho0"), ctx.param("p0")
    system = case.buildSystem(ctx)
    if system.state.velocities.count_nonzero() or not (rho0 == p0 == 1):
        raise ValueError("Expected stationary unit gas")
    original_wall = crkTraction.evaluateWallTraction
    original_unit = crkTraction.crkUnitForce
    stages, units = [], []

    def wall_call(system, config, scheme, continuation, force, **kwargs):
        result = original_wall(system, config, scheme, continuation, force, **kwargs)
        stages.append((continuation, result[0][:, 0]))
        return result

    def unit_call(state, config, scheme, adjacency, stage, **kwargs):
        result = original_unit(state, config, scheme, adjacency, stage, **kwargs)
        units.append((stage, result / state.masses))
        return result

    with (patch.object(crkTraction, "evaluateWallTraction", wall_call),
          patch.object(crkTraction, "crkUnitForce", unit_call)):
        update, adjacency, gas, boundary, loads = ctx.stepFunction(system, cfg.dt, cfg, params)
    (source, wall_acc), = stages
    (stage, unit_acc), = units
    if boundary.status.item() or gas.velocities.count_nonzero() or stage.velocityGradient.count_nonzero():
        raise ValueError("Expected a resolved stationary stage without viscous forces")
    # Repeat unobserved to check that retaining the intermediates left the
    # public force, thermodynamic state and reaction unchanged.
    check, _, other, other_boundary, reactions = ctx.stepFunction(case.buildSystem(ctx), cfg.dt, cfg, params)
    if other_boundary.status.item():
        raise ValueError("Invalid unobserved stage")
    for first, second in ((update.dvdt, check.dvdt), (gas.densities, other.densities),
                          (gas.pressures, other.pressures), (loads.bodies, reactions.bodies)):
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    x, volume = gas.positions[:, 0], stage.volumes
    side = (x > 0).long()
    normal = torch.sign(x)
    pressure = normal * loads.bodies[side, BodyLoadChannel.pressure, 0]
    mass, number = source.mass[side], source.number[side]
    solid_count = completeGather(gas, cfg.domain, source, torch.zeros_like(volume))
    gather = OperationProperties(kernel=cfg.kernel, operation=WarpOperation.Interpolate,
                                 supportMode=SupportScheme.Gather)
    ones = torch.ones_like(volume)
    gas_count = warpOperation(gas, gather, domain=cfg.domain, adjacency=adjacency,
                              queryValues=ones, queryVolumes=ones)
    scatter = OperationProperties(kernel=cfg.kernel, operation=WarpOperation.Interpolate,
                                  supportMode=SupportScheme.Scatter)

    def interpolate(values):
        return warpOperation(gas, scatter, domain=cfg.domain, adjacency=adjacency, queryValues=values,
                             queryVolumes=volume, crkState=stage.crkState)

    # Partition fixes Q independently of the density ratio. Only the two
    # disjoint endpoint patches of the registered box are considered here.
    q = 1 - interpolate(ones)
    denominator = interpolate(volume) + q / number
    gas_bias = interpolate(gas.masses - rho0 * volume) / denominator
    solid_bias = (mass - rho0 / number) * q / denominator
    density_remainder = gas.densities - rho0 - gas_bias - solid_bias
    force = normal * gas.masses * update.dvdt[:, 0]
    inward = -normal * gas.masses * wall_acc
    share = inward / pressure
    unit = normal * gas.masses * unit_acc
    balance = p0 * (unit - share)
    gas_acc, _, _ = computeCRKAccel(gas, cfg, params, adjacency, stage, retainPairs=False)
    gas_force = normal * gas.masses * gas_acc[:, 0]
    gas_change = gas_force - p0 * unit
    trace_change = -(pressure - p0) * share
    remainder = force - balance - gas_change - trace_change
    fields = dict(x=x, H=gas.supports, mass=gas.masses, volume=volume, gas_count=gas_count, solid_count=solid_count,
                  count_remainder=volume * (gas_count + solid_count) - 1,
                  density=gas.densities, pressure=gas.pressures, gas_force=gas_force,
                  number=number, solid_partition=q, gas_bias=gas_bias, solid_bias=solid_bias,
                  density_remainder=density_remainder, face_pressure=pressure, share=share,
                  unit_balance=balance, gas_change=gas_change, trace_change=trace_change,
                  net=force, force_remainder=remainder)
    rows = torch.stack(list(fields.values()), dim=1)
    if (boundary.status.item() or not torch.isfinite(rows).all()
            or (denominator <= 0).any() or (pressure <= 0).any()):
        raise ValueError("Invalid density or traction split")
    records = rows.tolist()
    with destination.open("w") as stream:
        table = csv.writer(stream)
        table.writerow(fields)
        table.writerows(records)
    # Binary-rational inputs to Maple 95, with the same row order as the CSV.
    destination.with_suffix(".json").write_text(json.dumps(
        [{key: exact(v) for key, v in zip(fields, row, strict=True)} for row in records]))
    for name in ("count_remainder", "density_remainder", "gas_bias", "solid_bias", "unit_balance",
                 "gas_change", "trace_change", "net", "force_remainder"):
        print(name, fields[name].abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--precision", choices=["float32", "float64"], required=True)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.suffix != ".csv":
        parser.error("Choose a .csv destination for the table and matching .json for Maple.")
    report(args.device, args.precision, args.destination)
