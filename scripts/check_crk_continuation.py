"""Apply Maple 93 solid integrals to frozen Warp particle outputs.

An offline contraction diagnostic. Inputs are independently evaluated wall
terms, never a runtime source of boundary data. No trajectory is advanced.
"""

import argparse
import csv
from dataclasses import replace
from itertools import groupby
from pathlib import Path

from export_crk_support import open_replay
from update_crk_support import ANALYTIC_BRANCHES


def read_terms(records, frame, original_rows, branch):
    """Align sparse wall rows and the common unchanging interior by archive identity."""
    import torch

    fields = ("count", "M0", "M1", "M2", "D0", "D1", "D2", "mb", "nb", "vb")
    data = {}
    for r in records:
        if r["branch"] not in ("bulk", "count" if branch == "gas" else branch):
            continue
        index = int(r["row"])
        if index in data or float(r["time"]) != frame.time:
            raise ValueError(f"Duplicate or mismatched input for row {index}")
        bulk = r["branch"] == "bulk"
        h = float(r["gas_kept" if branch == "gas" and not bulk else "kept"])
        if branch == "gas" or bulk:
            additions = [0.] * len(fields)
        else:
            additions = [float(r[name]) for name in fields]
        data[index] = [float(r["x"]), float(r["H"]), h, *additions]
    if data.keys() != set(original_rows):
        raise ValueError("Incomplete gas roster")
    gas = frame.gas
    values = gas.supports.new_tensor([data[i] for i in original_rows]).T.contiguous()
    x, incoming, kept, *terms = values.unbind()
    if not torch.equal(gas.positions[:, 0], x) or not torch.equal(gas.supports, incoming):
        raise ValueError("Wall terms and gas snapshot differ")
    return replace(gas, supports=kept), terms


def evaluate(replay, frame, state, terms, gas_only):
    import torch
    from warpSPH.configurations.crkSPH import resolveCRKLimiter
    from warpSPH.math.scatter import segment_sum
    from warpSPH.modules.crk import computeCRKTerms, computeCrkSPHAccelWarp, crkFactors
    from warpSPH.modules.eos import idealGasEOS
    from warpSPHCore import (
        CRKState, GradientScheme, OperationProperties, SupportScheme, WarpOperation, warpOperation,
    )
    from warpSPHCore.crk import _computeCRKMoments_stateBackend

    cfg, params = replay.context.config, replay.context.schemeConfig
    adjacency = replay.adjacency(state)
    count, m0, m1, m2, d0, d1, d2, mb, nb, vb = terms
    unit = torch.ones_like(count)
    gather = OperationProperties(kernel=cfg.kernel, operation=WarpOperation.Interpolate,
                                 supportMode=SupportScheme.Gather)
    scatter = replace(gather, supportMode=SupportScheme.Scatter)
    number = warpOperation(state, gather, domain=cfg.domain, adjacency=adjacency,
                           queryValues=unit, queryVolumes=unit)
    volume = (number + count).reciprocal()
    raw = _computeCRKMoments_stateBackend(state, scatter, cfg.domain, volume, volume, adjacency)
    # Core differentiates the displacement basis as well as the kernel.
    moments = [gas + solid.reshape_as(gas) for gas, solid in
               zip(raw[:-1], (m0, m1, m2, d0, d1, d2), strict=True)]
    crk = CRKState(*computeCRKTerms(*moments, raw[-1], state.supports))
    a, b = crk.A, crk.B[:, 0]
    q = a * (m0 + b*m1)
    dq = crk.gradA[:, 0]*(m0 + b*m1) + a*(crk.gradB[:, 0, 0]*m1 + d0 + b*d1)

    def apply(values, properties=scatter):
        return warpOperation(state, properties, domain=cfg.domain, adjacency=adjacency,
                             queryValues=values, queryVolumes=volume, crkState=crk)

    # The public corrected interpolation is the same gas contraction
    # as each of the two sums in the legacy density operator.
    vb_measure = torch.zeros_like(nb)
    present = nb > 0
    vb_measure[present] = nb[present].reciprocal()
    denominator = apply(volume) + vb_measure*q
    density = (apply(state.masses) + mb*q) / denominator
    partition = apply(unit) + q - 1
    naive = replace(scatter, operation=WarpOperation.Gradient, gradientMode=GradientScheme.Naive)
    grad_partition = (apply(unit, naive).flatten() + dq)*state.supports
    difference = replace(naive, gradientMode=GradientScheme.Difference)
    # On the solid, (source - query) = -r. Differentiate r W^R
    # at fixed source, then remove the derivative of r.
    drq = crk.gradA[:, 0]*(m1 + b*m2) + a*(crk.gradB[:, 0, 0]*m2 + d1 + b*d2)
    slope = apply(state.positions, difference).flatten() + q - drq - 1
    v, u = frame.gas_velocities, frame.gas_energies
    grad = apply(v, difference).mT + ((vb-v[:, 0])*dq)[:, None, None]
    if not (torch.isfinite(grad).all() and (denominator > 0).all() and (density > 0).all()):
        raise ArithmeticError(f"Invalid completed density or gradient at {frame.key}")
    if gas_only:
        ref_v, ref_rho, _ = crkFactors(state, cfg.domain, cfg.kernel, adjacency)
        print("Gas control", frame.key, "max relative volume and density differences",
              (volume/ref_v-1).abs().max().item(), (density/ref_rho-1).abs().max().item())
    pressure = idealGasEOS(None, u, None, density, replay.data.attrs["gamma"])[2]
    force = OperationProperties(kernel=cfg.kernel, supportMode=SupportScheme.KernelMeanSymmetric)
    limiter = resolveCRKLimiter(params.crkViscosityParams, cfg.n_h)

    def pressure_force(p):
        _, pairs, _ = computeCrkSPHAccelWarp(
            queryParticles=replace(state, densities=density), operationProperties=force,
            domain=cfg.domain, conductivityParams=params.diffusionParams, crkViscosityParams=limiter,
            queryVelocityTensor=grad, queryEnergies=u, referenceEnergies=u, queryVelocities=v,
            queryPressures=p, queryVolumes=volume, crkState=crk, adjacency=adjacency, retainPairs=True)
        return state.masses * segment_sum(pairs[:adjacency.numEdges, 0], adjacency.numNeighbors)

    values = torch.stack((state.positions[:, 0], state.supports, volume, density, pressure, q, partition,
                          grad_partition, slope, pressure_force(unit), pressure_force(pressure)), dim=1)
    if not torch.isfinite(values).all():
        raise ArithmeticError(f"Nonfinite output at {frame.key}")
    return values.tolist()


def check(trajectory, coefficients, destination, device, endpoints):
    with open_replay(trajectory, device) as replay, coefficients.open() as stream, destination.open("w") as out:
        table = csv.writer(out)
        table.writerow("frame time row branch x H V rho p Q partition gradient slope unit_force eos_force".split())
        indices = replay.gas_indices.tolist()
        blocks = groupby(csv.DictReader(stream), key=lambda r: int(r["frame"]))
        for index, (frame, (key, records)) in enumerate(zip(replay.frames(endpoints), blocks, strict=True)):
            if index != key:
                raise ValueError("Wrong frame order")
            rows = list(records)
            for name in ("gas", *ANALYTIC_BRANCHES):
                state, terms = read_terms(rows, frame, indices, name)
                values = evaluate(replay, frame, state, terms, name == "gas")
                table.writerows([index, frame.time, row, name, *v] for row, v in zip(indices, values, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("coefficients", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--endpoints", action="store_true")
    check(**vars(parser.parse_args()))
