"""Export frozen unit-pressure gas forces for the Maple 89 wall calculation.

This offline report resets pressure to one on frozen geometry. The gas force
uses only gas neighbours, even when the fit includes the sampled particles.
No force or state is written back to the run.
"""

import json
from pathlib import Path
import sys

import h5py
from warpSPHBootstrap import bootstrap
from export_crk_reflection import check_control, exact


def export(trajectory, destination):
    with h5py.File(trajectory, "r") as data:
        frames = sorted(data["times"])
        check_control(data)
        runtime = bootstrap(precision=data["positions"][frames[0]].dtype.name)
        print(runtime)
        import torch
        from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase as case
        from warpSPH.configurations.compute import neighborSearchOptions
        from warpSPH.configurations.crkSPH import resolveCRKLimiter
        from warpSPH.math.scatter import segment_sum
        from warpSPH.modules.crk import computeCrkSPHAccelWarp, crkFactors
        from warpSPH.runner import CaseSpec, prepareContext
        from warpSPH.utils.adjacency import cooRows
        from warpSPHCore import (
            GradientScheme, OperationProperties, ParticleState, SupportScheme, WarpOperation,
            buildVerletList, warpOperation,
        )

        spec = CaseSpec(scheme="CRKSPH", params=case.params.copy(), **case.defaults)
        ctx = prepareContext(case, spec.merged(device=str(runtime.device), precision=runtime.precision,
                                               supportMode="KernelMeanSymmetric"))
        cfg, params = ctx.config, ctx.schemeConfig
        gradient = OperationProperties(kernel=cfg.kernel, operation=WarpOperation.Gradient,
                                       supportMode=SupportScheme.Scatter, gradientMode=GradientScheme.Difference)
        force = OperationProperties(kernel=cfg.kernel, supportMode=SupportScheme.KernelMeanSymmetric)
        limiter = resolveCRKLimiter(params.crkViscosityParams, cfg.n_h)

        def field(values):
            return torch.as_tensor(values, device=runtime.device, dtype=runtime.dtype)

        kinds = torch.as_tensor(data["combinedKinds"][:], device=runtime.device, dtype=torch.int32)
        masses = field(data["combinedMasses"][:])
        modes = [("sampled-donor", slice(None)), ("gas-only", slice(16, -16))]
        records = []
        for key in frames:
            x, h, rho, u, v = (field(data[name][key][:]) for name in
                               ("positions", "supports", "densities", "internalEnergies", "velocities"))
            for mode, part in modes:
                state = ParticleState(x[part], h[part], masses[part], kinds[part], rho[part])
                adj = buildVerletList(state, cfg.domain, verletScale=cfg.verletScale,
                                      supportMode=SupportScheme.SuperSymmetric, **neighborSearchOptions(cfg))
                volume, _, factors = crkFactors(state, cfg.domain, cfg.kernel, adjacency=adj, computeDensity=False)
                grad = warpOperation(state, gradient, queryValues=v[part], domain=cfg.domain, adjacency=adj,
                                     queryVolumes=volume, crkState=factors).mT
                _, pairs, _ = computeCrkSPHAccelWarp(
                    queryParticles=state, operationProperties=force, domain=cfg.domain,
                    conductivityParams=params.diffusionParams, crkViscosityParams=limiter,
                    queryVelocityTensor=grad, queryEnergies=u[part], referenceEnergies=u[part],
                    queryVelocities=v[part],
                    queryPressures=torch.ones_like(volume), queryVolumes=volume, crkState=factors,
                    adjacency=adj, retainPairs=True)
                gas = state.kinds == 0
                edges = adj.numEdges
                pressure = pairs[:edges, 0] * gas[adj.paddedJ[:edges]]
                gas_force = state.masses * segment_sum(pressure, adj.numNeighbors)
                # Compare the row sum with a direct cut through the same
                # particle graph. Internal gas pairs cancel at exact arithmetic.
                i, j = cooRows(adj)[:edges], adj.paddedJ[:edges]
                for n in (-1, 1):
                    incident = gas & ((state.positions[:, 0] - n*0.92).abs() < state.supports)
                    crossing = incident[i] & ~incident[j] & gas[j]
                    cut = (pressure * state.masses[i] * crossing).sum()
                    rows = torch.stack((state.positions[:, 0], state.supports, v[part, 0],
                                        volume, gas_force), dim=1)[incident]
                    records.append([exact(data["times"][key][0]), n, mode, exact(cut.item()),
                                    [[exact(value) for value in row] for row in rows.tolist()]])
        print("Exporting", len(records), "face/preparation records")
        Path(destination).write_text(json.dumps([exact(field(0.92).item()), records], separators=(",", ":")))


if __name__ == "__main__":
    export(*sys.argv[1:])
