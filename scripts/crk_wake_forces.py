"""Offline sensitivity of the CRK pair forces at a frozen wake midpoint."""

from copy import copy
from dataclasses import replace
import math


def measure(state, stage, adj, config, scheme, acceleration, dt, half, gradients, ids):
    """Measure fixed-share work rates, limiter factors and viscous impulses.

    The IDs are both the gas row indices and UIDs in the registered replay.
    Viscosity pairs are active when their directed acceleration is nonzero.
    The limiter factor is measured before any monotone normal-jump bound.
    Pair impulse magnitudes sum before cancellation and net change sums after.
    """
    import torch
    import warp as wp
    from warpSPH.configurations.moduleConfigurations.diffusionParameters import VelocityPairPolicy
    from warpSPH.modules.compSPH.operators import computeCompSPHBalanceTerm
    from warpSPH.modules.compSPH.workReduction import reducePairWork
    from warpSPH.modules.crk.operators import computeCRKAccel
    from warpSPH.modules.reconstruction.diagnostics import _pairPhiKernel
    from warpSPHCore.autograd.stream import torchWarpStream
    from warpSPHCore.coreOperations._jvpCommon import buildDomainState
    from warpSPHCore.util import castTorchToWarp, castTorchToWarpAsBuiltins
    from warpSPHCore.wp_type_config import scalar_t

    params = stage.viscosityParams
    if (config.domain.dim != 2 or scheme.crkViscosityGradient != 'current'
            or scheme.crkEnergyPartition != 'native' or not params.enableVanLeerLimiter
            or not params.enableCRKLimiter or params.forceVanLeerOff or params.forceVanLeerOn
            or not params.monotonePairVelocity or not (params.eta_crit > 0 and params.eta_fold > 0)):
        raise ValueError('Expected current CRK gradients, native partition and bounded pair reconstruction')
    if set(gradients) != {'live', 'gas', 'transport'} or not math.isfinite(dt) or dt <= 0:
        raise ValueError('Expected three frozen gradient inputs and a positive timestep')
    ids = list(ids)
    if not ids or state.UIDs[ids].tolist() != ids:
        raise ValueError('Expected the original wake particle order')
    if not torch.equal(gradients['live'], stage.velocityGradient):
        raise ValueError('The live variant must use the production viscosity gradient')

    device = state.positions.device
    domain = buildDomainState(config.domain)
    pair_i, pair_j = adj.livePairs()
    offsets = adj.edgeOffsets[ids].tolist()
    counts = adj.numNeighbors[ids].tolist()
    sections = [slice(start, start + count) for start, count in zip(offsets, counts, strict=True)]
    pair_views = [(castTorchToWarp(pair_i[section]), castTorchToWarp(pair_j[section]))
                  for section in sections]
    positions_warp = castTorchToWarpAsBuiltins(state.positions)
    velocities_warp = castTorchToWarpAsBuiltins(state.velocities)
    supports_warp = castTorchToWarp(state.supports)
    phi = [state.supports.new_empty(count) for count in counts]
    phi_views = [castTorchToWarp(part) for part in phi]

    _, pressure, live_viscosity = computeCRKAccel(state, config, scheme, adj, replace(stage), retainPairs=True)
    partition_state = copy(state)
    partition_state.ap_ij, partition_state.av_ij = pressure, live_viscosity
    estimate = state.velocities + 0.5 * dt * acceleration
    fraction = computeCompSPHBalanceTerm(partition_state, config, scheme, adj, estimate, dt)[:, None]
    pressure_rate = reducePairWork(adj, half, fraction * pressure)[ids]
    viscosity = live_viscosity
    output = []
    for variant in ('live', 'gas', 'transport'):
        gradient = gradients[variant]
        if variant != 'live':
            _, variant_pressure, viscosity = computeCRKAccel(
                state, config, scheme, adj, replace(stage, velocityGradient=gradient), retainPairs=True,
            )
            if not torch.equal(pressure[:len(pair_i)], variant_pressure[:len(pair_i)]):
                raise ValueError(f'Pressure pair forces changed in the frozen {variant} variant')

        viscosity_rate = reducePairWork(adj, half, fraction * viscosity)[ids]
        divergence = gradient[ids].diagonal(dim1=1, dim2=2).sum(dim=1)
        gradient_warp = castTorchToWarpAsBuiltins(gradient.contiguous())
        with torchWarpStream(device):
            for count, (i_warp, j_warp), phi_warp in zip(counts, pair_views, phi_views, strict=True):
                if count:
                    wp.launch(_pairPhiKernel, dim=count, device=wp.device_from_torch(device), inputs=[
                        i_warp, j_warp, positions_warp, velocities_warp, supports_warp, gradient_warp,
                        supports_warp, domain, VelocityPairPolicy.Limited.value, config.kernel.value,
                        scalar_t(params.eta_crit), scalar_t(params.eta_fold), scalar_t(0),
                        int(params.limiterType), phi_warp,
                    ])
        if variant == 'live':
            live_phi = [part.clone() for part in phi]

        row_values = []
        for row, (uid, section) in enumerate(zip(ids, sections, strict=True)):
            pair_viscosity = viscosity[section]
            live_pair_viscosity = live_viscosity[section]
            magnitude = torch.linalg.vector_norm(pair_viscosity, dim=1)
            live_magnitude = torch.linalg.vector_norm(live_pair_viscosity, dim=1)
            active = (pair_viscosity != 0).any(dim=1)
            live_active = (live_pair_viscosity != 0).any(dim=1)
            change = pair_viscosity - live_pair_viscosity
            net_change = change.sum(dim=0)
            phi_change = (phi[row] - live_phi[row]).abs()
            mass_dt = state.masses[uid] * dt
            pair_sum = magnitude.sum()
            live_sum = live_magnitude.sum()
            pair_scale = torch.where(pair_sum > 0, pair_sum, 1)
            live_scale = torch.where(live_sum > 0, live_sum, 1)
            row_values.append(torch.stack((
                pressure_rate[row], viscosity_rate[row], divergence[row],
                (phi[row] * magnitude).sum() / pair_scale,
                (phi_change * live_magnitude).sum() / live_scale,
                mass_dt * pair_sum,
                mass_dt * torch.linalg.vector_norm(change, dim=1).sum(),
                mass_dt * torch.linalg.vector_norm(net_change),
                *net_change,
                active.sum(), (active & ~live_active).sum(), (live_active & ~active).sum(),
            )))

        values = torch.stack(row_values).tolist()
        names = ('pressure', 'viscosity', 'div', 'forceWeightedPhi', 'liveForceWeightedAbsPhiChange',
                 'absolutePairImpulse', 'absolutePairImpulseChange', 'netImpulseChange',
                 'axChange', 'ayChange')
        count_names = ('active', 'activated', 'deactivated')
        for uid, row in zip(ids, values, strict=True):
            if not all(map(math.isfinite, row)):
                raise ValueError(f'Non-finite frozen {variant} force diagnostic for UID {uid}')
            metrics = dict(zip(names, row[:len(names)], strict=True))
            metrics.update(zip(count_names, map(int, row[len(names):]), strict=True))
            output.append(dict(uid=uid, variant=variant, **metrics))
    return output
