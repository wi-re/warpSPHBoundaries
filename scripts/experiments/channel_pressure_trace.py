"""Observe midpoint pressure forces and repeat them with row-averaged pressure inputs."""

import numpy as np
import torch
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from warpSPHCore import OperationDirection, OperationProperties, SupportScheme


class PressureTrace:
    def __init__(self, output, state, gap, period, dx, interval):
        self.first, stop = interval
        self.center = (period/2, gap/2)
        self.targets = (state.kinds == 0) & (gap/2 - state.positions[:, 1].abs() <= state.supports)
        self.ids = state.UIDs.clone()
        self.kinds = state.kinds.clone()
        # The fixed material rows are those of the initial regular lattice.
        row = torch.round((state.positions[:, 1]+gap/2)/dx - .5).long()
        _, self.group, self.count = torch.unique(torch.stack((state.kinds.long(), row), dim=1),
                                                 dim=0, return_inverse=True, return_counts=True)
        sites = state.positions[self.targets].double().cpu().numpy() + self.center
        np.savez(output/'pressure-sites.npz', id=state.UIDs[self.targets].cpu().numpy(), sites=sites)
        self.trace = np.lib.format.open_memmap(output/'pressure-kicks.npy', mode='w+', dtype='f8',
                                              shape=(stop-self.first, len(sites), 10))

    def record(self, step, stage, ctx, old, new, band):
        state = stage['currentState']
        assert torch.equal(state.UIDs, self.ids) and torch.equal(state.kinds, self.kinds)
        pressure = state.pressures
        sums = torch.zeros_like(self.count, dtype=torch.float64).index_add_(0, self.group, pressure.double())
        row_mean = (sums/self.count)[self.group].to(pressure.dtype)

        def force(direction, field):
            properties = OperationProperties(kernel=ctx.config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                             operationMode=direction)
            return computePressureSurfaceAwareWarp(
                state, properties, ctx.config.domain, adjacency=stage['adjacency'], queryPressures=field,
                pressureTerm=ctx.schemeConfig.pressureForceTerm, querySurfaceMask=state.surfaceIndicators,
                renormalizationState=stage['pressureRenormalizationState'])[self.targets, 1]

        fluid = force(OperationDirection.FluidToFluid, pressure)
        wall = force(OperationDirection.BoundaryToFluid, pressure)
        # Keep accepted states intact. Each evaluation uses the original midstep neighbors and volumes.
        uniform = force(OperationDirection.AllToAll, row_mean)
        uniform_walls = force(OperationDirection.AllToAll, torch.where(state.kinds == 0, pressure, row_mean))
        pos = state.positions[self.targets].double()
        data = (old[band], new[band], fluid, wall, pressure[self.targets],
                pos[:, 0]+self.center[0], pos[:, 1]+self.center[1],
                stage['dvdt_pressure'][self.targets, 1], uniform, uniform_walls)
        self.trace[step-self.first] = torch.stack(data, dim=1).detach().cpu().numpy()
