"""Device reduction of physical reaction on fixed walls."""
from functools import lru_cache

import torch
import warp as wp


@lru_cache(None)
def _kernels(real, tiled, projected):
    @wp.kernel(module='unique', enable_backward=False)
    def partial(mass: wp.array(dtype=real), kinds: wp.array(dtype=int),
                pressure: wp.array2d(dtype=real), viscosity: wp.array2d(dtype=real),
                groups: wp.array3d(dtype=real), pressure_primary: wp.array(dtype=real),
                pressure_secondary: wp.array(dtype=real), density: wp.array(dtype=real),
                wall_gradient: wp.array2d(dtype=real), rest_density: real):
        axis, group, lane = wp.tid()
        width = wp.block_dim() if wp.static(tiled) else 1
        pressure_sum, viscosity_sum = real(0.), real(0.)
        pressure_error, viscosity_error = real(0.), real(0.)
        for i in range(group * width + lane, mass.shape[0], groups.shape[1] * width):
            if kinds[i] == 0:
                wall_pressure = real(pressure[i, axis])
                wall_viscosity = real(viscosity[i, axis])
                if wp.static(projected):
                    # The self-pressure projection contributes -G q / s².
                    # pressure also carries the known wall extrapolation once.
                    ratio = density[i] / rest_density
                    s2 = ratio * ratio
                    wall_pressure -= wall_gradient[i, axis] * (pressure_primary[i] / rest_density) / s2
                    if pressure_secondary.shape[0] != 0:
                        wall_pressure -= wall_gradient[i, axis] * (pressure_secondary[i] / rest_density) / s2
                p = -mass[i] * wall_pressure
                v = -mass[i] * wall_viscosity
                p -= pressure_error
                v -= viscosity_error
                new_pressure = pressure_sum + p
                new_viscosity = viscosity_sum + v
                pressure_error = (new_pressure - pressure_sum) - p
                viscosity_error = (new_viscosity - viscosity_sum) - v
                pressure_sum, viscosity_sum = new_pressure, new_viscosity
        if wp.static(tiled):
            pressure_sum = wp.tile_sum(wp.tile(pressure_sum))[0]
            viscosity_sum = wp.tile_sum(wp.tile(viscosity_sum))[0]
        if lane == 0:
            groups[axis, group, 0] = pressure_sum
            groups[axis, group, 1] = viscosity_sum

    @wp.kernel(module='unique', enable_backward=False)
    def finish(groups: wp.array3d(dtype=real), out: wp.array2d(dtype=real)):
        axis = wp.tid()
        pressure, viscosity = real(0.), real(0.)
        for group in range(groups.shape[1]):
            pressure += groups[axis, group, 0]
            viscosity += groups[axis, group, 1]
        out[axis, 0] = pressure
        out[axis, 1] = viscosity
        out[axis, 2] = pressure + viscosity

    wp.set_module_options({'fuse_fp': False}, module=partial.module)
    return partial, finish


class PlateLoad:
    """Retain separate pressure and viscosity loads from the current step."""

    def __init__(self, wall, *, dimensions=1, projected=False):
        self.device = wall.device
        self.source = wall
        self.dimensions = dimensions
        self.block_dim = 128 if self.device.is_cuda else 1
        self.groups = min(32, max(1, (wall.n + self.block_dim - 1) // self.block_dim)) if self.device.is_cuda else 1
        self.partials = wp.empty((dimensions, self.groups, 2), dtype=wall.k.real, device=self.device)
        output = torch.empty((dimensions, 3), dtype=wall.dtype, device=wall.torch_device)
        self.values = output[0] if dimensions == 1 else output
        self.output = wp.from_torch(output, requires_grad=False)
        self.partial, self.finish = _kernels(wall.k.real, self.device.is_cuda, projected)

    def update(self, state, pressure, viscosity):
        from .fluxbridgeDevice import _stream

        with _stream(state):
            self._reduce(state, pressure, viscosity)

    def update_projected(self, state, pressure, secondary, rest_density):
        from .fluxbridgeDevice import _stream

        with _stream(state):
            self._reduce(state, self.source.outputs['pressure_gravity'], self.source.outputs['viscosity'],
                         wp.from_torch(pressure, requires_grad=False),
                         None if secondary is None else wp.from_torch(secondary, requires_grad=False),
                         wp.from_torch(state.densities, requires_grad=False), self.source.outputs['gradient'],
                         rest_density)

    def _reduce(self, state, known_pressure, viscosity, primary=None, secondary=None, density=None,
                wall_gradient=None, rest_density=1.):
        wp.launch(self.partial, (self.dimensions, self.groups, self.block_dim), [
            wp.from_torch(state.masses, requires_grad=False),
            wp.from_torch(state.kinds, requires_grad=False),
            known_pressure, viscosity, self.partials,
            primary, secondary, density, wall_gradient, self.source.k.real(rest_density),
        ], block_dim=self.block_dim, device=self.device)
        wp.launch(self.finish, self.dimensions, [self.partials, self.output], device=self.device)
        self.source.evaluator.check_output_device(self.output)


def bookProjectedPlateLoad(state, scheme, pressure, secondary=None):
    """Book the channel's physical pressure stages and live viscous reaction."""
    if not getattr(scheme, '_measureFluxBridgePlateLoad', False):
        return
    wall = scheme._fluxbridgeWall
    load = getattr(scheme, '_fluxbridgePlateLoad', None)
    if load is None or load.source is not wall:
        load = PlateLoad(wall, projected=True)
        scheme._fluxbridgePlateLoad = load
    load.update_projected(state, pressure, secondary, scheme.fluid.restDensity)
