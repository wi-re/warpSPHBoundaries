"""Reflected acoustic pressure increment on stationary analytic polygon faces."""
import torch
import warp as wp
from warpSPH.modules.riemann.solvers import _acousticStar
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.wp_type_config import scalar_t


@wp.kernel(enable_backward=False)
def _reflected_pressure(rows: fb.InteractionRows, kernel: int, speed: scalar_t, incoming_only: bool,
                        velocity: wp.array(dtype=vec2), density: wp.array(dtype=scalar_t),
                        acceleration: wp.array(dtype=vec2)):
    i = wp.tid()
    total = vec2(scalar_t(0))
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            inward = fb.kernel_gradient(rows, i, hit, kernel)
            u = wp.dot(velocity[i], wp.normalize(inward))
            if incoming_only:
                u = wp.max(u, scalar_t(0))
            rho = density[i]
            impedance = rho * speed
            increment, _ = _acousticStar(rho, u, scalar_t(0), speed, rho, -u, scalar_t(0), speed,
                                         impedance, impedance)
            total -= (increment / rho) * inward
    acceleration[i] = total


def acoustic_acceleration(boundary, state, config, speed, *, incoming_only=False):
    out = torch.empty_like(state.velocities)
    boundary.evaluate({'polygons': _reflected_pressure}, state.positions, state.supports, config.domain,
                      inputs=(int(config.kernel.value), speed, incoming_only, wp.from_torch(state.velocities, dtype=vec2),
                              wp.from_torch(state.densities)), outputs=(wp.from_torch(out, dtype=vec2),))
    return out
