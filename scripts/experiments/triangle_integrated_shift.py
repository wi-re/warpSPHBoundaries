"""Solid support completion for the fixed-density Wendland C4 triangle experiment."""

from contextlib import contextmanager
from inspect import signature
from unittest.mock import patch

import warp as wp
from warpSPHCore.kernels.eval_kernel import eval_k
from warpSPHCore.kernels.properties import sphKernelScale
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2


@wp.kernel(enable_backward=False)
def _complete(rows: fb.InteractionRows, densities: wp.array(dtype=scalar_t), dx: scalar_t,
              rho0: scalar_t, tensile: scalar_t, kernel: wp.int32, raw: wp.array(dtype=vec2)):
    i = wp.tid()
    count = fb.interaction_count(rows, i)
    if count == 0:
        return
    # Match computeDeltaShift_Func_i's reference distance for wall material
    # of nominal particle mass rho0*dx^2 and this case's gather support.
    q_ref = dx / (sphKernelScale(kernel, 2) * rows.supports[i])
    ref = eval_k(q_ref, 2, kernel)
    coefficient = tensile / (ref*ref*ref*ref)
    total = vec2(scalar_t(0))
    for j in range(count):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            total += fb.kernel_gradient(rows, i, hit, kernel) + coefficient*fb.kernel_tensile_gradient(rows, i, hit, kernel)
    raw[i] += (scalar_t(.5)*rho0/(densities[i]+rho0))*total


@contextmanager
def complete_particle_shift(triangle):
    from warpSPH.modules.shifting import delta
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency

    transport = triangle.shiftTransport
    particle_sum = delta.computeDeltaShiftWarp

    default_tensile = signature(particle_sum).parameters['R'].default

    def with_wall(system, dt, config, scheme_config):
        boundary = buildBoundaryAdjacency(system.state, config.domain, system.boundaryAdjacency,
                                          verletScale=config.verletScale)
        system.boundaryAdjacency = boundary

        def complete(state, **controls):
            # Use the same coefficient in the fluid sum and its wall extension.
            tensile = controls.get('R', default_tensile)
            raw = particle_sum(state, **controls)
            boundary.evaluate({'triangles': _complete}, state.positions, state.supports, config.domain,
                              inputs=(wp.from_torch(state.densities), scalar_t(controls['dx']),
                                      scalar_t(controls['rho0']), scalar_t(tensile), config.kernel.value),
                              outputs=(wp.from_torch(raw, dtype=vec2),))
            return raw

        with patch.object(delta, 'computeDeltaShiftWarp', complete):
            return transport(system, dt, config, scheme_config)

    with patch.object(triangle, 'shiftTransport', with_wall):
        yield
