"""Complete the raw δ-SPH particle shift over the analytic wall in matched experiments."""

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
def _complete(rows: fb.InteractionRows, densities: wp.array(dtype=scalar_t), dx: scalar_t, sun2017: bool,
              rho0: scalar_t, tensile: scalar_t, include_tensile_wall: bool, kernel: wp.int32, raw: wp.array(dtype=vec2)):
    i = wp.tid()
    count = fb.interaction_count(rows, i)
    if count == 0:
        return
    # Match computeDeltaShift_Func_i's reference distance for wall material
    # of nominal particle mass rho0*dx^2 and this case's gather support.
    scale = scalar_t(1) if sun2017 else sphKernelScale(kernel, 2)
    q_ref = dx / (scale * rows.supports[i])
    ref = eval_k(q_ref, 2, kernel)
    coefficient = tensile / (ref*ref*ref*ref)
    total = vec2(scalar_t(0))
    for j in range(count):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            gradient = fb.kernel_gradient(rows, i, hit, kernel)
            if include_tensile_wall:
                gradient += coefficient*fb.kernel_tensile_gradient(rows, i, hit, kernel)
            total += gradient
    raw[i] += (scalar_t(.5)*rho0/(densities[i]+rho0))*total


@contextmanager
def complete_particle_shift(transport_module, *, include_tensile_wall=True):
    from warpSPH.modules.shifting import delta
    from warpSPH.rigidBody.elements import buildBoundaryAdjacency

    transport = transport_module.shiftTransport
    particle_sum = delta.computeDeltaShiftWarp

    default_tensile = signature(particle_sum).parameters['R'].default

    def with_wall(system, dt, config, scheme_config):
        def complete(state, **controls):
            boundary = buildBoundaryAdjacency(state, config.domain, system.boundaryAdjacency,
                                              verletScale=config.verletScale)
            system.boundaryAdjacency = boundary
            # Use the same coefficient in the fluid sum and its wall extension.
            tensile = controls.get('R', default_tensile)
            raw = particle_sum(state, **controls)
            boundary.evaluate({kind: _complete for kind in boundary.lists}, state.positions, state.supports, config.domain,
                              inputs=(wp.from_torch(state.densities), scalar_t(controls['dx']), controls.get('sun2017', False),
                                      scalar_t(controls['rho0']), scalar_t(tensile), include_tensile_wall, config.kernel.value),
                              outputs=(wp.from_torch(raw, dtype=vec2),))
            return raw

        with patch.object(delta, 'computeDeltaShiftWarp', complete):
            return transport(system, dt, config, scheme_config)

    with patch.object(transport_module, 'shiftTransport', with_wall):
        yield
