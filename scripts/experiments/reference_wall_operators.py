"""Stationary flat-wall terms for the Ferrand and Chiron experiments.

These are read-only stage diagnostics on a filled analytic wall roster.
They replace Chiron's cutface quadrature with its planar analytic limit.
Ferrand's physical face data comes from the caller's vertex discretization.
Neither function advances the parent scheme's density or momentum.
"""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import segment_kernel_flux
from warpSPHBoundaries.fluxbridge.triangles.search import cross
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHBoundaries.fluxbridge.types.views import array_view
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t


@dataclass(frozen=True)
class FerrandFaces:
    """Wall density, pressure and tangential stress in triangle side order.

    Each array has one row per packed triangle, in FluxBridge group order,
    with columns AB, BC, CA. The physical-face values are endpoint averages
    from Ferrand Eqs. (32) and (38). Stress points with the tangential flow
    and includes dynamic viscosity. Entries on other sides are unused.
    """

    density: torch.Tensor
    pressure: torch.Tensor
    shear_stress: torch.Tensor


@dataclass(frozen=True)
class ReferenceWallTerms:
    """Fluid support fraction and wall-only rates, already divided by gamma."""

    gamma: torch.Tensor
    pressure: torch.Tensor
    density_rate: torch.Tensor
    viscosity: torch.Tensor


@wp.kernel(enable_backward=False)
def _chiron(rows: fb.InteractionRows, kernel: int, nu: scalar_t, sound_speed: scalar_t,
            rho: wp.array(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
            velocity: wp.array(dtype=vec2), gamma_out: wp.array(dtype=scalar_t),
            pressure_out: wp.array(dtype=vec2), density_rate: wp.array(dtype=scalar_t),
            viscosity_out: wp.array(dtype=vec2)):
    i = wp.tid()
    u = velocity[i]
    gamma = scalar_t(1)
    a_pressure = vec2(scalar_t(0))
    rho_rate = scalar_t(0)
    a_visc = vec2(scalar_t(0))
    first = int(0)
    count = fb.interaction_count(rows, i)
    while first < count:
        surface = fb.body_surface_contact(rows, i, first)
        gradient = vec2(scalar_t(0))
        for j in range(first, int(surface.end)):
            hit = fb.element_interaction(rows, i, j)
            if hit.active:
                gamma -= fb.kernel_occupancy(rows, i, hit, kernel)
                gradient += fb.kernel_gradient(rows, i, hit, kernel)
        if surface.active:
            # G is into the solid. Its normal component is the surface
            # trace of W, with Chiron's normal pointing out of the fluid.
            incident_speed = -wp.dot(u, surface.normal)
            weight = -wp.dot(gradient, surface.normal)
            # Eq. (107), with the de Leffe pressure increment expressed
            # using positive incident speed for the compressive sign.
            pair_pressure = scalar_t(2) * pressure[i] + rho[i] * sound_speed * incident_speed
            a_pressure -= (pair_pressure / rho[i]) * gradient
            rho_rate += rho[i] * wp.dot(u, gradient)  # Eq. (106), converted from volume to density.
            if surface.gap > scalar_t(0):
                a_visc -= (scalar_t(2) * nu * weight / surface.gap) * u  # Eq. (108), d_n = -gap.
            else:
                a_visc = vec2(scalar_t(wp.nan))  # The no-slip quotient needs a fluid-side gap.
        first = int(surface.end)
    gamma_out[i] = gamma
    pressure_out[i] = a_pressure / gamma
    density_rate[i] = rho_rate / gamma
    viscosity_out[i] = a_visc / gamma


@wp.kernel(enable_backward=False)
def _ferrand(rows: fb.InteractionRows, kernel: int, nu: scalar_t,
             rho: wp.array(dtype=scalar_t), pressure: wp.array(dtype=scalar_t),
             velocity: wp.array(dtype=vec2), face_rho: wp.array2d(dtype=scalar_t),
             face_pressure: wp.array2d(dtype=scalar_t), face_shear: wp.array2d(dtype=vec2),
             gamma_out: wp.array(dtype=scalar_t), pressure_out: wp.array(dtype=vec2),
             density_rate: wp.array(dtype=scalar_t), viscosity_out: wp.array(dtype=vec2)):
    i = wp.tid()
    support = rows.supports[i]
    scale = eval_C_d(2, kernel) / support
    gamma = scalar_t(1)
    a_pressure = vec2(scalar_t(0))
    rho_rate = scalar_t(0)
    a_visc = vec2(scalar_t(0))
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            gamma -= fb.kernel_occupancy(rows, i, hit, kernel)
            element = int(hit.element)
            a, b, c = rows.points[element, 0], rows.points[element, 1], rows.points[element, 2]
            orientation = wp.sign(cross(b - a, c - a))
            exposed = int(rows.exposed_edges[element])
            for side in range(3):
                if exposed & (1 << side):
                    start = rows.points[element, side]
                    end = rows.points[element, (side + 1) % 3]
                    edge = end - start
                    normal = orientation * wp.normalize(vec2(edge[1], -edge[0]))
                    gap = wp.dot(hit.query - start, normal)
                    if gap > scalar_t(0):
                        gradient = -(orientation * scale) * segment_kernel_flux(hit.query, start, end, support, kernel)
                        weight = -wp.dot(gradient, normal)
                        if weight != scalar_t(0):
                            wall_rho = face_rho[element, side]
                            pair = wall_rho * pressure[i] / (rho[i] * rho[i]) + face_pressure[element, side] / wall_rho
                            a_pressure -= pair * gradient  # Eq. (28), expressed through grad of solid occupancy.
                            rho_rate += rho[i] * wp.dot(velocity[i], gradient)
                            tangential = velocity[i] - wp.dot(velocity[i], normal) * normal
                            query_stress = (rho[i] * nu / gap) * tangential  # Eqs. (36)-(37).
                            a_visc -= (weight / rho[i]) * (query_stress + face_shear[element, side])  # Eq. (33).
    gamma_out[i] = gamma
    pressure_out[i] = a_pressure / gamma
    density_rate[i] = rho_rate / gamma
    viscosity_out[i] = a_visc / gamma


def evaluate_reference(model, state, config, boundary, *, viscosity, sound_speed=None, ferrand_faces=None):
    """Evaluate wall-only terms on an exterior fluid snapshot of static flat strips.

    Supply the physical kinematic viscosity. Chiron also needs the sound
    speed for the constant-sound-speed characteristic. Ferrand requires
    the supplied face traces. Its vertex particle pair terms belong to
    the particle sums, and its density update requires positions at both
    ends of a step. The returned density rate is instantaneous.
    """
    if set(boundary.lists) != {'triangles'}:
        raise NotImplementedError('The flat-wall references require a filled triangle strip roster.')
    fb.require_terms(boundary.bodies, (fb.Term.kernel_occupancy, fb.Term.kernel_gradient),
                     config.kernel, config.domain)
    fb.require_surface_contact(boundary.bodies)
    device = boundary.groups['triangles'].device
    count = state.positions.shape[0]
    fields = (array_view(state.densities, scalar_t, (count,), 'Fluid density', device),
              array_view(state.pressures, scalar_t, (count,), 'Fluid pressure', device),
              array_view(state.velocities, scalar_t, (count, 2), 'Fluid velocity', device).view(vec2))
    kernel = int(config.kernel.value)
    if model == 'chiron' and sound_speed is not None:
        operation = _chiron
        inputs = (kernel, viscosity, sound_speed, *fields)
    elif model == 'ferrand' and ferrand_faces is not None:
        operation = _ferrand
        shape = (len(boundary.groups['triangles']), 3)
        inputs = (kernel, viscosity, *fields,
                  array_view(ferrand_faces.density, scalar_t, shape, 'Ferrand face density', device),
                  array_view(ferrand_faces.pressure, scalar_t, shape, 'Ferrand face pressure', device),
                  array_view(ferrand_faces.shear_stress, scalar_t, (*shape, 2), 'Ferrand face stress', device).view(vec2))
    else:
        raise ValueError('Choose chiron with sound_speed, or ferrand with its complete face traces.')

    terms = ReferenceWallTerms(torch.empty_like(state.densities), torch.empty_like(state.velocities),
                               torch.empty_like(state.densities), torch.empty_like(state.velocities))
    boundary.evaluate({'triangles': operation}, state.positions, state.supports, config.domain,
                      inputs=inputs, outputs=(wp.from_torch(terms.gamma), wp.from_torch(terms.pressure, dtype=vec2),
                                             wp.from_torch(terms.density_rate), wp.from_torch(terms.viscosity, dtype=vec2)))
    return terms
