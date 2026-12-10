"""Stationary flat-wall terms for the Ferrand and Chiron experiments.

The analytic terms operate on a filled triangle roster. Chiron's cutface
quadrature is evaluated in its planar analytic limit. Ferrand's segment
data comes from the caller's wall vertices. Time advancement belongs to
the benchmark runner.
"""

from dataclasses import dataclass, replace

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import segment_kernel_flux
from warpSPHBoundaries.fluxbridge.triangles.search import cross
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHBoundaries.fluxbridge.types.views import array_view, domain_view
from warpSPHCore import GradientScheme, LaplacianScheme, OperationDirection, OperationProperties, WarpOperation, warpOperation
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.kernels.kernel import sphKernel_
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.math.wp_distance import computeDistanceVec
from warpSPHCore.radiusSearch import buildVerletList
from warpSPHCore.wp_type_config import index_t, offset_t, scalar_t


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
    active: torch.Tensor | None = None


@dataclass(frozen=True)
class FerrandVertices:
    """Reconstructed thermodynamic and friction values of stationary vertices."""

    density: torch.Tensor
    pressure: torch.Tensor
    shear_stress: torch.Tensor

    def faces(self, endpoints):
        """Average the two vertex rows of each authored face as in Eqs. (32), (38)."""
        active = (endpoints >= 0).all(dim=-1)
        endpoints = endpoints.clamp_min(0)
        density = self.density[endpoints].mean(dim=-1)
        pressure = density * (self.pressure[endpoints] / self.density[endpoints]).mean(dim=-1)
        return FerrandFaces(density, pressure,
                            self.shear_stress[endpoints].mean(dim=-2), active)


@dataclass(frozen=True)
class ReferenceWallTerms:
    """Fluid support fraction and wall-only rates, already divided by gamma."""

    gamma: torch.Tensor
    pressure: torch.Tensor
    density_rate: torch.Tensor
    viscosity: torch.Tensor


def reconstruct_ferrand_vertices(fluid, vertices, config, adjacency, *, viscosity, body_acceleration,
                                 fluid_wall_gaps=None, fluid_wall_normals=None):
    """Shepard reconstruct Ferrand (30), (38) for a frozen planar no-slip case.

    `fluid` contains the fluid particles only, and `vertices` is its separate
    fixed wall vertex cloud. Use a Core gather list from vertices to fluid.
    Supply each fluid particle's positive clearance and unit normal into
    the fluid on its nearest plane, with non-overlapping wall support bands.
    `body_acceleration` is the uniform external acceleration vector.
    """
    from warpSPH.modules.incompressible.wp_wallMoment import computeWallMomentWarp

    rho = fluid.densities
    velocity = fluid.velocities
    if viscosity:
        speed_normal = (velocity * fluid_wall_normals).sum(dim=-1)
        tangential = velocity - speed_normal[:, None] * fluid_wall_normals
        shear = (rho * viscosity / fluid_wall_gaps)[:, None] * tangential
    else:
        shear = torch.zeros_like(velocity)
    head = fluid.pressures / rho + .5 * velocity.square().sum(dim=-1)
    fields = torch.column_stack((torch.ones_like(rho), rho, head, shear))
    props = OperationProperties(config.kernel, WarpOperation.Interpolate,
                                operationMode=OperationDirection.FluidToBoundary)
    sums = warpOperation(vertices, props, config.domain, referenceValues=fields,
                         adjacency=adjacency, referenceParticles=fluid)
    # The existing moment includes rho_b, while the head uses apparent
    # volume alone. Absorb the extra factor into its per-reference weight.
    moment = computeWallMomentWarp(vertices, props, config.domain,
                                   queryVolumes=vertices.masses / vertices.densities,
                                   referenceVolumes=fluid.masses / rho.square(),
                                   adjacency=adjacency, referenceParticles=fluid)
    denominator = sums[:, 0]
    vertex_density = sums[:, 1] / denominator
    vertex_pressure = vertex_density * (sums[:, 2] + (moment * body_acceleration).sum(dim=-1)) / denominator
    return FerrandVertices(vertex_density, vertex_pressure, sums[:, 3:] / denominator[:, None])


def ferrand_pair_acceleration(fluid, config, adjacency, gamma, *, vertices=None, values=None):
    """Particle contribution in Ferrand Eq. (28), including one query gamma."""
    if vertices is None:
        direction = OperationDirection.FluidToFluid
        pressure = None
    else:
        direction = OperationDirection.BoundaryToFluid
        pressure = values.pressure
        vertices = replace(vertices, densities=values.density)
    props = OperationProperties(config.kernel, WarpOperation.Gradient, gradientMode=GradientScheme.Symmetric,
                                operationMode=direction)
    gradient = warpOperation(fluid, props, config.domain, queryValues=fluid.pressures,
                             referenceValues=pressure, adjacency=adjacency, referenceParticles=vertices)
    return -gradient / (fluid.densities * gamma)[:, None]


@wp.kernel(enable_backward=False)
def _gpusph_vertex_pressure(positions: wp.array(dtype=vec2), supports: wp.array(dtype=scalar_t),
                           gamma: wp.array(dtype=scalar_t), fluid_x: wp.array(dtype=vec2),
                           masses: wp.array(dtype=scalar_t), rho: wp.array(dtype=scalar_t),
                           pressure: wp.array(dtype=scalar_t), offsets: wp.array(dtype=offset_t),
                           counts: wp.array(dtype=index_t), neighbors: wp.array(dtype=index_t),
                           domain: domainData, kernel: wp.int32, gravity: wp.array(dtype=vec2),
                           wall_pressure: wp.array(dtype=scalar_t)):
    i = wp.tid()
    numerator = scalar_t(0)
    weight_sum = scalar_t(0)
    for k in range(int(counts[i])):
        j = neighbors[offsets[i] + offset_t(k)]
        displacement = computeDistanceVec(positions[i], fluid_x[j], domain)
        weight = masses[j] / rho[j] * sphKernel_(displacement, supports[i], kernel)
        head = pressure[j] + rho[j] * wp.dot(gravity[0], displacement)
        numerator += weight * wp.max(head, scalar_t(0))
        weight_sum += weight
    wall_pressure[i] = numerator / wp.max(weight_sum, scalar_t(0.1) * gamma[i])


def reconstruct_gpusph_vertices(fluid, vertices, config, adjacency, *, gamma, gravity, sound_speed):
    """GPUSPH's hydrostatic pressure gather and Shepard floor at wall vertices.

    The inverse is the tank's isothermal EOS. Geometry, search and W use the
    same analytic wall rows and Warp Core operators as the Ferrand benchmark.
    """
    from warpSPHCore.autograd.stream import torchWarpStream

    pressure = torch.empty_like(vertices.densities)
    with torchWarpStream(fluid.positions.device):
        wp.launch(_gpusph_vertex_pressure, dim=len(vertices.positions), device=str(fluid.positions.device),
                  inputs=(wp.from_torch(vertices.positions, dtype=vec2), wp.from_torch(vertices.supports),
                          wp.from_torch(gamma), wp.from_torch(fluid.positions, dtype=vec2),
                          wp.from_torch(fluid.masses), wp.from_torch(fluid.densities),
                          wp.from_torch(fluid.pressures), wp.from_torch(adjacency.edgeOffsets),
                          wp.from_torch(adjacency.numNeighbors), wp.from_torch(adjacency.paddedJ),
                          domain_view(config.domain, wp.get_device(str(fluid.positions.device)), 2),
                          int(config.kernel.value), wp.from_torch(gravity, dtype=vec2)),
                  outputs=(wp.from_torch(pressure),))
    return FerrandVertices(vertices.densities + pressure / sound_speed**2, pressure,
                            torch.zeros_like(vertices.positions))


def ferrand_pressure(fluid, config, fluid_adjacency, boundary, vertices, endpoints, gravity, *, reconstruct=None):
    """Eq. (28) split into fluid, vertex and analytic segment accelerations."""
    to_wall = buildVerletList(vertices, config.domain, referenceParticles=fluid, backend='warp')
    to_fluid = buildVerletList(fluid, config.domain, referenceParticles=vertices, backend='warp')
    if reconstruct is None:
        values = reconstruct_ferrand_vertices(fluid, vertices, config, to_wall, viscosity=0.,
                                              body_acceleration=gravity)
    else:
        values = reconstruct(fluid, vertices, config, to_wall)
    surface = evaluate_reference('ferrand', fluid, config, boundary, viscosity=0.,
                                 ferrand_faces=values.faces(endpoints))
    particle = ferrand_pair_acceleration(fluid, config, fluid_adjacency, surface.gamma)
    vertex = ferrand_pair_acceleration(fluid, config, to_fluid, surface.gamma,
                                       vertices=vertices, values=values)
    return surface.gamma, particle, vertex, surface.pressure


def evaluate_ferrand_vertex_terms(fluid, vertices, values, config, adjacency, gamma, *, viscosity):
    """Frozen Ferrand pair contribution from half-mass stationary planar vertices.

    `vertices` is the caller's planar half-mass cloud with boundary kinds.
    Use a Core gather list from fluid to vertices. `values` holds the current
    reconstructed vertex pressure and density. The caller adds the segment
    and the gamma-renormalized fluid-only terms if evaluating the full RHS.
    The viscosity shares Core Brookshaw's small denominator regularization.
    """
    pressure = ferrand_pair_acceleration(fluid, config, adjacency, gamma, vertices=vertices, values=values)
    vertices = replace(vertices, densities=values.density)
    wall_velocity = torch.zeros_like(vertices.positions)
    props = OperationProperties(config.kernel, WarpOperation.Divergence, gradientMode=GradientScheme.Difference,
                                operationMode=OperationDirection.BoundaryToFluid)
    divergence = warpOperation(fluid, props, config.domain, queryValues=fluid.velocities,
                               referenceValues=wall_velocity, adjacency=adjacency,
                               referenceParticles=vertices, consistentDivergence=True)
    density_rate = -(fluid.densities / gamma) * divergence.squeeze(dim=-1)
    props = replace(props, operation=WarpOperation.Laplacian, laplacianMode=LaplacianScheme.Brookshaw)
    volume_laplacian = warpOperation(fluid, props, config.domain, queryValues=fluid.velocities,
                                     referenceValues=wall_velocity, adjacency=adjacency,
                                     referenceParticles=vertices)
    mass_laplacian = warpOperation(fluid, props, config.domain, queryValues=fluid.velocities,
                                   referenceValues=wall_velocity, adjacency=adjacency,
                                   referenceParticles=vertices, queryVolumes=fluid.masses,
                                   referenceVolumes=vertices.masses)
    # (mu_i + mu_j) V_j / rho_i with mu = nu rho, split across two
    # Core Brookshaw calls using V_j and m_j respectively.
    momentum_rate = (.5 * viscosity / gamma)[:, None] * (
        volume_laplacian + mass_laplacian / fluid.densities[:, None])
    return ReferenceWallTerms(gamma, pressure, density_rate, momentum_rate)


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
             active_face: wp.array2d(dtype=wp.bool),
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
                if exposed & (1 << side) and active_face[element, side]:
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
        active = ferrand_faces.active
        if active is None:
            active = torch.ones(shape, dtype=torch.bool, device=wp.device_to_torch(device))
        inputs = (kernel, viscosity, *fields,
                  array_view(ferrand_faces.density, scalar_t, shape, 'Ferrand face density', device),
                  array_view(ferrand_faces.pressure, scalar_t, shape, 'Ferrand face pressure', device),
                  array_view(ferrand_faces.shear_stress, scalar_t, (*shape, 2), 'Ferrand face stress', device).view(vec2),
                  array_view(active, wp.bool, shape, 'Ferrand physical face flag', device))
    else:
        raise ValueError('Choose chiron with sound_speed, or ferrand with its complete face traces.')

    terms = ReferenceWallTerms(torch.empty_like(state.densities), torch.empty_like(state.velocities),
                               torch.empty_like(state.densities), torch.empty_like(state.velocities))
    boundary.evaluate({'triangles': operation}, state.positions, state.supports, config.domain,
                      inputs=inputs, outputs=(wp.from_torch(terms.gamma), wp.from_torch(terms.pressure, dtype=vec2),
                                             wp.from_torch(terms.density_rate), wp.from_torch(terms.viscosity, dtype=vec2)))
    return terms
