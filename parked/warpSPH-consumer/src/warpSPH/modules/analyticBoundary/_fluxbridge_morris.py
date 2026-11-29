"""Discrete Morris no-slip closure on rigid analytic bodies and its reaction.

The fluid closure blends the discrete fluid-neighbour complement with the
body set's rigid Morris rows (total occupancy, first moments, second normal
moment of the contact-selected body). Physical controls are launch arguments.
"""
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import warp as wp


@lru_cache(None)
def kernels(precision, kernel):
    from warpSPHCore import KernelFunctions
    from warpSPHCore.kernels.eval_kernel import eval_C_d, eval_dkdq, eval_k
    from warpSPHCore.type_config import offset_t
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d
    vec3 = wp.vec3 if precision == 'float32' else wp.vec3d
    # Fluid pairs use Core's kernel, compiled at the solver's precision.
    core_kernels = {'w2': KernelFunctions.Wendland2, 'w4': KernelFunctions.Wendland4, 'w6': KernelFunctions.Wendland6}
    if kernel not in core_kernels:
        raise NotImplementedError(f'rigid Morris closure supports {sorted(core_kernels)}')
    core_kernel = core_kernels[kernel].value

    @wp.func
    def add(value: real, total: real, error: real):
        updated = total+value
        if wp.abs(total) >= wp.abs(value):
            error += (total-updated)+value
        else:
            error += (value-updated)+total
        return updated, error

    @wp.kernel(module='unique', enable_backward=False)
    def guard(offsets: Any, neighbors: Any, counts: wp.array(dtype=int), kinds: wp.array(dtype=int),
              contact: wp.array(dtype=int), normals: wp.array(dtype=vec3), bodies: int, status: wp.array(dtype=int)):
        i = wp.tid()
        start = offsets[i]
        if (start < 0 or counts[i] < 0 or start+offset_t(counts[i]) > offset_t(neighbors.shape[0])
                or contact[i] < -1 or contact[i] >= bodies):
            wp.atomic_max(status, 0, 12)
        normal = vec(normals[i][0], normals[i][1])
        if contact[i] >= 0 and kinds[i] == 0 and wp.abs(wp.dot(normal, normal)-real(1.)) > real(1.e-5):
            wp.atomic_max(status, 0, 12)

    @wp.func
    def closure(qi: int, positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
                contact: wp.array(dtype=int), distance: wp.array(dtype=real), spacing: real, normals: wp.array(dtype=vec3),
                velocity: wp.array2d(dtype=real), body_velocity: wp.array2d(dtype=real), centers: wp.array2d(dtype=real),
                angular_velocity: wp.array(dtype=real), density: wp.array(dtype=real), mass: wp.array(dtype=real),
                viscosity: real, cal: real, fluid_acceleration: wp.array2d(dtype=real), kinds: wp.array(dtype=int),
                fluid_offsets: Any, fluid_neighbors: Any, fluid_counts: wp.array(dtype=int), image: vec3,
                qmin: wp.array(dtype=real), qmax: wp.array(dtype=real), periodic: wp.array(dtype=bool),
                rest_density: real, packing: real, lattice_factor: real, terms: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        result = vec(real(0.))
        b = contact[qi]
        if status[0] != 0 or kinds[qi] != 0 or b < 0 or viscosity == real(0.) or mass[qi] == real(0.):
            return result
        # The contact selects the same source image as the moments. Its signed
        # distance determines positive-measure support directly.
        if distance[qi] >= supports[qi]:
            return result
        wall_cover = lattice_factor*terms[qi, 0]
        normal = vec(normals[qi][0], normals[qi][1])
        d = wp.max(distance[qi], real(.25)*spacing)
        h = supports[qi]
        S0 = real(0.)
        S1 = real(0.)
        S2 = real(0.)
        e0 = real(0.)
        e1 = real(0.)
        e2 = real(0.)
        first = vec(real(0.))
        first_error = vec(real(0.))
        cover = wall_cover
        cover_error = real(0.)
        self_seen = bool(False)
        start = fluid_offsets[qi]
        for index in range(fluid_counts[qi]):
            neighbor = fluid_neighbors[start+offset_t(index)]
            if neighbor < 0 or wp.int64(neighbor) >= wp.int64(kinds.shape[0]):
                wp.atomic_max(status, 0, 12)
                continue
            j = wp.int32(neighbor)
            if kinds[j] != 0:
                continue
            if j == qi:
                if self_seen:
                    wp.atomic_max(status, 0, 12)
                self_seen = True
                continue
            delta = positions[j]-positions[qi]
            for axis in range(2):
                if periodic[axis]:
                    length = qmax[axis]-qmin[axis]
                    delta[axis] -= length*wp.round(delta[axis]/length)
            r2 = delta[0]*delta[0]+delta[1]*delta[1]
            r = wp.sqrt(r2)/h
            if r >= real(1.):
                continue
            norm = eval_C_d(2, wp.static(core_kernel))
            shape = norm*eval_k(r, 2, wp.static(core_kernel))
            K = norm*eval_dkdq(r, 2, wp.static(core_kernel))*r/(h*h*(r2+real(.0025)*h*h))
            apparent = mass[j]/density[j]
            pair_weight = apparent*(density[qi]+density[j])/(real(2.)*density[qi])*K
            s = d+delta[0]*normal[0]+delta[1]*normal[1]
            S0, e0 = add(pair_weight, S0, e0)
            S1, e1 = add(pair_weight*s, S1, e1)
            S2, e2 = add(pair_weight*s*s, S2, e2)
            for axis in range(2):
                value, error = add(-pair_weight*delta[axis], first[axis], first_error[axis])
                first[axis] = value
                first_error[axis] = error
            cover, cover_error = add(apparent*shape/(h*h), cover, cover_error)
        self_shape = eval_C_d(2, wp.static(core_kernel))*eval_k(real(0.), 2, wp.static(core_kernel))
        cover += cover_error+mass[qi]/density[qi]*self_shape/(h*h)
        G = (S0+e0)-(S1+e1)/d
        H = real(.5)*(-cal-(S2+e2)+d*(S1+e1))
        blend = wp.clamp((cover-real(.92))/real(.05), real(0.), real(1.))
        first += first_error
        if blend < real(1.):
            geometric = lattice_factor*vec3(terms[qi, 1], terms[qi, 2], terms[qi, 3])
            first_geometric = vec(geometric[0], geometric[1])
            normal_first = wp.dot(normal, first_geometric)
            G = blend*G+(real(1.)-blend)*normal_first/d
            H = blend*H+(real(1.)-blend)*real(.5)*(geometric[2]+d*normal_first)
            first = blend*first+(real(1.)-blend)*first_geometric
        ratio = real(2.)*packing*rest_density/(density[qi]*cal)
        denominator = real(1.)+ratio*H
        if wp.abs(denominator) <= real(wp.static(64.*(2.**-23 if precision == 'float32' else 2.**-52)))*(real(1.)+wp.abs(ratio*H)):
            wp.atomic_max(status, 0, 6)
            return result
        relative = vec(velocity[qi, 0]-body_velocity[b, 0], velocity[qi, 1]-body_velocity[b, 1])
        beta = real(2.)*viscosity*packing*rest_density/density[qi]
        omega = angular_velocity[b]
        lever = vec(positions[qi][0]-centers[b, 0]-image[0], positions[qi][1]-centers[b, 1]-image[1])
        relative -= omega*vec(-lever[1], lever[0])
        rotation = beta*omega*vec(-first[1], first[0])
        fluid = vec(fluid_acceleration[qi, 0], fluid_acceleration[qi, 1])
        if viscosity > real(0.):
            result = -(beta*G*relative+ratio*H*fluid+rotation)/denominator
        return result

    @wp.kernel(module='unique', enable_backward=False)
    def point(positions: wp.array(dtype=vec3), supports: wp.array(dtype=real),
              contact: wp.array(dtype=int), distance: wp.array(dtype=real), spacing: real, normals: wp.array(dtype=vec3),
              velocity: wp.array2d(dtype=real), body_velocity: wp.array2d(dtype=real), centers: wp.array2d(dtype=real),
              angular_velocity: wp.array(dtype=real), density: wp.array(dtype=real), mass: wp.array(dtype=real),
              nu: real, calibration: real, lattice: wp.array(dtype=real), fluid_acceleration: wp.array2d(dtype=real), kinds: wp.array(dtype=int),
              fluid_offsets: Any, fluid_neighbors: Any, fluid_counts: wp.array(dtype=int), contact_shift: wp.array(dtype=vec3),
              qmin: wp.array(dtype=real), qmax: wp.array(dtype=real), periodic: wp.array(dtype=bool),
              rest_density: real, packing: real, terms: wp.array2d(dtype=real), selected_body: int,
              force: wp.array2d(dtype=real), body_load: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        qi = wp.tid()
        if selected_body != contact[qi]:
            return
        if calibration < real(0):
            calibration = -calibration*lattice[0]
        image = contact_shift[qi]
        a = closure(qi, positions, supports, contact, distance, spacing, normals, velocity, body_velocity, centers,
                    angular_velocity, density, mass, nu, calibration, fluid_acceleration, kinds, fluid_offsets,
                    fluid_neighbors, fluid_counts, image, qmin, qmax, periodic, rest_density, packing*lattice[0], lattice[0], terms, status)
        force[qi, 0] = a[0]
        force[qi, 1] = a[1]
        b = contact[qi]
        if status[0] == 0 and (a[0] != real(0.) or a[1] != real(0.)):
            reaction = -mass[qi]*a
            x = positions[qi]-image
            rx, ry = x[0]-centers[b, 0], x[1]-centers[b, 1]
            wp.atomic_add(body_load, b, 0, reaction[0])
            wp.atomic_add(body_load, b, 1, reaction[1])
            wp.atomic_add(body_load, b, 2, rx*reaction[1]-ry*reaction[0])

    @wp.kernel(enable_backward=False)
    def finite(array: wp.array(dtype=real), status: wp.array(dtype=int), positive: bool, nonnegative: bool):
        value = array[wp.tid()]
        if not wp.isfinite(value) or (positive and value <= real(0.)) or (nonnegative and value < real(0.)):
            wp.atomic_max(status, 0, 12)

    @wp.kernel(enable_backward=False)
    def gate(array: wp.array(dtype=real), status: wp.array(dtype=int)):
        if status[0] != 0:
            array[wp.tid()] = real(wp.nan)

    return SimpleNamespace(**locals())


def apply_rigid(wall, state, fluid_acceleration, adjacency):
    """Apply the fluid closure and reaction using the body set's rigid Morris rows."""
    from .fluxbridgeDevice import wall_kernel_name

    k = kernels(wall.precision, wall_kernel_name(wall.config.kernel))
    device, n = wall.device, wall.n
    status = wall.status
    force, reaction = wall.outputs['viscosity'], wall._rigid_viscosity
    reaction.zero_()
    force.zero_()
    if not n:
        return force
    velocity, density, mass, kinds, supports, fluid = (wp.from_torch(t) for t in (
        state.velocities, state.densities, state.masses, state.kinds, state.supports, fluid_acceleration))
    offsets, neighbors, counts = (wp.from_torch(t) for t in (
        adjacency.edgeOffsets, adjacency.paddedJ, adjacency.numNeighbors))
    c, bodies = wall.evaluator.contact, wall.bodies
    for array in (velocity, density, mass, fluid):
        flat = array.reshape((array.size,))
        wp.launch(k.finite, array.size, [flat, status, array is density, array is mass], device=device)
    wp.launch(k.guard, n, [offsets, neighbors, counts, kinds, c.body, c.normal, bodies.count, status], device=device)
    lo, hi, periodic = wall.domain
    rows = wall._morris_rows
    real = k.real
    for body in range(bodies.count):
        wall.evaluator.rigid_morris_device(rows, body=body, packing=wall.wm, include_selected_occupancy=False)
        wp.launch(k.point, n, [wall.evaluator.queries, supports, c.body, c.distance, real(wall.spacing), c.normal,
            velocity, bodies.linear, bodies.centres, bodies.angular, density, mass, real(wall.nu),
            real(wall.calibration), wall.terms.lattice, fluid, kinds, offsets, neighbors, counts, c.image, lo, hi, periodic,
            real(wall.scheme.fluid.restDensity), real(wall.wm), rows, body, force, reaction, status], device=device)
    for array in (force, reaction):
        output = array.reshape((array.size,))
        wp.launch(k.finite, array.size, [output, status, False, False], device=device)
    for array in (force, reaction):
        wp.launch(k.gate, array.size, [array.reshape((array.size,)), status], device=device)
    return force
