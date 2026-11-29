"""Rigid bodies in a (periodic) domain: the entry point for analytic wall terms.

A body keeps its reference geometry in body coordinates, with the origin at its
centre of mass, and a frame: centre c, orientation theta, linear velocity v and
angular velocity omega. Its world geometry is c + R(theta) x for every reference
point x, as for warpSPH's rigid particle bodies. A fixed wall is a body that
never moves (zero velocity); a wall authored in world coordinates is a fixed
body at the zero pose and its world geometry equals its reference geometry.

Bodies of one geometry kind are merged into one world geometry, so a single
search serves all of them; each element remembers its body. Periodic axes are
properties of the domain: queries are wrapped into it and elements are imaged
by whole periods. Nothing is expressed in a body frame per query.
"""
import math
from functools import lru_cache
from numbers import Real

import warp as wp

from .fluxbridge.geometry import Geometry, require_geometry
from .fluxbridge.device_buffers import require_array
from .fluxbridge._static_array import static_array


class Body:
    """Reference geometry in body coordinates and its initial frame.

    ``centre`` and ``orientation`` are the initial pose; ``moving`` bodies take
    new poses and velocities from :meth:`BodySet.update_device`. A body that is
    not moving keeps its initial pose and has zero velocity.
    """
    def __init__(self, geometry, *, centre=(0., 0.), orientation=0., moving=False):
        require_geometry(geometry)
        if geometry.dimension != 2 or geometry.measure != 'volume':
            raise NotImplementedError('bodies are 2D triangle areas, polygon domains or discs')
        if type(moving) is not bool:
            raise ValueError('moving is static metadata')
        values = (*centre, orientation) if isinstance(centre, (tuple, list)) and len(centre) == 2 else None
        if values is None or any(not isinstance(v, Real) or isinstance(v, bool) or not math.isfinite(v) for v in values):
            raise ValueError('the initial pose is a finite centre (x, y) and orientation')
        self.geometry = geometry
        self.centre = (float(centre[0]), float(centre[1]))
        self.orientation = float(orientation)
        self.moving = moving

    @property
    def kind(self):
        g = self.geometry
        if getattr(g, 'is_discs', False):
            return 'discs'
        return 'edges' if getattr(g, 'boundary_edges', False) else 'triangles'


@lru_cache(None)
def _kernels(precision):
    from warpSPHCore.math.wp_distance import project_mod
    real = getattr(wp, precision)

    @wp.kernel(module='unique', enable_backward=False)
    def set_pose(body: int, x: real, y: real, angle: real, poses: wp.array2d(dtype=real)):
        poses[body, 0] = x
        poses[body, 1] = y
        poses[body, 2] = angle

    @wp.kernel(module='unique', enable_backward=False)
    def scatter(rows: wp.array(dtype=int), poses: wp.array2d(dtype=real), velocities: wp.array2d(dtype=real),
                pose: wp.array2d(dtype=real), velocity: wp.array2d(dtype=real)):
        i = wp.tid()
        for j in range(3):
            pose[rows[i], j] = poses[i, j]
            velocity[rows[i], j] = velocities[i, j]

    @wp.kernel(module='unique', enable_backward=False)
    def scatter_velocity(rows: wp.array(dtype=int), velocities: wp.array2d(dtype=real), velocity: wp.array2d(dtype=real)):
        i = wp.tid()
        for j in range(3):
            velocity[rows[i], j] = velocities[i, j]

    @wp.kernel(module='unique', enable_backward=False)
    def frames(pose: wp.array2d(dtype=real), velocity: wp.array2d(dtype=real),
               low: wp.array(dtype=real), high: wp.array(dtype=real), periodic: wp.array(dtype=bool),
               centres: wp.array2d(dtype=real), rotations: wp.array3d(dtype=real),
               linear: wp.array2d(dtype=real), angular: wp.array(dtype=real), status: wp.array(dtype=int)):
        b = wp.tid()
        valid = bool(True)
        for j in range(3):
            valid = valid and wp.isfinite(pose[b, j]) and wp.isfinite(velocity[b, j])
        if not valid:
            wp.atomic_max(status, 0, 4)
        for axis in range(2):
            value = pose[b, axis]
            if periodic[axis]:
                value = project_mod(value, low[axis], high[axis])
            centres[b, axis] = value
            linear[b, axis] = velocity[b, axis]
        angular[b] = velocity[b, 2]
        c, s = wp.cos(pose[b, 2]), wp.sin(pose[b, 2])
        rotations[b, 0, 0] = c
        rotations[b, 0, 1] = -s
        rotations[b, 1, 0] = s
        rotations[b, 1, 1] = c

    @wp.kernel(module='unique', enable_backward=False)
    def vertices(local: wp.array3d(dtype=real), owner: wp.array(dtype=int), centres: wp.array2d(dtype=real),
                 rotations: wp.array3d(dtype=real), world: wp.array3d(dtype=real)):
        e, k = wp.tid()
        b = owner[e]
        x, y = local[e, k, 0], local[e, k, 1]
        world[e, k, 0] = centres[b, 0] + (rotations[b, 0, 0]*x + rotations[b, 0, 1]*y)
        world[e, k, 1] = centres[b, 1] + (rotations[b, 1, 0]*x + rotations[b, 1, 1]*y)

    @wp.kernel(module='unique', enable_backward=False)
    def points(local: wp.array2d(dtype=real), owner: wp.array(dtype=int), centres: wp.array2d(dtype=real),
               rotations: wp.array3d(dtype=real), world: wp.array2d(dtype=real)):
        e = wp.tid()
        b = owner[e]
        x, y = local[e, 0], local[e, 1]
        world[e, 0] = centres[b, 0] + (rotations[b, 0, 0]*x + rotations[b, 0, 1]*y)
        world[e, 1] = centres[b, 1] + (rotations[b, 1, 0]*x + rotations[b, 1, 1]*y)

    @wp.kernel(module='unique', enable_backward=False)
    def disc_reference(centres: wp.array(dtype=wp.types.vector(3, real)), radii: wp.array(dtype=real), first: int,
                       local: wp.array2d(dtype=real), local_radii: wp.array(dtype=real)):
        e = wp.tid()
        local[first + e, 0] = centres[e][0]
        local[first + e, 1] = centres[e][1]
        local_radii[first + e] = radii[e]

    @wp.kernel(module='unique', enable_backward=False)
    def offset_sides(sides: wp.array(dtype=int), first: int, offset: int, out: wp.array(dtype=int)):
        i = wp.tid()
        out[first + i] = sides[i] + offset

    return locals()


class _Group:
    """One merged world geometry, its reference arrays and element owners."""

    def __init__(self, kind, members, bodies, real, device):
        self.kind = kind
        self.bodies = tuple(members)
        self.moving = any(bodies[b].moving for b in members)
        geometries = [bodies[b].geometry for b in members]
        counts = [g.element_count for g in geometries]
        self.element_count = sum(counts)
        owner = [b for b, count in zip(members, counts) for _ in range(count)]
        self.owner = static_array(owner, dtype=wp.int32, device=device)
        self.first = tuple(sum(counts[:i]) for i in range(len(counts)))
        k = _kernels(geometries[0].precision)
        if kind == 'discs':
            self.local = wp.empty((self.element_count, 2), dtype=real, device=device)
            self.radii = wp.empty(self.element_count, dtype=real, device=device)
            for g, first in zip(geometries, self.first):
                if g.element_count:
                    wp.launch(k['disc_reference'], g.element_count, [g.centers, g.radii, first, self.local, self.radii],
                              device=device)
            self.world = wp.empty_like(self.local)
        else:
            self.local = wp.empty((self.element_count, *geometries[0].elements.shape[1:]), dtype=real, device=device)
            for g, first in zip(geometries, self.first):
                wp.copy(self.local, g.elements, dest_offset=first*g.elements.shape[1]*2, count=g.elements.size)
            self.world = wp.empty_like(self.local)
        self.sides = None
        if kind == 'triangles' and geometries[0].boundary_sides is not None:
            sizes = [g.boundary_sides.size for g in geometries]
            self.sides = wp.empty(sum(sizes), dtype=wp.int32, device=device)
            for g, first, start in zip(geometries, self.first, (sum(sizes[:i]) for i in range(len(sizes)))):
                wp.launch(k['offset_sides'], g.boundary_sides.size, [g.boundary_sides, start, 3*first, self.sides],
                          device=device)
        # Per body: first feature row in this group (edges/discs: elements,
        # triangles: authored sides), so contact reports body-local rows.
        first_feature = [0]*len(bodies)
        offset = 0
        for b, g in zip(members, geometries):
            first_feature[b] = offset
            offset += g.boundary_sides.size if self.sides is not None else g.element_count
        self.body_first = static_array(first_feature, dtype=wp.int32, device=device)
        ranges = [[0, 0] for _ in bodies]
        for b, first, count in zip(members, self.first, counts):
            ranges[b] = [first, first + count]
        self.ranges = static_array(ranges, dtype=wp.int32, device=device)
        self.members = static_array(list(members), dtype=wp.int32, device=device)
        self.source = geometries[0]

    def transform(self, centres, rotations):
        k = _kernels(self.source.precision)
        device = self.local.device
        if not self.element_count:
            return
        if self.kind == 'discs':
            wp.launch(k['points'], self.element_count, [self.local, self.owner, centres, rotations, self.world], device=device)
        else:
            wp.launch(k['vertices'], self.local.shape[:2], [self.local, self.owner, centres, rotations, self.world],
                      device=device)

    def build(self):
        g = self.source
        if self.kind == 'discs':
            self.geometry = Geometry.discs(self.world, self.radii, solid=g.solid)
        elif self.kind == 'edges':
            self.geometry = Geometry.polygon(self.world, solid=g.solid, periodic_seams=g.periodic_seams)
        else:
            self.geometry = Geometry(self.world, 2, boundary_sides=self.sides, periodic_seams=g.periodic_seams)

    def update(self):
        if self.kind == 'discs':
            self.geometry.update_device(self.world, self.radii)
        else:
            self.geometry.update_device(self.world)


def _group_key(body, index):
    g = body.geometry
    kind = body.kind
    # Authored periodic cuts and a circular cavity are single-body geometries.
    if getattr(g, 'periodic_seams', None) is not None or (kind == 'discs' and g.solid == 'outside'):
        return (kind, 'single', index)
    if kind == 'triangles':
        return (kind, g.boundary_sides is not None)
    return (kind, g.solid)


class BodySet:
    """Bodies sharing one particle domain.

    ``domain_min`` and ``domain_max`` are typed (2,) device arrays and
    ``periodic`` is a static pair of bools. Poses are (x, y, theta) and
    velocities (vx, vy, omega) about each body's centre of mass.
    """
    def __init__(self, bodies, *, domain_min, domain_max, periodic=(False, False)):
        bodies = tuple(bodies)
        if not bodies or any(not isinstance(b, Body) for b in bodies):
            raise ValueError('a body set requires a nonempty sequence of Body objects')
        if not isinstance(periodic, (tuple, list)) or len(periodic) != 2 or any(type(p) is not bool for p in periodic):
            raise ValueError('periodic is a static pair of bools')
        first = bodies[0].geometry
        self.precision, self.device = first.precision, first.device
        if any(b.geometry.precision != self.precision or b.geometry.device != self.device for b in bodies):
            raise ValueError('bodies must share precision and device')
        self.real = getattr(wp, self.precision)
        require_array(domain_min, (2,), self.real, self.device, 'domain minimum')
        require_array(domain_max, (2,), self.real, self.device, 'domain maximum')
        self.bodies = bodies
        self.count = len(bodies)
        self.periodic = tuple(periodic)
        self.domain_min, self.domain_max = domain_min, domain_max
        self.periodic_flags = static_array(list(periodic), dtype=wp.bool, device=self.device)
        self.moving = tuple(i for i, b in enumerate(bodies) if b.moving)
        self._moving_rows = static_array(list(self.moving), dtype=wp.int32, device=self.device)
        kw = dict(dtype=self.real, device=self.device)
        self.poses = wp.zeros((self.count, 3), **kw)
        self.velocities = wp.zeros((self.count, 3), **kw)
        self.centres = wp.empty((self.count, 2), **kw)
        self.rotations = wp.empty((self.count, 2, 2), **kw)
        self.linear = wp.empty((self.count, 2), **kw)
        self.angular = wp.empty(self.count, **kw)
        self.status = wp.zeros(1, dtype=wp.int32, device=self.device)
        k = _kernels(self.precision)
        for i, b in enumerate(bodies):
            wp.launch(k['set_pose'], 1, [i, self.real(b.centre[0]), self.real(b.centre[1]),
                                         self.real(b.orientation), self.poses], device=self.device)
        self._frames()
        keys = {}
        for i, b in enumerate(bodies):
            keys.setdefault(_group_key(b, i), []).append(i)
        if any(b.moving and getattr(b.geometry, 'periodic_seams', None) is not None for b in bodies):
            raise NotImplementedError('an authored spanning tile is a fixed body')
        exterior = [i for i, b in enumerate(bodies) if b.kind == 'discs' and b.geometry.solid == 'outside']
        if exterior and any(i != exterior[0] and getattr(b.geometry, 'solid', 'inside') == 'outside'
                            for i, b in enumerate(bodies)):
            raise ValueError('a circular cavity can contain only bounded inner solids')
        if exterior and any(periodic):
            raise NotImplementedError('a circular cavity requires a nonperiodic domain')
        self.groups = tuple(_Group(key[0], members, bodies, self.real, self.device) for key, members in keys.items())
        for group in self.groups:
            group.transform(self.centres, self.rotations)
            group.build()
        self.revision = 0

    def _frames(self):
        self.status.zero_()
        wp.launch(_kernels(self.precision)['frames'], self.count, [
            self.poses, self.velocities, self.domain_min, self.domain_max, self.periodic_flags,
            self.centres, self.rotations, self.linear, self.angular, self.status], device=self.device)

    def update_device(self, poses, velocities):
        """Move the moving bodies: (M,3) poses and velocities, in body order.

        Their world geometry is rewritten from the reference geometry; fixed
        bodies are untouched. Evaluators follow on their next update_device.
        """
        m = len(self.moving)
        if not m:
            raise ValueError('this body set has no moving bodies')
        require_array(poses, (m, 3), self.real, self.device, 'body poses', contiguous=False)
        require_array(velocities, (m, 3), self.real, self.device, 'body velocities', contiguous=False)
        wp.launch(_kernels(self.precision)['scatter'], m, [self._moving_rows, poses, velocities,
                                                          self.poses, self.velocities], device=self.device)
        self._frames()
        for group in self.groups:
            if group.moving:
                group.transform(self.centres, self.rotations)
                group.update()
        self.revision += 1
        return self

    def update_velocities_device(self, velocities):
        """Set the moving bodies' (M,3) velocities at their current poses.

        World geometry and the revision are unchanged, so evaluators keep their
        terms; rigid actions and the next contact read the new velocities.
        """
        m = len(self.moving)
        if not m:
            raise ValueError('this body set has no moving bodies')
        require_array(velocities, (m, 3), self.real, self.device, 'body velocities', contiguous=False)
        wp.launch(_kernels(self.precision)['scatter_velocity'], m, [self._moving_rows, velocities, self.velocities],
                  device=self.device)
        self._frames()
        return self

    def check(self):
        """Explicit diagnostic: nonfinite poses or velocities."""
        if int(self.status.numpy()[0]):
            raise ValueError('nonfinite body pose or velocity')
        for group in self.groups:
            group.geometry.check()
        return self
