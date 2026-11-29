"""Evaluator(BodySet, terms): named analytic wall terms per query.

Terms are evaluated on the body set's world geometry and returned by name as
Warp views (``evaluator[name]``), never by column offset. Each world geometry
has one search, sized like Core's particle CSR. Unsupported term, geometry
and kernel combinations are rejected at construction.

Status: every launch and action joins its device status into one sticky
status. Call :meth:`Evaluator.check` once per step at a fixed point; it raises
the decoded message. Outputs of a failed launch are NaN until then.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from .bodies import BodySet
from .fluxbridge.contract import KERNELS, Request, monomials
from .fluxbridge.device_buffers import reject_output_overlap, require_array
from .fluxbridge._resident_search import IMAGE_OVERFLOW

_Z = (0, 0)

# Name -> requests, in component order. Moments are about the query point,
# derivatives are kernel derivatives; units follow the request scales.
TERMS = {
    'occupancy': (Request(_Z),),
    'gradient': tuple(Request(_Z, (j,)) for j in range(2)),
    'hessian': (Request(_Z, (0, 0)), Request(_Z, (0, 1)), Request(_Z, (1, 1))),
    'first_moment_gradient': tuple(Request(a, (j,)) for a in ((1, 0), (0, 1)) for j in range(2)),
    'cone_gradient': tuple(Request(_Z, (j,), 'cone') for j in range(2)),
    'support': (Request(_Z, profile='support'),),
    'power5_gradient': tuple(Request(_Z, (j,), 'kernel_power5') for j in range(2)),
    'alpha_viscosity': tuple(Request(a, profile='viscosity_alpha') for a in monomials(2, 2) if sum(a) == 2),
    'alpha_viscosity_moments': tuple(Request(a, profile='viscosity_alpha') for a in monomials(2, 4) if sum(a) >= 2),
    'morris': (Request(_Z, profile='viscosity_morris'),),
    'morris_moments': tuple(Request(a, profile='viscosity_morris') for a in monomials(2, 2)),
}


# Actions with their own inputs; prepared only when requested.
ACTIONS = ('body_terms', 'contact', 'sector_area', 'directional_speed', 'rigid_gradient', 'rigid_moments', 'rigid_morris')
RIGID_ACTIONS = ('rigid_gradient', 'rigid_moments', 'rigid_morris')


def components(name):
    """The requests behind a term, in its component order."""
    return TERMS[name]


@lru_cache(None)
def _kernels(precision):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    @wp.kernel(module='unique', enable_backward=False)
    def pack(world: wp.array2d(dtype=real), out: wp.array(dtype=vec)):
        i = wp.tid()
        out[i] = vec(world[i, 0], world[i, 1], real(0.))

    @wp.kernel(module='unique', enable_backward=False)
    def add(source: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        i, j = wp.tid()
        out[i, j] += source[i, j]

    @wp.kernel(module='unique', enable_backward=False)
    def same_domain(grid_min: wp.array(dtype=real), grid_max: wp.array(dtype=real), grid_flags: wp.array(dtype=bool),
                    low: wp.array(dtype=real), high: wp.array(dtype=real), flags: wp.array(dtype=bool),
                    status: wp.array(dtype=int)):
        j = wp.tid()
        if grid_min[j] != low[j] or grid_max[j] != high[j] or grid_flags[j] != flags[j]:
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def join(source: wp.array(dtype=int), status: wp.array(dtype=int)):
        if status[0] == 0:
            status[0] = source[0]

    @wp.kernel(module='unique', enable_backward=False)
    def finite(out: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        i, j = wp.tid()
        # A failure already recorded keeps its own code.
        if status[0] == 0 and not wp.isfinite(out[i, j]):
            wp.atomic_max(status, 0, 6)

    @wp.kernel(module='unique', enable_backward=False)
    def gate(out: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        i, j = wp.tid()
        if status[0] != 0:
            out[i, j] = real(wp.nan)

    return SimpleNamespace(**locals())


# Device status codes shared by the search, geometry and integral actions.
STATUS = {
    3: 'search entries exceed the int32 index range',
    4: 'nonfinite or ill-conditioned geometry, query, support or body pose',
    5: 'the particle grid, domain or query snapshot does not match the prepared search; update the evaluator',
    6: 'a wall term or physical output evaluated to a nonfinite value',
    12: 'invalid physical wall law inputs',
    7: 'geometry changed after the last evaluator update',
    IMAGE_OVERFLOW: 'periodic image count exceeds the int32 index range',
    10: 'a circular cavity requires a nonperiodic domain',
    11: 'every compact solid must lie within the circular cavity',
}


class Evaluator:
    """Named wall terms of a BodySet for every particle of a Core grid.

    ``particle_grid`` is the current Core compact hash; ``cell_width`` and
    ``support_bound`` are its (1,) device arrays. ``capacity`` is an optional
    Core CapacityPolicy for the search storage. ``actions`` selects from
    ACTIONS; their outputs are allocated here and reused.
    """

    def __init__(self, bodies, terms, *, kernel='w2', particle_grid, cell_width, support_bound, capacity=None,
                 actions=(), body_terms=()):
        from .fluxbridge.evaluate import Batch, Evaluator as GeometryEvaluator
        from .fluxbridge._resident_search import PreparedSearch, _view
        if not isinstance(bodies, BodySet):
            raise ValueError('evaluators take a BodySet')
        terms = tuple(terms)
        unknown = [t for t in terms if t not in TERMS]
        if not terms or unknown or len(set(terms)) != len(terms):
            raise ValueError(f'terms must be distinct names from {sorted(TERMS)}; got {terms}')
        actions = tuple(actions)
        if any(a not in ACTIONS for a in actions) or len(set(actions)) != len(actions):
            raise ValueError(f'actions must be distinct names from {ACTIONS}; got {actions}')
        if 'directional_speed' in actions and 'contact' not in actions:
            raise ValueError('directional speed borrows the contact distance; request contact too')
        if 'rigid_morris' in actions and ('contact' not in actions or 'occupancy' not in terms):
            raise ValueError('rigid Morris moments use the contact selection and the occupancy term')
        from .fluxbridge._world_rigid import RIGID_KERNELS
        if any(a in RIGID_ACTIONS for a in actions) and kernel not in RIGID_KERNELS:
            raise NotImplementedError(f'rigid body actions are implemented for {RIGID_KERNELS}; got {kernel}')
        self.actions = actions
        self._positive_affine = None
        if not isinstance(kernel, str) or kernel not in KERNELS:
            raise ValueError(f'kernel must be one of {KERNELS}')
        self.bodies, self.terms, self.kernel = bodies, terms, kernel
        self.precision, self.device, self.real = bodies.precision, bodies.device, bodies.real
        self.vec = wp.vec3 if self.precision == 'float32' else wp.vec3d
        self.api = _kernels(self.precision)
        self.requests = tuple(r for t in terms for r in TERMS[t])
        self.slices, start = {}, 0
        for t in terms:
            self.slices[t] = (start, start + len(TERMS[t]))
            start += len(TERMS[t])
        self.n = particle_grid.sortedPositions.shape[0]
        kw = dict(device=self.device)
        self.values = wp.zeros((self.n, len(self.requests)), dtype=self.real, **kw)
        self._world_queries = wp.empty(self.n, dtype=self.vec, **kw)
        self.status = wp.zeros(1, dtype=wp.int32, **kw)
        self.failure = wp.zeros(1, dtype=wp.int32, **kw)
        domain_arrays = []
        for name, dtype in (('qMin', self.real), ('qMax', self.real), ('periodicT', wp.bool)):
            value = getattr(particle_grid, name, None)
            if value is None:
                raise ValueError(f'particle grid must supply {name} for the BodySet domain check')
            array = _view(value)
            require_array(array, (2,), dtype, self.device, name)
            domain_arrays.append(array)
        self.grid_domain = tuple(domain_arrays)
        if 'contact' in actions and any(g.kind == 'triangles' and g.sides is None for g in bodies.groups):
            raise NotImplementedError('triangle wall contact requires authored exterior boundary_sides')
        periodic = bodies.periodic_flags if any(bodies.periodic) else None
        self.groups = []
        for i, group in enumerate(bodies.groups):
            search = PreparedSearch(group.geometry, particle_grid=particle_grid, cell_width=cell_width,
                                    support_bound=support_bound, device=self.device, precision=self.precision,
                                    periodic=periodic, domain_max=bodies.domain_max, capacity=capacity,
                                    image_groups=(group.owner, group.members))
            try:
                evaluator = GeometryEvaluator(group.geometry, self.requests, kernel=kernel, precision=self.precision,
                                              device=self.device, search=search)
            except NotImplementedError as error:
                raise NotImplementedError(f'terms {terms} with kernel {kernel} on {group.kind}: {error}') from None
            adjacency = search.workspace(self.n, scales=evaluator.scales, status_source=evaluator.geometry_status,
                                         build_reverse=False)
            shared = self.values if i == 0 else None
            batch = Batch(evaluator, adjacency, _shared_values=shared)
            self.groups.append(SimpleNamespace(group=group, search=search, evaluator=evaluator, batch=batch))
        self.queries = self.groups[0].batch.q
        self.contact = None
        if 'contact' in actions:
            n = self.n
            self.contact = SimpleNamespace(
                distance=wp.empty(n, dtype=self.real, **kw), normal=wp.empty(n, dtype=self.vec, **kw),
                feature=wp.empty(n, dtype=wp.int32, **kw), body=wp.empty(n, dtype=wp.int32, **kw),
                velocity=wp.empty(n, dtype=self.vec, **kw), image=wp.empty(n, dtype=self.vec, **kw),
                solid_support=wp.empty(n, dtype=wp.bool, **kw), status=wp.zeros(1, dtype=wp.int32, **kw))
        if body_terms and 'body_terms' not in actions:
            raise ValueError('body_terms requires the body_terms action')
        if 'body_terms' in actions:
            names = tuple(body_terms)
            if not names or len(set(names)) != len(names) or any(n not in self.slices for n in names):
                raise ValueError('select distinct prepared terms for the body_terms action')
            self._body_slices = {}
            offset = 0
            for name in names:
                end = offset + len(TERMS[name])
                self._body_slices[name] = (offset, end)
                offset = end
            if self.contact is None:
                raise ValueError('body-local wall terms require contact')
            from .fluxbridge._body_rows import body_items
            self._body_values, self._body_items = body_items(self, tuple(r for name in names for r in TERMS[name]))
            self._body_contact = SimpleNamespace(**{name: wp.empty_like(array)
                                                    for name, array in vars(self.contact).items()})
        self._sector = wp.empty(self.n if 'sector_area' in actions else 0, dtype=self.real, **kw)
        self.lanes = 32 if self.device.is_cuda else 1
        if any(a in RIGID_ACTIONS for a in actions):
            from .fluxbridge._world_rigid import plans, ProjectionRows
            for item in self.groups:
                item.plans = plans(item.group.kind, self.precision, kernel, self.device, actions)
                if 'rigid_gradient' in actions:
                    item.projection = ProjectionRows(item, self.n, self.vec)
        self._action_status = wp.zeros(1, dtype=wp.int32, **kw)
        self._revision = bodies.revision
        self._inputs = None
        self._ready = False
        self._contact_ready = False

    def __getitem__(self, name):
        """Named (N,) or (N,k) view of the last launch; components as in TERMS."""
        if name not in self.slices:
            raise KeyError(f'term {name!r} was not prepared; prepared terms are {self.terms}')
        a, b = self.slices[name]
        return self.values[:, a] if b == a + 1 else self.values[:, a:b]

    def update_device(self, world_positions, supports, *, grid_changed=False):
        """Snapshot the particles and rebuild adjacency; follows moved bodies.

        Call after the particle grid and the body set were updated, before
        launch. Nothing updates implicitly.
        """
        require_array(world_positions, (self.n, 2), self.real, self.device, 'world query positions', contiguous=False)
        require_array(supports, (self.n,), self.real, self.device, 'query supports')
        self._ready = False
        self._contact_ready = False
        moved = self._revision != self.bodies.revision
        if self.n:
            wp.launch(self.api.pack, self.n, [world_positions, self._world_queries], device=self.device)
        for item in self.groups:
            if grid_changed or (moved and item.group.moving):
                item.search.rebuild_device()
            item.batch.update_device(self._world_queries, supports)
            if 'rigid_gradient' in self.actions:
                item.projection.update(item)
        self._revision = self.bodies.revision
        self._inputs = (world_positions, supports)
        return self

    def launch(self):
        """Evaluate every prepared term; outputs are NaN if the status is set."""
        if self._inputs is None:
            raise RuntimeError('update the evaluator with current particles before launching')
        api, device = self.api, self.device
        self._contact_ready = False
        self.status.zero_()
        wp.launch(api.same_domain, 2, [*self.grid_domain, self.bodies.domain_min, self.bodies.domain_max,
                  self.bodies.periodic_flags, self.status], device=device)
        wp.launch(api.join, 1, [self.bodies.status, self.status], device=device)
        cavity = [item.group.geometry for item in self.groups
                  if item.group.kind == 'discs' and item.group.geometry.solid == 'outside']
        if cavity:
            from .fluxbridge._device_disc_geometry import validate_cavity
            validate_cavity(cavity[0], [item.group.geometry for item in self.groups
                                        if item.group.geometry is not cavity[0]], self.status)
        for i, item in enumerate(self.groups):
            values = item.batch.launch()
            wp.launch(api.join, 1, [item.batch.status, self.status], device=device)
            if i and self.values.size:
                wp.launch(api.add, self.values.shape, [values, self.values], device=device)
        if 'rigid_gradient' in self.actions and self.n:
            for item in self.groups:
                rows = item.projection
                wp.launch(self._rigid_kernels(item).coefficients, self.n, [
                    *self._rigid_geometry(item), item.plans[0], self.bodies.centres, rows.offsets, self.status,
                    rows.coefficients], device=device)
        if self.values.size:
            wp.launch(api.finite, self.values.shape, [self.values, self.status], device=device)
            wp.launch(api.gate, self.values.shape, [self.values, self.status], device=device)
        wp.launch(api.join, 1, [self.status, self.failure], device=device)
        self._ready = True
        return self

    def _rigid_kernels(self, item):
        from .fluxbridge._world_rigid import kernels
        outside = getattr(item.group.geometry, 'solid', 'inside') == 'outside'
        return kernels(self.precision, item.group.kind, self.kernel, outside, item.search.periodic_images)

    def _rigid_geometry(self, item):
        b, g, ev = item.batch, item.group.geometry, item.evaluator
        edges, discs = item.group.kind == 'edges', item.group.kind == 'discs'
        inputs = [b.q, b.h, b.offsets, b.pe, b.shifts, item.group.owner,
                  g.elements if item.group.kind == 'triangles' else None,
                  ev.facets if edges else None, g.starts if edges else None,
                  g.centers if discs else None, g.radii if discs else None]
        return inputs

    def _rigid_inputs(self, item, gradient):
        inputs = [*self._rigid_geometry(item), item.group.ranges]
        if gradient:
            inputs.append(item.search.periods)
        inputs.append(item.plans[0 if gradient else 1])
        return inputs

    def _body_item(self, body):
        if isinstance(body, bool) or not isinstance(body, int) or not 0 <= body < self.bodies.count:
            raise ValueError('body is a static body index')
        return next(item for item in self.groups if body in item.group.bodies)

    def rigid_gradient_device(self, controls, out, *, packing, mode='forward'):
        """Contract (G, torque) of every body with rigid controls.

        G is the integrated kernel gradient (1/L) and the torque its moment
        about the body centre. ``forward``: (B,3) controls -> (N,) values;
        ``quadratic``: (B,3) diagonal metric -> (N,); ``transpose``: (N,)
        weights -> (B,3). ``packing`` multiplies every row.
        """
        from .fluxbridge._world_rigid import contractions
        self._require('rigid_gradient')
        if mode not in ('forward', 'quadratic', 'transpose'):
            raise ValueError('rigid gradient mode is forward, quadratic or transpose')
        transpose = mode == 'transpose'
        b = self.bodies.count
        require_array(controls, (self.n,) if transpose else (b, 3), self.real, self.device, 'rigid controls')
        require_array(out, (b, 3) if transpose else (self.n,), self.real, self.device, 'rigid contraction')
        k = contractions(self.precision, self.lanes)
        self._reject_overlap(out, controls)
        wp.copy(self._action_status, self.status)
        control_rows = controls.reshape((self.n, 1)) if transpose else controls
        if control_rows.size:
            wp.launch(self.api.finite, control_rows.shape, [control_rows, self._action_status], device=self.device)
        out.zero_()
        for item in self.groups:
            rows = item.projection
            if transpose:
                wp.launch(k.transpose, (len(item.group.bodies), self.lanes), [item.group.members, rows.reverse.sorted_keys,
                          rows.reverse.sorted_values, rows.queries, rows.coefficients, controls, self.real(packing),
                          self._action_status, out], device=self.device, block_dim=self.lanes)
            elif self.n:
                wp.launch(k.forward, self.n, [rows.offsets, rows.bodies, rows.coefficients, controls, self.real(packing),
                          mode == 'quadratic', self._action_status, out], device=self.device)
        self._gate_rows(out if transpose else out.reshape((self.n, 1)))
        return out

    def rigid_moments_device(self, direction, out, *, body, packing):
        """(N,6) rows (Gx, Gy, T_G, Ax, Ay, T_A) of one body, all queries.

        A integrates (direction . (solid point - query)) times the kernel
        gradient; ``direction`` is a (2,) device array. Torques are about the
        body centre. ``packing`` multiplies every row.
        """
        self._require('rigid_moments')
        item = self._body_item(body)
        require_array(direction, (2,), self.real, self.device, 'affine direction')
        require_array(out, (self.n, 6), self.real, self.device, 'rigid moments')
        self._reject_overlap(out, direction)
        self._action_status.zero_()
        item.batch.refresh_status(self._action_status)
        wp.launch(self.api.join, 1, [self.status, self._action_status], device=self.device)
        if self.n:
            wp.launch(self._rigid_kernels(item).moments, self.n, [*self._rigid_inputs(item, True), self.bodies.centres,
                      body, direction, self.real(packing), self._action_status, out], device=self.device)
        self._gate_rows(out)
        return out

    def rigid_morris_device(self, out, *, body, packing, include_selected_occupancy=True):
        """Morris rows of the queries whose contact selected ``body``; others are zero.

        Row: packing times the total occupancy, the selected image occupancy
        (optional), the two first Morris moments (1/L) and the second moment
        along the contact normal. Uses the current contact_device results.
        """
        self._require('rigid_morris')
        item = self._body_item(body)
        columns = 5 if include_selected_occupancy else 4
        require_array(out, (self.n, columns), self.real, self.device, 'rigid Morris moments')
        self._reject_overlap(out)
        c = self.contact
        self._action_status.zero_()
        item.batch.refresh_status(self._action_status)
        wp.launch(self.api.join, 1, [self.status, self._action_status], device=self.device)
        wp.launch(self.api.join, 1, [c.status, self._action_status], device=self.device)
        if self.n:
            wp.launch(self._rigid_kernels(item).morris, self.n, [*self._rigid_inputs(item, False), body, c.body,
                      c.normal, c.image, self['occupancy'], self.real(packing), bool(include_selected_occupancy),
                      self._action_status, out], device=self.device)
        self._gate_rows(out)
        return out

    def _gate_rows(self, out):
        if out.size:
            wp.launch(self.api.finite, out.shape, [out, self._action_status], device=self.device)
            wp.launch(self.api.gate, out.shape, [out, self._action_status], device=self.device)
        wp.launch(self.api.join, 1, [self._action_status, self.failure], device=self.device)

    def positive_affine(self):
        """Positive affine pressure functions on a single convex polygon container.

        For ACSPH's unilateral wall pressure: Warp functions
        ``positive_gradient``, ``positive_pressure`` and ``pressure_curvature``
        take (query, h, edges, plan, intercept, gradient); ``edges`` and
        ``plan`` are returned with them, ``Plan`` is the plan struct type.
        The fluid loop must be convex and counterclockwise (caller contract).
        """
        if (len(self.groups) != 1 or self.bodies.count != 1 or self.groups[0].group.kind != 'edges'
                or self.groups[0].group.geometry.solid != 'outside' or any(self.bodies.periodic)):
            raise NotImplementedError('positive affine pressure requires one nonperiodic polygon container')
        if self._positive_affine is not None:
            return self._positive_affine
        from .fluxbridge._positive_affine import functions
        item = self.groups[0]
        if self.kernel != 'w2':
            raise NotImplementedError('positive affine pressure curvature requires the Wendland C2 kernel')
        from .fluxbridge._world_rigid import _plan_types
        from .fluxbridge.contract import RIGID_GRADIENT_REQUESTS
        from .fluxbridge.triangle_func import bind_plan
        api, arrays = _plan_types(self.precision, self.kernel, RIGID_GRADIENT_REQUESTS)
        plan = bind_plan(api, arrays, self.device)
        f = functions(self.precision, api.direct_edge, api.direct_values, api.Plan)
        self._positive_affine = SimpleNamespace(
            positive_gradient=f.positive_gradient, positive_pressure=f.positive_pressure,
            pressure_curvature=f.pressure_curvature, plan=plan, edges=item.group.geometry.elements, Plan=api.Plan)
        return self._positive_affine

    def _reject_overlap(self, out, *inputs):
        owners = [self, self.bodies, self.contact]
        for item in self.groups:
            owners.extend((item.batch, item.batch.neighbors, item.group, item.group.geometry, item.search))
            if hasattr(item, 'projection'):
                owners.append(item.projection)
        reject_output_overlap(out, owners, (*inputs, *self._inputs))

    def _require(self, action):
        if action not in self.actions:
            raise RuntimeError(f'{action} was not prepared; pass actions=({action!r}, ...)')
        if self._revision != self.bodies.revision:
            raise RuntimeError('body poses changed; update and launch the evaluator before this action')
        if not self._ready:
            raise RuntimeError('launch the evaluator after its update before this action')
        if action in ('rigid_morris', 'directional_speed') and not self._contact_ready:
            raise RuntimeError('call contact_device for the current launch before this action')

    def contact_device(self):
        """Nearest wall feature for every query, written to ``self.contact``.

        distance (positive in fluid), unit normal into fluid, feature row in its
        body's own geometry, body id, rigid wall velocity at the contact point,
        the whole-period image of the selected feature, and solid_support (the
        support overlaps the solid with positive measure).
        """
        self._require('contact')
        self._contact_ready = False
        self._contact_groups(self.groups, self.contact)
        self._contact_ready = True
        return self.contact

    def body_terms_device(self, body):
        """Terms and contact of one body. Borrowed views last until the next body call."""
        self._require('body_terms')
        item = self._body_items[body]
        if item.selection is not None:
            item.selection.select(item.first, item.end)
        values = item.batch.launch()
        wp.launch(self.api.join, 1, [item.batch.status, self.failure], device=self.device)
        self._contact_groups((item,), self._body_contact)
        return {name: values[:, a] if b == a+1 else values[:, a:b]
                for name, (a, b) in self._body_slices.items()}, self._body_contact

    def _contact_groups(self, groups, c):
        from .fluxbridge._world_contact import kernels
        device, b = self.device, self.bodies
        wp.copy(c.status, self.status)
        wp.launch(self.api.join, 1, [b.status, c.status], device=device)
        for index, item in enumerate(groups):
            batch, ev, group = item.batch, item.evaluator, item.group
            batch.refresh_status()
            g = group.geometry
            outside = getattr(g, 'solid', 'inside') == 'outside'
            sides = getattr(g, 'boundary_sides', None)
            contact, gate, tile = kernels(self.precision, group.kind, sides is not None, outside)
            if getattr(g, 'periodic_seams', None) is not None:
                if self.n:
                    wp.launch(tile, self.n, [
                        batch.q, batch.h, ev.facets, sides, getattr(g, 'guard_pivots', None), g.cut_chart, g.seam_marks,
                        group.bodies[0], index == 0, batch.status, c.status, c.distance, c.normal, c.feature,
                        c.body, c.velocity, c.image, c.solid_support], device=device)
                continue
            discs = group.kind == 'discs'
            if self.n:
                wp.launch(contact, self.n, [
                    batch.q, batch.h, None if discs else ev.facets, sides, getattr(g, 'guard_pivots', None),
                    g.centers if discs else None, g.radii if discs else None, item.search.periods, group.owner,
                    group.body_first, b.centres, b.linear, b.angular, batch.status, index == 0, c.status,
                    c.distance, c.normal, c.feature, c.body, c.velocity, c.image, c.solid_support], device=device)
        if self.n:
            wp.launch(kernels(self.precision, 'edges', False, False)[1], self.n,
                      [c.status, c.distance, c.normal, c.feature, c.body, c.velocity, c.image, c.solid_support], device=device)
        wp.launch(self.api.join, 1, [c.status, self.failure], device=device)

    def sector_area_device(self, axes, half_angles, out):
        """Solid area (L^2) in each query's support sector about a world axis."""
        self._require('sector_area')
        require_array(axes, (self.n,), self.vec, self.device, 'sector axes')
        require_array(half_angles, (self.n,), self.real, self.device, 'sector half angles')
        require_array(out, (self.n,), self.real, self.device, 'sector area')
        self._reject_overlap(out, axes, half_angles)
        out.zero_()
        wp.copy(self._action_status, self.status)
        for item in self.groups:
            item.batch.sector_area_device(axes, half_angles, self._sector)
            wp.launch(self.api.join, 1, [item.batch.status, self._action_status], device=self.device)
            if self.n:
                wp.launch(self.api.add, (self.n, 1), [self._sector.reshape((self.n, 1)), out.reshape((self.n, 1))],
                          device=self.device)
        self._gate_rows(out.reshape((self.n, 1)))
        return out

    def directional_speed_device(self, axes, out):
        """Max of out with the solid's directional speed supremum in each support.

        Borrows the current contact distance; call contact_device first.
        """
        self._require('directional_speed')
        require_array(axes, (self.n,), self.vec, self.device, 'velocity axes')
        require_array(out, (self.n,), self.real, self.device, 'directional speed')
        self._reject_overlap(out, axes)
        wp.copy(self._action_status, self.contact.status)
        for item in self.groups:
            item.batch.merge_directional_speed_device(axes, out, distance=self.contact.distance)
            wp.launch(self.api.join, 1, [item.batch.status, self._action_status], device=self.device)
        self._gate_rows(out.reshape((self.n, 1)))
        return out

    def record_status_device(self, status):
        """Join a dependent device action into the step's sticky status."""
        require_array(status, (1,), wp.int32, self.device, 'action status')
        wp.launch(self.api.join, 1, [status, self.failure], device=self.device)

    def check_output_device(self, output):
        """Record nonfinite results from a consuming wall law before the buffer is reused."""
        require_array(output, output.shape, self.real, self.device, 'wall law output')
        if output.size:
            rows = output.reshape((output.size, 1))
            wp.launch(self.api.finite, rows.shape, [rows, self.failure], device=self.device)
            wp.launch(self.api.gate, rows.shape, [rows, self.failure], device=self.device)
        return output

    def check(self):
        """Read the sticky status once and raise its decoded message; then clear it."""
        code = int(self.failure.numpy()[0])
        self.failure.zero_()
        if code:
            message = STATUS.get(code)
            if message is None and any(item.evaluator.is_discs for item in self.groups):
                from .fluxbridge._disc_evaluate import disc_status_error
                message = disc_status_error(code)
            raise ValueError(f'wall terms failed (status {code}): {message or "invalid wall term inputs"}')
        return self
