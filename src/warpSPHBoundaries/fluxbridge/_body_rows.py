"""Select a body's entries from the existing query CSR for body-local wall laws."""
from functools import lru_cache

import warp as wp

from warpSPHCore.radiusSearch.compactHash._warp_integer import Scan64
from ._resident_search import _capacity, _offsets


@wp.kernel(enable_backward=False)
def count(offsets: wp.array(dtype=int), elements: wp.array(dtype=int), first: int, end: int,
          counts: wp.array(dtype=wp.int64)):
    i = wp.tid()
    n = int(0)
    for k in range(offsets[i], offsets[i+1]):
        if first <= elements[k] and elements[k] < end:
            n += 1
    counts[i] = wp.int64(n)


@lru_cache(None)
def fill_kernel(vec):
    @wp.kernel(module='unique', enable_backward=False)
    def fill(offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
             first: int, end: int, starts: wp.array(dtype=int), query: wp.array(dtype=int),
             element: wp.array(dtype=int), shift: wp.array(dtype=vec)):
        i = wp.tid()
        dest = starts[i]
        for k in range(offsets[i], offsets[i+1]):
            if first <= elements[k] and elements[k] < end:
                query[dest] = i
                element[dest] = elements[k] - first
                shift[dest] = shifts[k]
                dest += 1
    return fill


class BodyRows:
    """One reusable filtered CSR per merged geometry, bounded by its existing pairs."""
    def __init__(self, parent):
        self.parent = parent
        self.search = parent.search
        self.positions, self.supports = parent.positions, parent.supports
        self.query_count = parent.query_count
        self.generation = parent.generation
        self.search_generation, self.geometry_generation = parent.search_generation, parent.geometry_generation
        self.status = wp.empty_like(parent.status)
        self.offsets = wp.empty_like(parent.offsets)
        self.live_count = wp.empty_like(parent.live_count)
        self.counts = wp.zeros_like(parent.counts)
        self.scan = Scan64(self.counts.size, parent.device)
        self.pair_capacity = -1

    def select(self, first, end):
        p = self.parent
        if self.pair_capacity != p.pair_capacity:
            self.query, self.element, self.shift = (wp.empty_like(a) for a in (p.query, p.element, p.shift))
            self.pair_capacity = p.pair_capacity
        wp.copy(self.status, p.status)
        n = self.query_count
        if n:
            wp.launch(count, n, [p.offsets, p.element, first, end, self.counts], device=p.device)
        self.scan.run(self.counts)
        wp.launch(_capacity, 1, [self.scan.output, wp.int64(self.pair_capacity), self.status, self.live_count], device=p.device)
        wp.launch(_offsets, n+1, [self.scan.output, self.status, self.offsets], device=p.device)
        if n:
            wp.launch(fill_kernel(p.shift.dtype), n, [p.offsets, p.element, p.shift, first, end, self.offsets,
                      self.query, self.element, self.shift], device=p.device)


def body_items(evaluator, requests):
    """Borrow world-space geometry slices, the particle grid, and one result buffer."""
    from copy import copy
    from types import SimpleNamespace
    from .evaluate import Batch, Evaluator as GeometryEvaluator

    values = wp.empty((evaluator.n, len(requests)), dtype=evaluator.real, device=evaluator.device)
    zero_offsets = wp.zeros(evaluator.bodies.count, dtype=int, device=evaluator.device)
    items = {}
    for item in evaluator.groups:
        group = item.group
        rows = BodyRows(item.batch.neighbors) if len(group.bodies) > 1 else item.batch.neighbors
        plan = GeometryEvaluator(group.geometry, requests, kernel=evaluator.kernel, precision=evaluator.precision,
                                 device=evaluator.device, search=item.search)
        for body, first in zip(group.bodies, group.first):
            source = evaluator.bodies.bodies[body].geometry
            end = first + source.element_count
            ev = copy(plan)
            world = group.geometry
            geometry = copy(world)
            geometry.element_count = source.element_count
            if group.kind == 'discs':
                geometry.centers, geometry.radii = world.centers[first:end], world.radii[first:end]
            else:
                width = 3 if group.kind == 'triangles' else 1
                geometry.elements = world.elements[first:end]
                geometry.facets = ev.facets = world.facets[width*first:width*end]
                # starts[k] is width*k in both layouts.
                geometry.starts = ev.starts = world.starts[:source.element_count+1]
                if group.kind == 'triangles':
                    geometry.boundary_sides = source.boundary_sides
                    geometry.guard_pivots = world.guard_pivots[first:end]
            ev.geometry = geometry
            local = SimpleNamespace(kind=group.kind, geometry=geometry, bodies=(body,),
                                    owner=group.owner[first:end], body_first=zero_offsets)
            batch = Batch(ev, rows, _shared_values=values)
            items[body] = SimpleNamespace(group=local, evaluator=ev, search=item.search, batch=batch,
                                          selection=rows if isinstance(rows, BodyRows) else None, first=first, end=end)
    return values, items
