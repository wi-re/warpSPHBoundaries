"""One Core CSR candidate list per non-particle discretization."""

from dataclasses import dataclass
from math import isfinite

import torch
import warp as wp
from warpSPHCore._models import AdjacencyList, DEFAULT_CAPACITY
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.radiusSearch.csr import (
    buildCSROffsets,
    validateEdgeCapacity,
    validateParticleCounts,
)
from warpSPHCore.wp_type_config import get_torch_precision, index_t, offset_t, scalar_t

from .bounds import (
    SearchDomain,
    bounds_distance_sq,
    minimum_delta,
    point_bounds,
    query_in_element_image,
    valid_bounds,
    valid_domain,
)
from .discs.search import overlaps_disc
from .elements import ElementGroup, _view, mat33, place_point, vec2
from .polygons.search import overlaps_edge
from .triangles.search import overlaps_triangle

# A stale list can be rebuilt. Invalid input requires correcting the input.
STALE = 1
INVALID = 2


def _domain_view(domain, device):
    if domain.dim != 2:
        raise ValueError("Element searches require a planar Core domain.")
    view = SearchDomain()
    view.lower = _view(domain.min, scalar_t, (2,), "Domain minimum", device)
    view.upper = _view(domain.max, scalar_t, (2,), "Domain maximum", device)
    view.periodic = _view(domain.periodic, wp.bool, (2,), "Domain periodicity", device)
    return view


@wp.func
def _radius(radii: wp.array(dtype=scalar_t), row: int) -> scalar_t:
    if radii.shape[0] != 0:
        return radii[row]
    return scalar_t(0)


@wp.func
def _element_bounds(points: wp.array2d(dtype=vec2), radius: scalar_t, element: int,
                    domain: SearchDomain, status: wp.array(dtype=wp.int32)):
    lower, upper = point_bounds(points, element)
    valid = valid_bounds(lower, upper, radius, domain) and wp.isfinite(radius) and radius >= scalar_t(0)
    for vertex in range(points.shape[1]):
        position = points[element, vertex]
        valid = valid and wp.isfinite(position[0]) and wp.isfinite(position[1])
    if not valid:
        wp.atomic_or(status, 0, INVALID)
        return vec2(scalar_t(wp.inf)), vec2(scalar_t(-wp.inf))
    return lower, upper


@wp.kernel(enable_backward=False)
def _leaf_bounds(
    points: wp.array2d(dtype=vec2),
    radii: wp.array(dtype=scalar_t),
    domain: SearchDomain,
    first_leaf: int,
    lower: wp.array(dtype=vec2),
    upper: wp.array(dtype=vec2),
    max_radius: wp.array(dtype=scalar_t),
    status: wp.array(dtype=wp.int32),
):
    element = wp.tid()
    lo = vec2(scalar_t(wp.inf))
    hi = vec2(scalar_t(-wp.inf))
    radius = scalar_t(0)
    if valid_domain(domain):
        if element < points.shape[0]:
            radius = _radius(radii, element)
            lo, hi = _element_bounds(points, radius, element, domain, status)
    elif element == 0:
        wp.atomic_or(status, 0, INVALID)
    lower[first_leaf + element] = lo
    upper[first_leaf + element] = hi
    if max_radius.shape[0] != 0:
        if lo[0] <= hi[0]:
            max_radius[first_leaf + element] = radius
        else:
            max_radius[first_leaf + element] = scalar_t(0)


@wp.kernel(enable_backward=False)
def _parent_bounds(first: int, lower: wp.array(dtype=vec2), upper: wp.array(dtype=vec2),
                   max_radius: wp.array(dtype=scalar_t)):
    node = first + wp.tid()
    left = 2 * node
    lower[node] = wp.min(lower[left], lower[left + 1])
    upper[node] = wp.max(upper[left], upper[left + 1])
    if max_radius.shape[0] != 0:
        max_radius[node] = wp.max(max_radius[left], max_radius[left + 1])


@wp.func
def _overlaps(query: vec2, support: scalar_t, points: wp.array2d(dtype=vec2),
              radii: wp.array(dtype=scalar_t), element: int) -> bool:
    if radii.shape[0] != 0:
        return overlaps_disc(query, support, points[element, 0], radii[element])
    if points.shape[1] == 2:
        return overlaps_edge(query, support, points, element)
    return overlaps_triangle(query, support, points, element)


@wp.func
def _valid_query(position: vec2, support: scalar_t) -> bool:
    return (wp.isfinite(position[0]) and wp.isfinite(position[1])
            and wp.isfinite(support) and support >= scalar_t(0))


@wp.kernel(enable_backward=False)
def _inflate_supports(supports: wp.array(dtype=scalar_t), scale: scalar_t,
                      inflated: wp.array(dtype=scalar_t)):
    row = wp.tid()
    inflated[row] = supports[row] * scale


@wp.kernel(enable_backward=False)
def _visit(
    positions: wp.array(dtype=vec2),
    supports: wp.array(dtype=scalar_t),
    domain: SearchDomain,
    points: wp.array2d(dtype=vec2),
    radii: wp.array(dtype=scalar_t),
    lower: wp.array(dtype=vec2),
    upper: wp.array(dtype=vec2),
    max_radius: wp.array(dtype=scalar_t),
    first_leaf: int,
    collect: bool,
    offsets: wp.array(dtype=offset_t),
    columns: wp.array(dtype=index_t),
    counts: wp.array(dtype=wp.int32),
    status: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    if collect and counts[row] == 0:
        return
    position = positions[row]
    support = supports[row]
    if not _valid_query(position, support):
        wp.atomic_or(status, 0, INVALID)
        counts[row] = 0
        return

    count = int(0)
    node = int(1)
    while node != 0:
        lo = lower[node]
        hi = upper[node]
        if lo[0] <= hi[0]:
            query = query_in_element_image(position, lo, hi, domain)
            # Compare to a reach, since rounding centre +/- radius can shrink
            # a disc's bounds and drop a pair that the exact test includes.
            reach = support + _radius(max_radius, node)
            if bounds_distance_sq(query, lo, hi) <= reach * reach:
                if node < first_leaf:
                    node = 2 * node
                    continue
                element = node - first_leaf
                if _overlaps(query, support, points, radii, element):
                    if collect:
                        columns[offsets[row] + offset_t(count)] = index_t(element)
                    count += 1
        # Walk past the completed subtree to the next right sibling.
        while node > 1 and node % 2 == 1:
            node = node // 2
        if node == 1:
            node = 0
        else:
            node += 1

    if not collect:
        counts[row] = count


@wp.kernel(enable_backward=False)
def _check_domain(current: SearchDomain, built: SearchDomain, flag: wp.array(dtype=wp.int32)):
    if not valid_domain(current):
        wp.atomic_or(flag, 0, INVALID)
        return
    for axis in range(2):
        if (current.lower[axis] != built.lower[axis] or current.upper[axis] != built.upper[axis]
                or current.periodic[axis] != built.periodic[axis]):
            wp.atomic_or(flag, 0, STALE)


@wp.kernel(enable_backward=False)
def _element_motion(
    rest: wp.array2d(dtype=vec2),
    world: wp.array2d(dtype=vec2),
    radii: wp.array(dtype=scalar_t),
    body_rows: wp.array(dtype=index_t),
    poses: wp.array(dtype=mat33),
    built_poses: wp.array(dtype=mat33),
    domain: SearchDomain,
    motion_sq: wp.array(dtype=scalar_t),
    flag: wp.array(dtype=wp.int32),
):
    element = wp.tid()
    if not valid_domain(domain):
        return
    _element_bounds(world, _radius(radii, element), element, domain, flag)
    body = body_rows[element]
    pose = poses[body]
    built = built_poses[body]
    centre = vec2(pose[0, 2], pose[1, 2])
    built_centre = vec2(built[0, 2], built[1, 2])
    shift = minimum_delta(centre, built_centre, domain) - (centre - built_centre)
    largest_sq = scalar_t(0)
    for vertex in range(rest.shape[1]):
        previous = place_point(built, rest[element, vertex], scalar_t(1))
        delta = (world[element, vertex] - previous) + shift
        largest_sq = wp.max(largest_sq, wp.dot(delta, delta))
    wp.atomic_max(motion_sq, 0, largest_sq)


@wp.kernel(enable_backward=False)
def _particle_motion(
    positions: wp.array(dtype=vec2),
    supports: wp.array(dtype=scalar_t),
    built_positions: wp.array(dtype=vec2),
    built_supports: wp.array(dtype=scalar_t),
    motion_sq: wp.array(dtype=scalar_t),
    domain: SearchDomain,
    flag: wp.array(dtype=wp.int32),
):
    row = wp.tid()
    position = positions[row]
    support = supports[row]
    if not _valid_query(position, support):
        wp.atomic_or(flag, 0, INVALID)
    elif valid_domain(domain):
        displacement = minimum_delta(position, built_positions[row], domain)
        remaining = built_supports[row] - support
        if wp.length(displacement) + wp.sqrt(motion_sq[0]) > remaining:
            wp.atomic_or(flag, 0, STALE)


def _query_views(group, positions, supports):
    if len(positions.shape) != 2:
        raise ValueError("Query positions must have shape (particles, 2).")
    rows = positions.shape[0]
    return (
        _view(positions, scalar_t, (rows, 2), "Query positions", group.device).view(vec2),
        _view(supports, scalar_t, (rows,), "Query supports", group.device),
    )


def _snapshot(array, previous):
    if previous is None:
        return wp.clone(array)
    wp.copy(previous, array)
    return previous


@dataclass(frozen=True, slots=True)
class ElementAdjacency:
    """Core CSR plus the inputs needed for its deferred validity check."""

    csr: AdjacencyList
    status: wp.array
    _group: ElementGroup
    _domain: SearchDomain
    _poses: wp.array
    _ordering_key: int | None

    def stale_flag(self, positions, supports, domain, *, ordering_key=None):
        """A device flag for the caller's existing graph replay decision."""
        if ordering_key is not None and type(ordering_key) is not int:
            raise TypeError("The query ordering key must be a host integer or None.")
        query, reach = _query_views(self._group, positions, supports)
        current_domain = _domain_view(domain, self._group.device)
        device = self._group.device
        with torchWarpStream(device):
            # The frontend records with Torch's graph allocator. As in Core's
            # Verlet check, allocate transient device state through Torch.
            flag_t = wp.to_torch(self.status).clone()
            if query.shape[0] != self.csr.numRows or ordering_key != self._ordering_key:
                return flag_t.bitwise_or_(STALE)
            flag = wp.from_torch(flag_t)
            wp.launch(_check_domain, 1, inputs=[current_domain, self._domain, flag], device=device)
            motion = torch.zeros(1, dtype=get_torch_precision(), device=flag_t.device)
            motion_sq = wp.from_torch(motion)
            wp.launch(
                _element_motion, len(self._group),
                inputs=[self._group.rest_points, self._group.world_points,
                        self._group.radii, self._group.body_rows,
                        self._group._transforms, self._poses, current_domain, motion_sq, flag],
                device=device,
            )
            if query.shape[0]:
                wp.launch(
                    _particle_motion, query.shape[0],
                    inputs=[query, reach, wp.from_torch(self.csr.queryPositions, dtype=vec2),
                            wp.from_torch(self.csr.querySupports), motion_sq, current_domain, flag],
                    device=device,
                )
        return flag_t


def build_adjacency(group, positions, supports, domain, *, verlet_scale=1.0,
                    capacity=DEFAULT_CAPACITY, prior=None, ordering_key=None):
    """Build a gather CSR at an eager Core rebuild boundary.

    Supports are radii. Columns contain candidates at the inflated support;
    physics must test the live support in the current element image. The
    device status must be clear before accepting the result.
    """
    if type(verlet_scale) not in (float, int) or not isfinite(verlet_scale) or verlet_scale < 1:
        raise ValueError("Verlet scale must be finite and at least one.")
    if ordering_key is not None and type(ordering_key) is not int:
        raise TypeError("The query ordering key must be a host integer or None.")
    query, reach = _query_views(group, positions, supports)
    current_domain = _domain_view(domain, group.device)
    rows = query.shape[0]
    first_leaf = 1 << (len(group) - 1).bit_length()
    validateParticleCounts(rows, 2 * first_leaf)
    old = prior.csr if prior is not None and prior._group is group else None
    device = group.device

    with torchWarpStream(device):
        lower = wp.empty(2 * first_leaf, dtype=vec2, device=device)
        upper = wp.empty_like(lower)
        max_radius = wp.empty(2 * first_leaf if group.radii.shape[0] else 0,
                              dtype=scalar_t, device=device)
        status = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(
            _leaf_bounds, first_leaf,
            inputs=[group.world_points, group.radii, current_domain, first_leaf,
                    lower, upper, max_radius, status],
            device=device,
        )
        level = first_leaf // 2
        while level:
            wp.launch(_parent_bounds, level,
                      inputs=[level, lower, upper, max_radius], device=device)
            level //= 2

        counts = wp.empty(rows, dtype=wp.int32, device=device)
        inflated = wp.empty_like(reach)
        inputs = [query, inflated, current_domain, group.world_points,
                  group.radii, lower, upper, max_radius, first_leaf]
        if rows:
            wp.launch(_inflate_supports, rows, inputs=[reach, scalar_t(verlet_scale), inflated],
                      device=device)
            wp.launch(_visit, rows, inputs=[*inputs, False, None, None, counts, status], device=device)

        counts_t = wp.to_torch(counts)
        offsets_t, total = buildCSROffsets(counts_t)
        previous_capacity = old.paddedJ.shape[0] if old is not None else None
        size = total if capacity is None else capacity.capacityFor(total, previous_capacity)
        validateEdgeCapacity(total, size)
        reuse = (capacity is not None and capacity.inPlace and old is not None
                 and old.numRows == rows and previous_capacity == size)
        columns = wp.from_torch(old.paddedJ) if reuse else wp.empty(size, dtype=index_t, device=device)
        if size > total:
            columns.fill_(index_t(-1))
        if total:
            wp.launch(_visit, rows, inputs=[*inputs, True, wp.from_torch(offsets_t),
                                           columns, counts, status], device=device)
        if reuse:
            old.numNeighbors.copy_(counts_t)
            old.edgeOffsets.copy_(offsets_t)
            counts_t, offsets_t = old.numNeighbors, old.edgeOffsets

        positions_anchor = _snapshot(query, wp.from_torch(old.queryPositions, dtype=vec2) if reuse else None)
        supports_anchor = _snapshot(inflated, wp.from_torch(old.querySupports)) if reuse else inflated
        poses_anchor = _snapshot(group._transforms, prior._poses if reuse else None)
        anchor_domain = SearchDomain()
        anchor_domain.lower = _snapshot(current_domain.lower, prior._domain.lower if reuse else None)
        anchor_domain.upper = _snapshot(current_domain.upper, prior._domain.upper if reuse else None)
        anchor_domain.periodic = _snapshot(current_domain.periodic, prior._domain.periodic if reuse else None)
        status = _snapshot(status, prior.status) if reuse else status
        csr = AdjacencyList(
            None, wp.to_torch(columns), counts_t, offsets_t, rows, len(group),
            queryPositions=wp.to_torch(positions_anchor),
            querySupports=wp.to_torch(supports_anchor), numEdges=total, searchBackend="warp",
        )
        return ElementAdjacency(csr, status, group, anchor_domain, poses_anchor, ordering_key)
