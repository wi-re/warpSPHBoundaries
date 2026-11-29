"""Build, size, and track one Core CSR list per non-particle discretization."""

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
from warpSPHCore.wp_type_config import get_torch_precision, index_t, scalar_t

from ..bounds import SearchDomain, vec2
from ..elements import ElementGroup
from ..elements.state import _view
from .wp_search import inflate_supports, search_rows, write_leaf_bounds, write_parent_bounds
from .wp_validity import STALE, bound_element_motion, check_domain, check_particle_margin


def _domain_view(domain, device):
    if domain.dim != 2:
        raise ValueError("Element searches require a planar Core domain.")
    view = SearchDomain()
    view.lower = _view(domain.min, scalar_t, (2,), "Domain minimum", device)
    view.upper = _view(domain.max, scalar_t, (2,), "Domain maximum", device)
    view.periodic = _view(domain.periodic, wp.bool, (2,), "Domain periodicity", device)
    return view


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


def _build_bounds_tree(group, domain, first_leaf, status):
    node_count = 2 * first_leaf
    device = group.device
    lower = wp.empty(node_count, dtype=vec2, device=device)
    upper = wp.empty_like(lower)
    max_radius = wp.empty(node_count if group.radii.shape[0] else 0,
                          dtype=scalar_t, device=device)
    wp.launch(
        write_leaf_bounds, first_leaf,
        inputs=[group.world_points, group.radii, domain, first_leaf,
                lower, upper, max_radius, status],
        device=device,
    )
    # The nodes in a level are contiguous. Each launch reads the children
    # from the level completed by the preceding launch.
    first_node = first_leaf // 2
    while first_node:
        wp.launch(write_parent_bounds, first_node,
                  inputs=[first_node, lower, upper, max_radius], device=device)
        first_node //= 2
    return lower, upper, max_radius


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
            wp.launch(check_domain, 1, inputs=[current_domain, self._domain, flag], device=device)
            motion = torch.zeros(1, dtype=get_torch_precision(), device=flag_t.device)
            motion_sq = wp.from_torch(motion)
            wp.launch(
                bound_element_motion, len(self._group),
                inputs=[self._group.rest_points, self._group.world_points,
                        self._group.radii, self._group.body_rows,
                        self._group._transforms, self._poses, current_domain, motion_sq, flag],
                device=device,
            )
            if query.shape[0]:
                wp.launch(
                    check_particle_margin, query.shape[0],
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
    prior_csr = prior.csr if prior is not None and prior._group is group else None
    device = group.device

    with torchWarpStream(device):
        status = wp.zeros(1, dtype=wp.int32, device=device)
        lower, upper, max_radius = _build_bounds_tree(group, current_domain, first_leaf, status)

        counts = wp.empty(rows, dtype=wp.int32, device=device)
        inflated = wp.empty_like(reach)
        search_inputs = [query, inflated, current_domain, group.world_points,
                         group.radii, lower, upper, max_radius, first_leaf]
        if rows:
            wp.launch(inflate_supports, rows, inputs=[reach, scalar_t(verlet_scale), inflated],
                      device=device)
            wp.launch(search_rows, rows, inputs=[*search_inputs, False, None, None, counts, status],
                      device=device)

        counts_t = wp.to_torch(counts)
        offsets_t, total = buildCSROffsets(counts_t)
        previous_capacity = prior_csr.paddedJ.shape[0] if prior_csr is not None else None
        size = total if capacity is None else capacity.capacityFor(total, previous_capacity)
        validateEdgeCapacity(total, size)
        reuse = (capacity is not None and capacity.inPlace and prior_csr is not None
                 and prior_csr.numRows == rows and previous_capacity == size)
        columns = wp.from_torch(prior_csr.paddedJ) if reuse else wp.empty(size, dtype=index_t, device=device)
        if size > total:
            columns.fill_(index_t(-1))
        if total:
            wp.launch(search_rows, rows,
                      inputs=[*search_inputs, True, wp.from_torch(offsets_t), columns, counts, status],
                      device=device)
        if reuse:
            prior_csr.numNeighbors.copy_(counts_t)
            prior_csr.edgeOffsets.copy_(offsets_t)
            counts_t, offsets_t = prior_csr.numNeighbors, prior_csr.edgeOffsets

        positions_anchor = _snapshot(
            query, wp.from_torch(prior_csr.queryPositions, dtype=vec2) if reuse else None,
        )
        supports_anchor = _snapshot(inflated, wp.from_torch(prior_csr.querySupports)) if reuse else inflated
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
