"""Build, size, and track one Core CSR list per non-particle discretization."""

from math import isfinite

import warp as wp
from warpSPHCore._models import AdjacencyList, DEFAULT_CAPACITY
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.radiusSearch.csr import (
    buildCSROffsets,
    validateEdgeCapacity,
    validateParticleCounts,
)
from warpSPHCore.wp_type_config import index_t, scalar_t

from ..types.adjacency import ElementAdjacency
from ..types.views import domain_view, query_views
from .wp_search import inflate_supports, search_rows, write_leaf_bounds, write_parent_bounds


def _snapshot(array, previous):
    if previous is None:
        return wp.clone(array)
    wp.copy(previous, array)
    return previous


def _build_bounds_tree(group, domain, first_leaf, status):
    node_count = 2 * first_leaf
    device = group.device
    lower = wp.empty(node_count, dtype=group.world_points.dtype, device=device)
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
    query, reach = query_views(group, positions, supports)
    current_domain = domain_view(domain, group.device, group.dimension)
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
            query, wp.from_torch(prior_csr.queryPositions, dtype=query.dtype) if reuse else None,
        )
        supports_anchor = _snapshot(inflated, wp.from_torch(prior_csr.querySupports)) if reuse else inflated
        poses_anchor = _snapshot(group._transforms, prior._poses if reuse else None)
        anchor_domain = domainData()
        anchor_domain.domainMin = _snapshot(
            current_domain.domainMin, prior._domain.domainMin if reuse else None,
        )
        anchor_domain.domainMax = _snapshot(
            current_domain.domainMax, prior._domain.domainMax if reuse else None,
        )
        anchor_domain.periodicity = _snapshot(
            current_domain.periodicity, prior._domain.periodicity if reuse else None,
        )
        anchor_domain.dim = current_domain.dim
        status = _snapshot(status, prior.status) if reuse else status
        csr = AdjacencyList(
            None, wp.to_torch(columns), counts_t, offsets_t, rows, len(group),
            queryPositions=wp.to_torch(positions_anchor),
            querySupports=wp.to_torch(supports_anchor), numEdges=total, searchBackend="warp",
        )
        return ElementAdjacency(csr, status, group, anchor_domain, poses_anchor, ordering_key)
