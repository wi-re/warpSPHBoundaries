"""Device views and dispatch for operations over live element interactions."""

from typing import Any

import warp as wp
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.dataTypes.adjacency_t import adjacencyData
from warpSPHCore.wp_type_config import offset_t

from .adjacency.wp_search import overlaps_element
from .elements.state import ElementGroups
from .math.bounds import point_bounds, query_in_element_image
from .math.transforms import pose_translation
from .types.geometry import vec2
from .types.interactions import ElementInteraction, ElementInteraction1D, InteractionRows, InteractionRows1D
from .types.views import array_view, domain_view, query_views


@wp.func
def interaction_count(rows: Any, particle: int) -> int:
    """Candidate count for a row. A rejected stage has no usable interactions."""
    if rows.status[0] != 0:
        return 0
    return rows.csr.numNeighbors[particle]


@wp.func
def element_interaction(rows: Any, particle: int, neighbor: int):
    """Resolve a candidate at live support, in the element's world-space image.

    The centre and the element points are in the same chart. Subtract centre
    from the application's point in that chart to form a reaction-load lever.
    """
    position = rows.positions[particle]
    if wp.static(len(position) == 1):
        result = ElementInteraction1D()
    else:
        result = ElementInteraction()
    result.candidate = neighbor
    offset = rows.csr.neighborOffsets[particle] + offset_t(neighbor)
    element = rows.csr.neighborList[offset]
    result.element = element
    result.body = rows.body_rows[element]
    pose = rows.poses[result.body]
    result.centre = pose_translation(pose, position, rows.domain.dim)
    lower, upper = point_bounds(rows.points, int(element))
    result.query = query_in_element_image(position, lower, upper, rows.domain)
    result.active = overlaps_element(result.query, rows.supports[particle], rows.points,
                                     rows.radii, int(element))
    return result


def evaluate(adjacencies, positions, supports, domain, *, operation, status, inputs=(), outputs=(),
             by_element=False):
    """Dispatch one operation kernel per populated geometry using Core CSR views.

    Supply the operation's kernel for every populated kind. It receives an
    InteractionRows followed by the operation's inputs and outputs. Each
    thread handles one particle, visiting interaction_count() candidates and
    testing each element_interaction().active. With by_element, launch one
    thread per element and expose the same particle-major CSR views.
    The scheme owns the result arrays, their units and the choice of
    particle rows it acts on.
    `outputs` is shared by every launch, or maps each kind to its own
    outputs when they are indexed by that kind's elements. The launches run
    in order on one stream, so a shared output may accumulate.
    Reflection validation runs before search to determine the necessary
    margin. It alone can take placed ElementGroups without candidate rows.
    """
    missing = set(adjacencies).difference(operation)
    if missing:
        raise NotImplementedError(f"Operation unavailable for {', '.join(sorted(missing))}")
    if isinstance(outputs, dict) and set(adjacencies).difference(outputs):
        raise ValueError("Per-kind outputs must cover every populated kind.")
    if not adjacencies:
        return
    before_search = isinstance(adjacencies, ElementGroups)
    if before_search:
        from .reflection import validate_reflection
        if by_element or any(operation[kind] is not validate_reflection for kind in adjacencies):
            raise ValueError("Interaction operations require prepared candidate lists.")
        groups = {kind: adjacencies[kind] for kind in adjacencies}
    else:
        groups = {kind: adjacency._group for kind, adjacency in adjacencies.items()}
    first_group = next(iter(groups.values()))
    device = first_group.device
    for kind, group in groups.items():
        if not before_search and adjacencies[kind].csr.numRows != positions.shape[0]:
            raise ValueError("Interaction rows must match the prepared particle rows.")
        if (group.kind != kind or group.device != device or group.dimension != first_group.dimension):
            raise ValueError("Interaction groups must match their discretization, device and dimension.")
    query, reach = query_views(first_group, positions, supports)
    if not query.shape[0] and not by_element:
        return
    search_domain = domain_view(domain, device, first_group.dimension)
    stage_status = array_view(status, wp.int32, (1,), "Interaction status", device)

    with torchWarpStream(device):
        for kind, group in groups.items():
            rows = InteractionRows1D() if group.dimension == 1 else InteractionRows()
            rows.positions, rows.supports = query, reach
            rows.domain = search_domain
            rows.csr = adjacencyData()
            if not before_search:
                csr = adjacencies[kind].csr
                rows.csr.neighborList = wp.from_torch(csr.paddedJ)
                rows.csr.neighborOffsets = wp.from_torch(csr.edgeOffsets)
                rows.csr.numNeighbors = wp.from_torch(csr.numNeighbors)
            rows.points, rows.radii = group.world_points, group.radii
            rows.exposed_edges = group.exposed_edges
            rows.body_rows, rows.poses = group.body_rows, group._transforms
            rows.status = stage_status
            kind_outputs = outputs[kind] if isinstance(outputs, dict) else outputs
            threads = len(group) if by_element else query.shape[0]
            wp.launch(operation[kind], threads, inputs=[rows, *inputs],
                      outputs=list(kind_outputs), device=device)
