"""Device views and dispatch for operations over live element interactions."""

import warp as wp
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.dataTypes.adjacency_t import adjacencyData
from warpSPHCore.wp_type_config import index_t, offset_t, scalar_t

from .adjacency.build import _domain_view, _query_views
from .adjacency.wp_search import overlaps_element
from .bounds import SearchDomain, point_bounds, query_in_element_image, vec2
from .elements.state import _view
from .elements.wp_placement import mat33


@wp.struct
class InteractionRows:
    positions: wp.array(dtype=vec2)
    supports: wp.array(dtype=scalar_t)
    domain: SearchDomain
    csr: adjacencyData
    points: wp.array2d(dtype=vec2)
    radii: wp.array(dtype=scalar_t)
    body_rows: wp.array(dtype=index_t)
    poses: wp.array(dtype=mat33)
    status: wp.array(dtype=wp.int32)


@wp.func
def interaction_count(rows: InteractionRows, particle: int) -> int:
    """Candidate count for a row. A rejected stage has no usable interactions."""
    if rows.status[0] != 0:
        return 0
    return rows.csr.numNeighbors[particle]


@wp.struct
class ElementInteraction:
    element: index_t
    body: index_t
    query: vec2
    centre: vec2
    active: bool


@wp.func
def element_interaction(rows: InteractionRows, particle: int, neighbor: int) -> ElementInteraction:
    """Resolve a candidate at live support, in the element's world-space image.

    The centre and the element points are in the same chart. Subtract centre
    from the application's point in that chart to form a reaction-load lever.
    """
    result = ElementInteraction()
    offset = rows.csr.neighborOffsets[particle] + offset_t(neighbor)
    element = rows.csr.neighborList[offset]
    result.element = element
    result.body = rows.body_rows[element]
    pose = rows.poses[result.body]
    result.centre = vec2(pose[0, 2], pose[1, 2])
    lower, upper = point_bounds(rows.points, int(element))
    result.query = query_in_element_image(rows.positions[particle], lower, upper, rows.domain)
    result.active = overlaps_element(result.query, rows.supports[particle], rows.points,
                                     rows.radii, int(element))
    return result


def evaluate(adjacencies, positions, supports, domain, *, operation, status, inputs=(), outputs=()):
    """Dispatch one operation kernel per populated geometry using Core CSR views.

    Supply the operation's kernel for every populated kind. It receives an
    InteractionRows followed by the operation's inputs and outputs. Each
    thread handles one particle, visiting interaction_count() candidates and
    testing each element_interaction().active. The scheme owns the result
    arrays, their units and the choice of particle rows it acts on.
    """
    missing = set(adjacencies).difference(operation)
    if missing:
        raise NotImplementedError(f"Operation unavailable for {', '.join(sorted(missing))}")
    if not adjacencies:
        return
    first_group = next(iter(adjacencies.values()))._group
    device = first_group.device
    for kind, adjacency in adjacencies.items():
        if adjacency.csr.numRows != positions.shape[0]:
            raise ValueError("Interaction rows must match the prepared particle rows.")
        if adjacency._group.kind != kind or adjacency._group.device != device:
            raise ValueError("Interaction groups must match their discretization and device.")
    query, reach = _query_views(first_group, positions, supports)
    if not query.shape[0]:
        return
    search_domain = _domain_view(domain, device)
    stage_status = _view(status, wp.int32, (1,), "Interaction status", device)

    with torchWarpStream(device):
        for kind, adjacency in adjacencies.items():
            group = adjacency._group
            rows = InteractionRows()
            rows.positions, rows.supports = query, reach
            rows.domain = search_domain
            rows.csr = adjacencyData()
            rows.csr.neighborList = wp.from_torch(adjacency.csr.paddedJ)
            rows.csr.neighborOffsets = wp.from_torch(adjacency.csr.edgeOffsets)
            rows.csr.numNeighbors = wp.from_torch(adjacency.csr.numNeighbors)
            rows.points, rows.radii = group.world_points, group.radii
            rows.body_rows, rows.poses = group.body_rows, group._transforms
            rows.status = stage_status
            wp.launch(operation[kind], query.shape[0], inputs=[rows, *inputs],
                      outputs=list(outputs), device=device)
