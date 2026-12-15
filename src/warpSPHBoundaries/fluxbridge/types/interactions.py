"""Device rows and per-pair geometry for planar interactions."""

import warp as wp
from warpSPHCore.dataTypes.adjacency_t import adjacencyData
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.wp_type_config import index_t, scalar_t

from .geometry import mat33, vec2


@wp.struct
class InteractionRows:
    positions: wp.array(dtype=vec2)
    supports: wp.array(dtype=scalar_t)
    domain: domainData
    csr: adjacencyData
    points: wp.array2d(dtype=vec2)
    radii: wp.array(dtype=scalar_t)
    exposed_edges: wp.array(dtype=wp.uint8)
    body_rows: wp.array(dtype=index_t)
    poses: wp.array(dtype=mat33)
    status: wp.array(dtype=wp.int32)


@wp.struct
class ElementInteraction:
    candidate: wp.int32
    element: index_t
    body: index_t
    query: vec2
    centre: vec2
    active: bool
