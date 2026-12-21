"""Validate typed array layouts and take zero-copy Warp views."""

import warp as wp
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.wp_type_config import scalar_t


def array_view(value, dtype, shape, name, device=None):
    wp.init()
    array = value if isinstance(value, wp.array) else wp.from_torch(value)
    if array.dtype != dtype or array.shape != shape or not array.is_contiguous:
        raise ValueError(f"{name} must be contiguous with shape {shape} and dtype {dtype}.")
    if device is not None and array.device != device:
        raise ValueError(f"{name} must be on {device}.")
    return array


def domain_view(domain, device, dimension):
    if domain.dim != dimension:
        raise ValueError("The Core domain dimension must match the element geometry.")
    view = domainData()
    view.domainMin = array_view(domain.min, scalar_t, (dimension,), "Domain minimum", device)
    view.domainMax = array_view(domain.max, scalar_t, (dimension,), "Domain maximum", device)
    view.periodicity = array_view(domain.periodic, wp.bool, (dimension,), "Domain periodicity", device)
    view.dim = domain.dim
    return view


def query_views(group, positions, supports):
    dimension = group.dimension
    if len(positions.shape) != 2:
        raise ValueError(f"Query positions must have shape (particles, {dimension}).")
    rows = positions.shape[0]
    points = array_view(positions, scalar_t, (rows, dimension), "Query positions", group.device)
    return (
        points.view(group.world_points.dtype).reshape((rows,)),
        array_view(supports, scalar_t, (rows,), "Query supports", group.device),
    )
