"""Check the shared Warp geometry with a dimension beyond the active shapes."""

import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.wp_type_config import index_t, scalar_t

from warpSPHBoundaries.fluxbridge.adjacency.wp_search import write_leaf_bounds
from warpSPHBoundaries.fluxbridge.adjacency.wp_validity import bound_element_motion
from warpSPHBoundaries.fluxbridge.elements.wp_placement import _place_elements
from warpSPHBoundaries.fluxbridge.math.bounds import (
    bounds_distance_sq,
    query_in_element_image,
)
from warpSPHBoundaries.fluxbridge.types.views import domain_view

vec3 = wp.types.vector(length=3, dtype=scalar_t)
mat44 = wp.types.matrix(shape=(4, 4), dtype=scalar_t)


@wp.kernel(enable_backward=False)
def _box_distances(
    leaf_lower: wp.array(dtype=vec3),
    leaf_upper: wp.array(dtype=vec3),
    queries: wp.array(dtype=vec3),
    domain: domainData,
    distances: wp.array2d(dtype=scalar_t),
):
    row = wp.tid()
    lower = leaf_lower[1]
    upper = leaf_upper[1]
    distances[row, 0] = bounds_distance_sq(queries[row], lower, upper)
    image = query_in_element_image(queries[row], lower, upper, domain)
    distances[row, 1] = bounds_distance_sq(image, lower, upper)


def test_3d_box_distances_and_periodic_image(tensor):
    vertices_t = tensor([[[1, 2, 3], [3, 4, 5]]])
    domain = DomainDescription(
        tensor([0, 0, 0]), tensor([8, 8, 8]),
        torch.tensor([False, False, True], device=vertices_t.device), 3,
    )
    queries = tensor([[-1, 3, 6], [2, 3, 9.25]])
    distances = queries.new_empty((2, 2))
    device = wp.get_device(str(vertices_t.device))
    vertices = wp.from_torch(vertices_t, dtype=vec3)
    search_domain = domain_view(domain, device, 3)
    with torchWarpStream(device):
        lower = wp.empty(2, dtype=vec3, device=device)
        upper = wp.empty_like(lower)
        radii = wp.empty(0, dtype=scalar_t, device=device)
        status = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(write_leaf_bounds, 1, inputs=[
            vertices, radii, search_domain, 1, lower, upper, radii, status,
        ], device=device)
        wp.launch(_box_distances, 2, inputs=[
            lower, upper, wp.from_torch(queries, dtype=vec3), search_domain, wp.from_torch(distances),
        ], device=device)

    # Squared distances to the closest box points in the ordinary and
    # periodic images, evaluated exactly in Maple.
    torch.testing.assert_close(distances, tensor([[5, 5], [18.0625, 3.0625]]), rtol=0, atol=0)
    assert wp.to_torch(status).item() == 0


def test_3d_placement_and_motion_bound(tensor):
    rest_t = tensor([[[1, 2, 3]]])
    world_t = torch.empty_like(rest_t)
    device = wp.get_device(str(rest_t.device))
    rest = wp.from_torch(rest_t, dtype=vec3)
    world = wp.from_torch(world_t, dtype=vec3)
    identity = torch.eye(4, dtype=rest_t.dtype, device=rest_t.device)[None]
    current = tensor([[[0, -1, 0, 4], [1, 0, 0, 5], [0, 0, 1, 6], [0, 0, 0, 1]]])
    domain = DomainDescription(
        tensor([0, 0, 0]), tensor([16, 16, 16]),
        torch.zeros(3, dtype=torch.bool, device=rest_t.device), 3,
    )
    motion_t = rest_t.new_zeros(1)
    with torchWarpStream(device):
        body_rows = wp.zeros(1, dtype=index_t, device=device)
        poses = wp.from_torch(current, dtype=mat44)
        wp.launch(_place_elements, 1, inputs=[rest, body_rows, poses, 3], outputs=[world], device=device)
        flag = wp.zeros(1, dtype=wp.int32, device=device)
        wp.launch(bound_element_motion, 1, inputs=[
            rest, world, wp.empty(0, dtype=scalar_t, device=device), body_rows, poses,
            wp.from_torch(identity, dtype=mat44), domain_view(domain, device, 3),
            wp.from_torch(motion_t), flag,
        ], device=device)

    torch.testing.assert_close(world_t, tensor([[[2, 6, 9]]]), rtol=0, atol=0)
    torch.testing.assert_close(motion_t, tensor([53]), rtol=0, atol=0)
    assert wp.to_torch(flag).item() == 0
