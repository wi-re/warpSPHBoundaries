from types import SimpleNamespace

import pytest
import torch
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge import Discretization, ElementGroups


@pytest.fixture(params=["cpu", "cuda"])
def tensor(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    dtype = {wp.float32: torch.float32, wp.float64: torch.float64}[scalar_t]

    def make(values):
        return torch.tensor(values, device=device, dtype=dtype)

    return make


def test_world_elements_use_live_pose_and_owning_roster_row(tensor):
    vertices = tensor([[[1, 0], [1, 2], [3, 0]], [[0, 0], [1, 0], [0, 1]]])
    edge = tensor([[[1, 0], [0, 1]]])
    centres = tensor([[[2, 0]], [[0, 1]]])
    radii = tensor([0.25, 0.5])
    descriptors = [
        Discretization("triangles", vertices),
        None,
        Discretization("discs", centres, radii),
        Discretization("polygons", edge),
        Discretization("triangles", vertices[:1]),
    ]
    bodies = [SimpleNamespace(bodyID=100 + 2 * i, discretization=descriptor)
              for i, descriptor in enumerate(descriptors)]
    groups = ElementGroups(bodies, device=str(vertices.device))
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    transform = tensor([identity] * len(bodies))
    groups.update(transform)

    assert set(groups) == {"triangles", "polygons", "discs"}
    torch.testing.assert_close(wp.to_torch(groups["triangles"].world_points),
                               torch.cat([vertices, vertices[:1]]), rtol=0, atol=0)

    transform[0] = tensor([[0, -1, 4], [1, 0, -3], [0, 0, 1]])
    transform[2, 0, 2] = -2
    transform[4, 1, 2] = 7
    groups.update(transform)

    expected = tensor([[[4, -2], [2, -2], [4, 0]], [[4, -3], [4, -2], [3, -3]],
                       [[1, 7], [1, 9], [3, 7]]])
    torch.testing.assert_close(wp.to_torch(groups["triangles"].world_points), expected,
                               rtol=0, atol=0)
    assert wp.to_torch(groups["triangles"].body_rows).tolist() == [0, 0, 4]
    assert wp.to_torch(groups["polygons"].body_rows).tolist() == [3]
    assert wp.to_torch(groups["discs"].body_rows).tolist() == [2, 2]
    torch.testing.assert_close(wp.to_torch(groups["polygons"].world_points), edge, rtol=0, atol=0)
    torch.testing.assert_close(wp.to_torch(groups["discs"].world_points),
                               tensor([[[0, 0]], [[-2, 1]]]), rtol=0, atol=0)
    torch.testing.assert_close(wp.to_torch(groups["discs"].radii), radii, rtol=0, atol=0)
