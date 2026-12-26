"""Signed CRK images of directed edges in a rectangular container."""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from test_registered_geometry import maple


@wp.kernel(enable_backward=False)
def _observe_images(rows: fb.InteractionRows, pairs: int, depth: wp.array(dtype=scalar_t),
                    observed: wp.array3d(dtype=scalar_t)):
    i = wp.tid()
    if i >= pairs:
        return
    h = rows.supports[i]
    donor = rows.positions[i + pairs]
    for k in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, k)
        if hit.body != 1:
            continue
        # The image can overlap the support when its owning finite edge does not.
        for chart in range(fb.image_count(rows)):
            geometry = fb.image_geometry(rows, hit, chart)
            if not geometry.active or geometry.distance >= h + depth[0]:
                continue
            image = fb.reflect_image(geometry, donor, rows, h)
            if image.active:
                edge = int(hit.element) - 4
                weight = image.jacobian
                observed[i, edge, 0] += weight
                observed[i, edge, 1] += weight * image.position[0]
                observed[i, edge, 2] += weight * image.position[1]
                observed[i, edge, 3] += weight * image.normal[0]
                observed[i, edge, 4] += weight * image.normal[1]


def _reference(maple, shape, count, edges, tensor):
    script = Path(__file__).resolve().parents[1] / "maple/128_crk_polygon_images.mpl"
    result = subprocess.run([maple, "-q", str(script)], text=True, capture_output=True,
                            check=True, timeout=120)
    assert not result.stderr and "Error" not in result.stdout, result.stdout + result.stderr
    inputs = []
    expected = torch.zeros((count, edges, 5), dtype=torch.float64)
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[1] != shape:
            continue
        if fields[0] == "INPUT":
            inputs.append([float(value) for value in fields[2:]])
        elif fields[0] == "IMAGE":
            row, edge = map(int, fields[2:4])
            expected[row, edge] = expected.new_tensor([float(value) for value in fields[4:]])
    assert len(inputs) == count
    return tensor(inputs), expected


@pytest.mark.parametrize(("shape", "count", "centre", "local_vertices"), [
    ("square", 11, [1, 0], [[-1/4, -1/4], [1/4, -1/4], [1/4, 1/4], [-1/4, 1/4]]),
    ("triangle", 1, [5/4, 0], [[-5/32, 0], [5/32, -5/32], [5/32, 5/32]]),
])
def test_crk_polygon_images(tensor, maple, shape, count, centre, local_vertices):
    def body(vertices):
        loop = tensor(vertices)
        edges = torch.stack((loop, loop.roll(-1, dims=0)), dim=1)
        return SimpleNamespace(discretization=fb.Discretization("polygons", edges))

    # CW exterior solid and a separate CCW obstacle. Place both through the
    # same group so an obstacle edge must use the rest of its own body.
    box = body([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    obstacle = body(local_vertices)
    inputs, expected = _reference(maple, shape, count, len(local_vertices), tensor)
    queries, donors = inputs[:, :2], inputs[:, 2:4]
    positions = torch.cat((queries, donors))
    supports = inputs[:, 4].repeat(2)
    groups = fb.ElementGroups([box, obstacle], device=str(positions.device))
    transforms = torch.eye(3, device=positions.device, dtype=positions.dtype).repeat(2, 1, 1)
    transforms[:, :2, 2] = tensor([[1, 0], centre])
    groups.update(transforms)
    domain = DomainDescription(tensor([0, -1]), tensor([2, 1]),
                               torch.zeros(2, dtype=torch.bool, device=positions.device), 2)
    status = torch.zeros(1, dtype=torch.int32, device=positions.device)
    depth = supports.new_zeros(1)
    fb.evaluate(groups, positions, supports, domain,
                operation={"polygons": fb.validate_reflection}, status=status,
                outputs=(wp.from_torch(depth),))
    assert status.item() == 0

    envelope = 3 * supports + 2 * depth
    adjacency = fb.build_adjacency(groups["polygons"], positions, envelope, domain)
    assert wp.to_torch(adjacency.status).item() == 0
    observed = supports.new_zeros(expected.shape)
    fb.evaluate({"polygons": adjacency}, positions, supports, domain,
                operation={"polygons": _observe_images}, status=status, inputs=(count, wp.from_torch(depth)),
                outputs=(wp.from_torch(observed),))
    assert status.item() == 0

    eps = torch.finfo(observed.dtype).eps
    torch.testing.assert_close(observed.cpu().double(), expected, atol=32 * eps, rtol=0)
    real_separations = torch.linalg.vector_norm(queries - donors, dim=1)
    active = expected[:, :, 0].sum(1).to(device=positions.device) > 0
    h = supports[:count]
    # Test both gather and scatter reach with only one endpoint supplying H.
    for pair_supports in (torch.cat((h, h/8)), torch.cat((h/8, h))):
        search = pair_supports.clone()
        fb.evaluate({"polygons": adjacency}, positions, pair_supports, domain,
                    operation={"polygons": fb.reflection_search_support}, status=status,
                    inputs=(wp.from_torch(depth),), outputs=(wp.from_torch(search),))
        assert status.item() == 0
        assert (torch.maximum(search[:count], search[count:])[active] > real_separations[active]).all()
    if shape == "square":
        # Maple's cross-face row has an image within live support even though
        # the real donor cannot appear in the physical-support search.
        assert real_separations[0] > supports[0]
