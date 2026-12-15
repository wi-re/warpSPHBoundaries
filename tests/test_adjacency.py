from types import SimpleNamespace

import pytest
import torch
import warp as wp
from warpSPHCore._models import CapacityPolicy, DomainDescription
from warpSPHCore.autograd.stream import torchWarpCapture, torchWarpStream

from warpSPHBoundaries.fluxbridge import (
    Discretization,
    ElementGroups,
    INVALID,
    STALE,
    build_adjacency,
)

# Exact rational overlaps evaluated in Maple (maple/25_element_adjacency.mpl).
# Inputs are dyadic and identical in both runtime precisions.
MAPLE_ROWS = {
    ("triangles", False): [[], [], [0, 5], [], [0], [1], [], [1], [], [2], [], [],
                           [3], [3], [], [4], [1], [], []],
    ("polygons", False): [[], [], [], [], [0], [], [], [1], [], [], [], [],
                          [3], [], [], [4], [], [], []],
    ("discs", False): [[], [], [5], [], [0, 5], [1], [], [], [], [2], [], [],
                       [3], [], [], [4], [1], [], []],
    ("triangles", True): [[0, 5], [0, 5], [0, 5], [], [0], [1], [], [1], [2], [2], [2], [2],
                          [3], [3], [], [4], [1], [], []],
    ("polygons", True): [[0], [0], [], [], [0], [], [], [1], [], [], [], [],
                         [3], [], [], [4], [], [], []],
    ("discs", True): [[5], [5], [5], [], [0, 5], [1], [], [], [2], [2], [], [],
                      [3], [], [], [4], [1], [], []],
}


def groups_for(tensor, *geometries):
    bodies = [SimpleNamespace(discretization=geometry) for geometry in geometries]
    poses = tensor([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]] * len(bodies))
    groups = ElementGroups(bodies, device=str(poses.device))
    groups.update(poses)
    return groups, poses


def domain_for(tensor, periodic=False):
    lo, hi = tensor([0, 0]), tensor([1, 1])
    return DomainDescription(lo, hi, torch.tensor([periodic] * 2, device=lo.device), 2)


def rows_of(adjacency):
    csr = adjacency.csr
    counts, offsets = csr.numNeighbors.tolist(), csr.edgeOffsets.tolist()
    columns = csr.paddedJ.tolist()
    return [columns[start:start + count] for start, count in zip(offsets, counts)]


@pytest.mark.parametrize(("kind", "periodic"), MAPLE_ROWS)
def test_search_matches_exact_world_support_overlaps(tensor, kind, periodic):
    points = tensor([[[60, 8], [68, 8], [60, 16]], [[16, 16], [16, 24], [24, 16]],
                     [[40, 60], [48, 60], [40, 68]], [[24, 40], [32, 40], [32, 48]],
                     [[36, 36], [40, 36], [36, 40]], [[61, 8], [61, 14], [66, 8]]]) / 64
    radii = None
    if kind == "polygons":
        points = points[:, :2].contiguous()
    elif kind == "discs":
        points = points[:, :1].contiguous()
        radii = tensor([2, 4, 2, 4, 2, 4]) / 64
    descriptors = [
        Discretization(kind, points[:3], None if radii is None else radii[:3]),
        Discretization(kind, points[3:], None if radii is None else radii[3:]),
    ]
    groups, _ = groups_for(tensor, *descriptors)
    queries = tensor([[1, 9, 2], [-63, 10, 3], [65, 11, 2], [2, 13, 2], [60, 4, 4],
                      [18, 18, 1], [21, 21, 1], [16, 28, 4], [42, -1, 2], [42, 63, 2],
                      [40, 2, 2], [42, 4, 2], [27, 42, 2], [34, 44, 3], [39, 39, 1],
                      [39, 36, 1], [22, 18, 3], [0, 30, 3], [25, 5, 3]]) / 64
    domain = domain_for(tensor, periodic)
    adjacency = build_adjacency(groups[kind], queries[:, :2].contiguous(),
                                queries[:, 2].contiguous(), domain)
    assert wp.to_torch(adjacency.status).item() == 0
    expected = MAPLE_ROWS[kind, periodic]
    assert rows_of(adjacency) == expected
    assert adjacency.csr.numEdges == sum(map(len, expected))
    assert adjacency.csr.paddedJ[adjacency.csr.numEdges:].eq(-1).all()


def test_reuse_covers_support_growth_and_motion_of_both_sides(tensor):
    # An edge at y=0.25, a query at y=0.375. At build they are 1/8 apart.
    edge = Discretization("polygons", tensor([[[0.25, 0.25], [0.5, 0.25]]]))
    groups, poses = groups_for(tensor, edge)
    domain = domain_for(tensor)
    query = tensor([[0.375, 0.375]])
    support = tensor([0.0625])
    group = groups["polygons"]
    adjacency = build_adjacency(group, query, support, domain, verlet_scale=1.5)
    assert rows_of(adjacency) == [[]]
    assert adjacency.stale_flag(query, support, domain).item() == 0

    # Each object moves 1/64. Together they use the entire 1/32 margin.
    query[0, 1] -= 1 / 64
    poses[0, 1, 2] += 1 / 64
    groups.update(poses)
    assert adjacency.stale_flag(query, support, domain).item() == 0
    support[0] += 2 / 64
    assert adjacency.stale_flag(query, support, domain).item() == STALE
    rebuilt = build_adjacency(group, query, support, domain, prior=adjacency)
    assert rows_of(rebuilt) == [[0]]
    assert rows_of(adjacency) == [[]]
    assert rebuilt.stale_flag(query, support, domain).item() == 0

    assert rebuilt.stale_flag(query, support, domain, ordering_key=1).item() == STALE
    domain.periodic[0] = True
    assert rebuilt.stale_flag(query, support, domain).item() == STALE


def test_period_translation_preserves_list_but_rotation_invalidates_it(tensor):
    edge = Discretization("polygons", tensor([[[0.25, 0], [0.375, 0]]]))
    groups, poses = groups_for(tensor, edge)
    domain = domain_for(tensor, periodic=True)
    query = tensor([[0, 0.3125]])
    support = tensor([0.03125])
    group = groups["polygons"]
    adjacency = build_adjacency(group, query, support, domain, verlet_scale=1.5)
    assert rows_of(adjacency) == [[]]
    poses[0, 0, 2] = 1
    groups.update(poses)
    assert adjacency.stale_flag(query, support, domain).item() == 0

    # Same body centre. A 90 degree rotation brings the edge over the query.
    poses[0] = tensor([[0, -1, 1], [1, 0, 0], [0, 0, 1]])
    groups.update(poses)
    assert adjacency.stale_flag(query, support, domain).item() == STALE
    assert rows_of(build_adjacency(group, query, support, domain)) == [[0]]


def test_periodic_extent_and_bad_live_inputs_are_reported(tensor):
    edge = Discretization("polygons", tensor([[[0.25, 0.25], [0.75, 0.25]],
                                             [[0, 0.5], [0.515625, 0.5]]]))
    groups, _ = groups_for(tensor, edge)
    query = tensor([[0.5, 0.25]])
    support = tensor([0.03125])
    domain = domain_for(tensor)
    group = groups["polygons"]
    open_list = build_adjacency(group, query, support, domain)
    assert rows_of(open_list) == [[0]]
    assert wp.to_torch(open_list.status).item() == 0

    domain.periodic[0] = True
    assert open_list.stale_flag(query, support, domain).item() == (STALE | INVALID)
    invalid = build_adjacency(group, query, support, domain)
    assert wp.to_torch(invalid.status).item() == INVALID
    # The exact half-period edge is valid when on its own.
    single = Discretization("polygons", tensor([[[0.25, 0.25], [0.75, 0.25]]]))
    groups, _ = groups_for(tensor, single)
    valid = build_adjacency(groups["polygons"], query, support, domain)
    assert rows_of(valid) == [[0]]
    assert wp.to_torch(valid.status).item() == 0
    query[0, 1] = float("nan")
    assert valid.stale_flag(query, support, domain).item() == INVALID


def test_empty_queries_and_exactly_sized_lists(tensor):
    disc = Discretization("discs", tensor([[[0.5, 0.5]]]), tensor([0.125]))
    groups, _ = groups_for(tensor, disc)
    positions = tensor([[0, 0]])
    supports = tensor([0.03125])
    domain = domain_for(tensor)
    for n in (0, 1):
        search = build_adjacency(groups["discs"], positions[:n], supports[:n], domain, capacity=None)
        assert wp.to_torch(search.status).item() == 0
        assert search.csr.paddedJ.numel() == 0
        assert rows_of(search) == [[]] * n


def test_disc_search_keeps_closed_support_at_tangency(tensor):
    # The exact dyadic inputs checked in Maple. In FP32, forming the bound
    # centre + radius would round it just inside the physical disc.
    centre = 13421773 / 268435456
    radius = 16106127 / 536870912
    tangent = 7381975 / 67108864
    disc = Discretization("discs", tensor([[[centre, 0]]]), tensor([radius]))
    groups, _ = groups_for(tensor, disc)
    adjacency = build_adjacency(groups["discs"], tensor([[tangent, 0]]),
                                tensor([radius]), domain_for(tensor))
    assert rows_of(adjacency) == [[0]]


def test_captured_step_sees_new_pairs_and_pose_after_in_place_rebuild(tensor):
    positions = tensor([[0.3125, 0.25]])
    if not positions.is_cuda:
        pytest.skip("CUDA graph capture")
    supports = tensor([0.03125])
    edges = Discretization("polygons", tensor([[[0.25, 0.25], [0.375, 0.25]],
                                               [[0.5, 0.25], [0.625, 0.25]]]))
    groups, poses = groups_for(tensor, edges)
    domain = domain_for(tensor)
    group = groups["polygons"]
    policy = CapacityPolicy(inPlace=True)
    adjacency = build_adjacency(group, positions, supports, domain,
                                verlet_scale=1.5, capacity=policy)
    assert rows_of(adjacency) == [[0]]
    observed = torch.empty_like(adjacency.csr.paddedJ)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # The first reuse of a freshly built list can occur inside capture.
        stream.synchronize()
        with torchWarpStream(group.device), torchWarpCapture(graph):
            groups.update(poses)
            flag = adjacency.stale_flag(positions, supports, domain)
            observed.copy_(adjacency.csr.paddedJ)
        graph.replay()
        assert flag.item() == 0
        assert observed.tolist() == [0, -1]

        poses[0, 0, 2] = -0.25
        graph.replay()
        assert flag.item() == STALE
        rebuilt = build_adjacency(group, positions, supports, domain, prior=adjacency,
                                  verlet_scale=1.5, capacity=policy)
        assert rows_of(rebuilt) == [[1]]
        graph.replay()
        assert flag.item() == 0
        assert observed.tolist() == [1, -1]
