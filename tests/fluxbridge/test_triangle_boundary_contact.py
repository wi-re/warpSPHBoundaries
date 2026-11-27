"""Closed triangular solids with mesher-authored exterior sides."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from test_resident_search import DEVICES, TYPES, block, search_for


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_contact_on_union_and_internal_diagonal(device, precision, budget, monkeypatch):
    real = getattr(wp, precision)
    # The second triangle is clockwise. The common diagonal is side 2 in both.
    coords = np.array([[[0, 0], [2, 0], [2, 1]], [[0, 0], [0, 1], [2, 1]]])
    source = wp.array(coords, dtype=real, device=device)
    sides = wp.array([0, 1, 4, 3], dtype=wp.int32, device=device)
    geometry = Geometry(source, 2, boundary_sides=sides)
    assert geometry.array_bytes == Geometry(source, 2).array_bytes + sides.capacity
    sides.fill_(-1)  # The geometry owns the topology snapshot.
    positions = np.array([[1, .5], [.75, 1.25], [0, .375], [2.25, 1.25], [3, .25]])
    supports = np.full(len(positions), .25)
    search, _ = search_for(geometry, positions, supports)
    ev = Evaluator(geometry, [Request((0, 0))], precision=precision, device=device, search=search)
    q = wp.array(np.pad(positions, ((0, 0), (0, 1))), dtype=ev.api.vec, device=device)
    h = wp.array(supports, dtype=real, device=device)
    batch = ev.prepare_device(q, h, pair_capacity=2*len(q))
    d = wp.empty_like(h)
    n = wp.empty_like(q)
    feature = wp.empty(len(q), dtype=wp.int32, device=device)
    overlap = wp.empty(len(q), dtype=wp.bool, device=device)
    batch.contact_device(d, n, feature, solid_support=overlap)
    with monkeypatch.context() as patch:
        block(patch, wp.get_device(device), True)
        batch.contact_device(d, n, feature, solid_support=overlap)
    batch.check()
    np.testing.assert_allclose(d.numpy(), [-.5, .25, 0, np.sqrt(.125), 1], atol=budget, rtol=budget)
    diag = 1/np.sqrt(2)
    np.testing.assert_allclose(n.numpy(), [[0,-1,0], [0,1,0], [-1,0,0], [diag,diag,0], [1,0,0]], atol=budget, rtol=budget)
    np.testing.assert_array_equal(feature.numpy(), [0,2,3,1,1])
    np.testing.assert_array_equal(overlap.numpy(), [True,False,True,False,False])

    # Reflect the geometry while preserving vertex labels and feature ownership.
    # Same-layout update invalidates the old search. Bounds/queries are rebuilt
    # before using the reflected, oppositely wound physical triangles.
    reflected = coords.copy()
    reflected[:, :, 0] = 2 - reflected[:, :, 0]
    geometry.update_device(wp.array(reflected, dtype=real, device=device))
    batch.contact_device(d, n, feature, solid_support=overlap)
    assert np.isnan(d.numpy()).all()
    np.testing.assert_array_equal(feature.numpy(), -1)
    assert not overlap.numpy().any()
    search.rebuild_device()
    batch.update_device(q, h)
    batch.contact_device(d, n, feature)
    batch.check()
    np.testing.assert_allclose(d.numpy(), [-.5,.25,0,np.sqrt(.125),1], atol=budget, rtol=budget)
    np.testing.assert_array_equal(feature.numpy(), [0,2,1,2,3])


@pytest.mark.parametrize('device', DEVICES)
def test_boundary_side_guards(device):
    coords = wp.array([[[0, 0], [2, 0], [1, 1]]], dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match='boundary_sides'):
        Geometry(coords, 2, boundary_sides=wp.zeros(3, dtype=wp.int64, device=device))
    with pytest.raises(ValueError, match='boundary_sides'):
        Geometry(coords, 2, boundary_sides=wp.zeros(2, dtype=wp.int32, device=device))
    for ids in ([-1, 0, 1], [0, 1, 3]):
        sides = wp.array(ids, dtype=wp.int32, device=device)
        marked = Geometry(coords, 2, boundary_sides=sides)
        with pytest.raises(ValueError):
            marked.check()
        marked.update_device(coords)
        with pytest.raises(ValueError):
            marked.check()
    q = wp.zeros(1, dtype=wp.vec3, device=device)
    h = wp.ones(1, dtype=wp.float32, device=device)
    d = wp.empty_like(h)
    n = wp.empty_like(q)
    f = wp.empty(1, dtype=wp.int32, device=device)
    flag = wp.empty(1, dtype=wp.bool, device=device)
    # Out-of-range side IDs must gate the traversal before any facet load.
    search, grid = search_for(marked, [[0, 0]], [1])
    ev = Evaluator(marked, [Request((0, 0))], precision='float32', device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=1)
    batch.contact_device(d,n,f,solid_support=flag)
    assert np.isnan(d.numpy()).all() and np.isnan(n.numpy()).all()
    assert f.numpy()[0] == -1 and not flag.numpy()[0]
    geometry = Geometry(coords, 2)
    search, _ = search_for(geometry, None, None, grid=grid)
    ev = Evaluator(geometry, [Request((0, 0))], precision='float32', device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=1)
    with pytest.raises(NotImplementedError, match='exterior boundary_sides'):
        batch.contact_device(None, None, None)
    # An image-aware search may integrate triangles; its periodic contact
    # feature would also need an image identity.
    marked = Geometry(coords, 2, boundary_sides=wp.array([0,1,2],dtype=wp.int32,device=device))
    search, _ = search_for(marked, None, None, grid=grid)
    ev = Evaluator(marked, [Request((0, 0))], precision='float32', device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=1)
    for owned in (marked.boundary_sides, search.work_elements):
        with pytest.raises(ValueError, match='overlap'):
            batch.contact_device(d, n, owned[:1])
    search = DeviceSearch(marked, particle_grid=grid, cell_width=grid.width,
                          support_bound=grid.bound, cell_capacity=1024, device=device,
                          periodic=wp.array([True,False],dtype=wp.bool,device=device),
                          domain_max=wp.array([32,32],dtype=wp.float32,device=device), image_capacity=9)
    ev = Evaluator(marked, [Request((0, 0))], precision='float32', device=device, search=search)
    batch = ev.prepare_device(q, h, pair_capacity=1)
    with pytest.raises(NotImplementedError, match='periodic triangle mesh'):
        batch.contact_device(None, None, None)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_tank_with_inner_and_outer_wall(device, precision, budget):
    # Same 3x3 grid of cells with the centre omitted as scene.domains.domain_scene("volume", ...).
    triangles = []
    sides = []
    for i in range(3):
        for j in range(3):
            if (i, j) == (1, 1):
                continue
            bl, br = [i,j], [i+1,j]
            tl, tr = [i,j+1], [i+1,j+1]
            base = 3 * len(triangles)
            triangles.extend([[bl,br,tr], [bl,tr,tl]])
            if j == 0 or (i,j) == (1,2):
                sides.append(base)
            if i == 2 or (i,j) == (0,1):
                sides.append(base+1)
            if j == 2 or (i,j) == (1,0):
                sides.append(base+4)
            if i == 0 or (i,j) == (2,1):
                sides.append(base+5)
    real = getattr(wp, precision)
    geometry = Geometry(wp.array(triangles, dtype=real, device=device), 2,
                        boundary_sides=wp.array(sides, dtype=wp.int32, device=device))
    positions = [[.75,.75], [1.5,1.125], [3.5,3.5]]
    supports = [.125,.125,.125]
    search, _ = search_for(geometry, positions, supports)
    ev = Evaluator(geometry, [Request((0,0))], precision=precision, device=device, search=search)
    q = wp.array(np.pad(positions, ((0,0),(0,1))), dtype=ev.api.vec, device=device)
    h = wp.array(supports, dtype=real, device=device)
    batch = ev.prepare_device(q,h,pair_capacity=len(q)*len(triangles))
    dist, normal = wp.empty_like(h), wp.empty_like(q)
    feature = wp.empty(len(q), dtype=wp.int32, device=device)
    solid = wp.empty(len(q), dtype=wp.bool, device=device)
    batch.contact_device(dist, normal, feature, solid_support=solid)
    batch.check()
    diag = 1/np.sqrt(2)
    np.testing.assert_allclose(dist.numpy(), [-np.sqrt(.125),.125,np.sqrt(.5)], atol=budget,rtol=budget)
    np.testing.assert_allclose(normal.numpy(), [[diag,diag,0],[0,1,0],[diag,diag,0]], atol=budget,rtol=budget)
    np.testing.assert_array_equal(solid.numpy(), [True,False,False])
