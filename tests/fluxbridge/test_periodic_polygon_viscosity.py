"""Query-reduced C2 viscosity moments on authored periodic polygons."""
import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request, monomials
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.validation.periodic_power5 import _unit_complement, _unit_images, fixture
from warpSPHBoundaries.validation.power5 import _oracle_samples, scalar_oracle


def reference(rectangles, points, supports, requests, kernel, extent, order):
    """Integrate disjoint physical rectangles or their clipped complement."""
    profiles = tuple(dict.fromkeys(r.profile for r in requests))
    groups = tuple((profile, [(i, r) for i, r in enumerate(requests) if r.profile == profile])
                   for profile in profiles)
    values = []
    for point, support in zip(points, supports):
        boxes = list(_unit_images(rectangles, point, support))
        if extent == 'outside':
            boxes = list(_unit_complement(boxes))
        total = np.zeros(len(requests))
        for lower, upper in boxes:
            x0, y0 = lower
            x1, y1 = upper
            polygon = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
            for profile, columns in groups:
                if profile in ('viscosity_morris', 'viscosity_alpha'):
                    coords, weights = _oracle_samples(polygon, (0., 0.), order, kernel, profile)
                    for i, request in columns:
                        x, y = request.alpha
                        total[i] += np.sum(weights[0] * coords[0]**x * coords[1]**y)
                else:
                    for i, request in columns:
                        total[i] += scalar_oracle(polygon, (0., 0.), order, kernel=kernel, profile=profile,
                                                  alpha=request.alpha, derivative=request.derivative)
        values.append(total)
    return np.array(values)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('mixed', (False, True))
@pytest.mark.parametrize('layout', ('compact', 'spanning'))
@pytest.mark.parametrize('profile', ('viscosity_morris', 'viscosity_alpha'))
def test_periodic_raw_viscosity_moments(device, precision, budget, mixed, layout, profile, monkeypatch):
    kernel = "w2"
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    array = lambda value, dtype=real: wp.array(value, dtype=dtype, device=device)
    directed, seams, rectangles, center, sites = fixture(layout)
    moved, *_ = fixture(layout, shifted_cut=True)
    points = sites.astype(precision)
    shifted = points[::-1].copy()
    shifted[::2, 0] += 4
    support = np.full(len(points), .375, dtype=precision)
    short = np.full_like(support, .34375)
    if profile == 'viscosity_alpha':
        powers = tuple(a for a in monomials(2, 4) if sum(a) >= 2)
    else:
        powers = monomials(2, 2)
    requests = tuple(Request(a, profile=profile) for a in powers)
    if mixed:
        z = (0, 0)
        coupled = (
            Request(z), *(Request(z, (j,)) for j in range(2)),
            *(Request(a, (j,)) for a in ((1, 0), (0, 1)) for j in range(2)),
            *(Request(z, (j,), profile='cone') for j in range(2)),
            *(Request(z, (j, j)) for j in range(2)),
            *(Request(z, (j,), profile='kernel_power5') for j in range(2)),
            Request(z, profile='support'),
        )
        requests = coupled + requests
    scales = np.array([r.scale for r in requests])
    phases = [(directed, points, support)]
    if seams is not None:
        phases.append((moved, points, support))
    phases.append((moved, shifted, short))

    for solid in ('inside', 'outside'):
        polygon = Geometry.polygon(array(directed), solid=solid,
                                   periodic_seams=None if seams is None else array(seams, int))
        folded = points.copy()
        folded[:, 0] = (folded[:, 0] + 2) % 4 - 2
        grid = ParticleHashFixture(folded, support, precision=precision, device=device,
                                   qmin=(-2, -2), cells=(8, 8), width=.5, bound=.4375)
        search = DeviceSearch(polygon, particle_grid=grid, cell_width=grid.width, support_bound=grid.bound,
                              frame=(array(center), array(np.eye(2))), periodic=array([True, False], bool),
                              domain_max=array([2, 2]), cell_capacity=1024, image_capacity=64, device=device)
        world, h = array(points), array(support)
        local = wp.empty(len(points), dtype=vec, device=device)
        status = wp.empty(1, dtype=int, device=device)
        search.local_queries_device(world, out=local, status=status)
        evaluator = Evaluator(polygon, requests, kernel=kernel, precision=precision, device=device, search=search)
        batch = evaluator.prepare_device(local, h, pair_capacity=128)
        windows = evaluator.prepare_streamed_device(local, h, query_capacity=4, pair_capacity=64)
        batch.launch()
        windows.launch()
        if not mixed:
            # Callers may still request explicit edge contributions in their own array.
            edge_values = wp.empty((batch.count, len(requests)), dtype=real, device=device)
            reduced = wp.empty_like(batch.values)
            edge_values.fill_(float('nan'))
            batch.integrate_into(edge_values)
            wp.launch(batch.reduce_polygon, batch.query_count,
                      inputs=[batch.q, batch.h, evaluator.facets, getattr(polygon, 'cut_chart', None),
                              batch.offsets, edge_values, batch.status, reduced], device=device)
            units = support.astype(float)[:, None]**(-scales)
            np.testing.assert_allclose(reduced.numpy()*units, batch.numpy()*units, rtol=budget, atol=budget)
        else:
            with pytest.raises(NotImplementedError, match="query reduction"):
                batch.integrate_into(batch.pairs)
        for step, (current_edges, current_points, current_support) in enumerate(phases):
            fine = reference(rectangles, current_points, current_support, requests, kernel, solid, 160)
            coarse = reference(rectangles, current_points, current_support, requests, kernel, solid, 112)
            np.testing.assert_allclose(coarse, fine, rtol=2.e-11, atol=2.e-11)
            assert np.all(np.max(np.abs(fine), axis=0) > 1.e-6)
            if step:
                folded = current_points.copy()
                folded[:, 0] = (folded[:, 0] + 2) % 4 - 2
                grid.update(folded, current_support)
                world.assign(array(current_points))
                h.assign(array(current_support))
                if seams is not None:
                    polygon.update_device(array(current_edges))
                    search.rebuild_device()
                search.local_queries_device(world, out=local, status=status)
                batch.update_device(local, h)
            with monkeypatch.context() as patch:
                block(patch, wp.get_device(device), True)
                batch.launch()
                windows.launch()
            batch.check()
            windows.check()
            assert status.numpy()[0] == 0
            assert batch.pairs.capacity == batch.work.capacity == 0
            assert all(window.pairs.capacity == window.work.capacity == 0 for window in windows.batches)
            np.testing.assert_array_equal(windows.values.numpy(), batch.numpy())
            normalized = batch.numpy().astype(float) * current_support.astype(float)[:, None]**(-scales)
            np.testing.assert_allclose(normalized, fine, rtol=budget, atol=budget)


@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('solid,profile', [('inside','viscosity_morris'),('outside','viscosity_alpha')])
def test_sparse_wall_matches_dense_query_reduction(precision,budget,solid,profile):
    if not wp.is_cuda_available():
        pytest.skip('sparse query scheduling is CUDA-specific')
    device = 'cuda:0'
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(values,dtype=real):
        return wp.array(values,dtype=dtype,device=device)

    edges,seams,rectangles,center,sites = fixture('spanning')
    coord = np.linspace(-2,2,64,endpoint=False,dtype=precision) + 1/32
    x,y = np.meshgrid(coord,coord)
    points = np.column_stack((x.ravel(),y.ravel()))
    points[:len(sites)] = sites
    points[:,0] = (points[:,0]+2)%4-2
    supports = np.full(len(points),.046875,dtype=precision)
    mesh = Geometry.polygon(array(edges),solid=solid,periodic_seams=array(seams,int))
    grid = ParticleHashFixture(points,supports,precision=precision,device=device,
                               qmin=(-2,-2),cells=(8,8),width=.5,bound=.125)
    search = DeviceSearch(mesh,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          frame=(array(center),array(np.eye(2))),periodic=array([True,False],bool),
                          domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
    powers = monomials(2,2) if profile=='viscosity_morris' else tuple(a for a in monomials(2,4) if sum(a)>=2)
    requests = tuple(Request(a,profile=profile) for a in powers)
    evaluator = Evaluator(mesh,requests,kernel='w2',precision=precision,device=device,search=search)
    q = wp.empty(len(points),dtype=vec,device=device)
    status = wp.zeros(1,dtype=int,device=device)
    search.local_queries_device(array(points),out=q,status=status)
    h = array(supports)
    sparse = evaluator.prepare_device(q,h,pair_capacity=512)
    dense = evaluator.prepare_device(q,h,pair_capacity=1024)
    assert sparse.indexed_viscosity_actions is not None and dense.indexed_viscosity_actions is None
    for current in (supports,supports*.75):
        if current is not supports:
            h.assign(array(current))
            grid.update(points,current)
            for batch in (sparse,dense):
                batch.update_device(q,h)
        for batch in (sparse,dense):
            batch.values.fill_(float('nan'))
            batch.launch()
            batch.check()
            assert batch.pairs.capacity==batch.work.capacity==0
        result = sparse.numpy()
        np.testing.assert_array_equal(result,dense.numpy())
        assert np.isfinite(result).all()
        expected = reference(rectangles,points[:len(sites)],current[:len(sites)],requests,'w2',solid,160)
        scales = np.array([r.scale for r in requests])
        np.testing.assert_allclose(result[:len(sites)]*current[:len(sites),None].astype(float)**(-scales),
                                   expected,rtol=budget,atol=budget)
