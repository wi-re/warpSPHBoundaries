"""C2 query-gradient pressure terms on the resolved moving-obstacle stencil."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs, oracle
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient, polygon_gradient


MASS = Request((0, 0))
AREA = Request((0, 0), profile="support")
GRADIENT = (Request((0, 0), (0,)), Request((0, 0), (1,)))
SPACING = 1./64
SUPPORT = 4*SPACING
RADIUS = .25
OBLIQUE_LATTICE = (15, 8)


def compare(got, ref, h, budget):
    observed = np.asarray(got, dtype=float)*h[:, None]
    expected = np.asarray(ref, dtype=float)*h[:, None]
    assert np.max(abs(observed-expected)/(1+abs(expected))) <= budget, (observed, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_oblique_pressure_gradient_and_polygon_limit(device, precision, budget, oracle, monkeypatch):
    center = np.zeros(2, dtype=precision)
    sites = np.array([OBLIQUE_LATTICE, [15, 7], [16, 8], [17, 8], [18, 8], [17, 0],
                      [16, 0], [14, 0], [12, 0], [20, 0], [0, 0]], dtype=precision)*SPACING
    h = np.full(len(sites), SUPPORT, dtype=precision)
    geo, search, grid, c, r, q, d = inputs([center], [RADIUS], sites, h, precision, device)
    ev = Evaluator(geo, (GRADIENT[1], MASS, GRADIENT[0], GRADIENT[1], AREA), precision=precision,
                   device=device, search=search)
    batch = ev.prepare_device(q, d, pair_capacity=len(sites))
    batch.launch()
    batch.check()
    raw = batch.numpy()
    np.testing.assert_array_equal(raw[:, 0], raw[:, 3])
    actual = raw[:, (2, 0)]
    ref = np.array([disc_gradient(center, RADIUS, x, z, 160) for x, z in zip(sites, h)])
    np.testing.assert_allclose(ref, [disc_gradient(center, RADIUS, x, z, 96) for x, z in zip(sites, h)],
                               atol=2e-13, rtol=2e-13)
    compare(actual, ref, h, budget)
    np.testing.assert_array_equal(actual[[8, 9, 10]], 0.)
    np.testing.assert_array_equal(actual[5:8, 1], 0.)
    assert np.dot(actual[0], sites[0]) < 0 and np.all(actual[0] < 0.)
    densities = [oracle(RADIUS/z, np.linalg.norm(x.astype(float)-center)/z, 128) for x, z in zip(sites, h)]
    np.testing.assert_allclose(raw[:, 1], densities, atol=budget, rtol=budget)
    # Constant positive particle and wall pressures. The pressure factor is
    # external to FluxBridge and acts radially away from the circular wall.
    pressure_factor = -2*.75/1.25
    force = pressure_factor*actual[0].astype(float)
    fref = pressure_factor*ref[0]
    np.testing.assert_allclose(force, fref, atol=0., rtol=budget)
    assert np.dot(force, sites[0]) > 0
    assert abs(force[0]*sites[0, 1]-force[1]*sites[0, 0]) <= budget*np.linalg.norm(force)*np.linalg.norm(sites[0])
    assert not batch.pairs.size and not batch.work.size and not batch.neighbors.build_reverse

    caller = ev.bind_device(batch.neighbors)
    stream = ev.prepare_streamed_device(q, d, query_capacity=4, pair_capacity=4)
    out = wp.empty_like(batch.values)
    status = wp.zeros(1, dtype=int, device=device)
    caller.launch(out=out, status=status)
    stream.launch()
    caller.check()
    stream.check()
    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        batch.launch()
        caller.launch(out=out, status=status)
        stream.launch()
    np.testing.assert_array_equal(raw, out.numpy())
    np.testing.assert_array_equal(raw, stream.values.numpy())

    real = getattr(wp, precision)
    mesh_errors = []
    for sides in (64, 256, 1024, 4096):
        angles = np.arange(sides)*(2*np.pi/sides)
        vertices = (RADIUS*np.column_stack((np.cos(angles), np.sin(angles)))).astype(precision)
        edges = np.stack((vertices, np.roll(vertices, -1, axis=0)), axis=1)
        independent = polygon_gradient(edges, sites[0].astype(float), float(h[0]), 32)
        np.testing.assert_allclose(independent, polygon_gradient(edges, sites[0].astype(float), float(h[0]), 20),
                                   atol=1e-12, rtol=1e-12)
        # The 4,096-side FP32 mesh crosses the public polygon minimum
        # edge span/support of .01. Its independent mesh error remains useful.
        if precision == "float64" or sides <= 1024:
            polygon = Geometry.polygon(wp.array(edges, dtype=real, device=device))
            poly_search = DeviceSearch(polygon, particle_grid=grid, cell_width=grid.width,
                                       support_bound=grid.bound, cell_capacity=sides*64, device=device)
            pb = Evaluator(polygon, GRADIENT, precision=precision, device=device, search=poly_search
                           ).prepare_device(q, d, pair_capacity=sides*len(q))
            pb.launch()
            pb.check()
            compare(pb.numpy()[:1], independent[None, :], h[:1], budget)
        mesh_errors.append(np.linalg.norm(independent-ref[0])/np.linalg.norm(ref[0]))
    assert np.all(np.array(mesh_errors[1:]) < .15*np.array(mesh_errors[:-1]))
    assert mesh_errors[-1] <= 8e-6

    # Checked refresh scales the physical gradient by inverse length.
    r.assign(np.array([RADIUS/2], dtype=precision))
    q.assign(np.pad(sites/2, ((0, 0), (0, 1))))
    d.assign(h/2)
    grid.update(sites/2, h/2)
    with monkeypatch.context() as patch:
        block(patch, geo.device, True)
        geo.update_device(c, r)
        search.rebuild_device()
        batch.update_device(q, d)
        batch.launch()
    batch.check()
    compare(batch.numpy()[:, (2, 0)], 2*ref, h/2, budget)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_gradient_domain_and_named_guard(device, precision, budget):
    for ratio in (1., 1.125, 1.5, 2., 7., 16.):
        radius = ratio*SUPPORT
        heights = [-1., -.875, -.65, -.6, -.5, -.25, 0., .25, .5, .6, .65, .875, 1., 1.125]
        radii = np.maximum(0., radius+SUPPORT*np.array(heights))
        points = np.vstack((radii[:, None]*[.6, .8], [0., 0.])).astype(precision)
        h = np.full(len(points), SUPPORT, dtype=precision)
        geo, search, _, _, _, q, d = inputs([[0., 0.]], [radius], points, h, precision, device)
        evalr = Evaluator(geo, GRADIENT, precision=precision, device=device, search=search)
        batch = evalr.prepare_device(q, d, pair_capacity=len(points))
        batch.launch()
        batch.check()
        ref = np.array([disc_gradient([0., 0.], radius, x, SUPPORT, 128) for x in points])
        compare(batch.numpy(), ref, h, budget)
        np.testing.assert_array_equal(batch.numpy()[-1], 0.)
        assert np.all(np.einsum("ij,ij->i", points, batch.numpy()) <= 0.)

    points = [[0., 0.], [3*SUPPORT, 0.]]
    geo, search, _, _, _, q, d = inputs([[0., 0.]], [.5*SUPPORT], points, [SUPPORT]*2, precision, device)
    ev = Evaluator(geo, GRADIENT, precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, d, pair_capacity=2)
    batch.launch()
    batch.check()
    np.testing.assert_array_equal(batch.numpy(), 0.)

    geo, search, _, _, _, q, d = inputs([[0., 0.]], [.0625*SUPPORT], [[SUPPORT, 0.]], [SUPPORT], precision, device)
    ev = Evaluator(geo, (MASS, *GRADIENT), precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, d, pair_capacity=1)
    batch.launch()
    with pytest.raises(ValueError, match="0.125 <= radius/support <= 16"):
        batch.check()
    assert np.isnan(batch.numpy()).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_disc_gradient_adds_separate_intersecting_obstacles(device, precision, budget):
    centers = np.array([[0., 0.], [0., .03125]], dtype=precision)
    query = np.array([OBLIQUE_LATTICE], dtype=precision)*SPACING
    h = np.array([SUPPORT], dtype=precision)
    geo, search, _, _, _, q, d = inputs(centers, [RADIUS]*2, query, h, precision, device)
    ev = Evaluator(geo, GRADIENT, precision=precision, device=device, search=search)
    batch = ev.prepare_device(q, d, pair_capacity=2)
    batch.launch()
    batch.check()
    assert batch.neighbors.check() == 2
    expected = np.array([disc_gradient(c, RADIUS, query[0], SUPPORT, 128) for c in centers])
    assert np.all(expected < 0.)
    compare(batch.numpy(), expected.sum(axis=0, keepdims=True), h, budget)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_sub_support_disc_gradients(device, precision, budget, oracle):
    for ratio in (.125, .25, .375, .5, .625, .75, .875, .9375, .999):
        radius = float(np.dtype(precision).type(ratio*SUPPORT))
        distance = np.linspace(0., radius+SUPPORT, 113)
        points = (distance[:, None]*[15/17,8/17]).astype(precision)
        if ratio == .625:
            # Physically significant complete arc near the old lower
            # elliptic chart boundary, with independently typed coordinates.
            extra = [.021731387823820114,.011590073816478252]
            points = np.vstack((points,np.array(extra,dtype=precision)))
        support = np.full(len(points),SUPPORT,dtype=precision)
        geo,search,_,_,_,q,d = inputs([[0,0]],[radius],points,support,precision,device)
        ev = Evaluator(geo,(MASS,*GRADIENT),precision=precision,device=device,search=search)
        batch = ev.prepare_device(q,d,pair_capacity=len(points))
        batch.launch()
        batch.check()
        ref = np.array([disc_gradient([0,0],radius,x,SUPPORT,160) for x in points])
        actual = batch.numpy()
        compare(actual[:,1:],ref,support,budget)
        density = [oracle(radius/SUPPORT,np.linalg.norm(p.astype(float))/SUPPORT,128) for p in points]
        np.testing.assert_allclose(actual[:,0],density,atol=budget,rtol=budget)
        np.testing.assert_array_equal(actual[0,1:],0.)
        assert np.all(np.einsum("ij,ij->i",points,actual[:,1:])<=0.)
