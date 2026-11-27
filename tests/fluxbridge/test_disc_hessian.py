"""Resolved-disc query Hessians and the physical mirror Laplacian."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs, oracle
from test_disc_gradient import AREA, GRADIENT, MASS, OBLIQUE_LATTICE, RADIUS, SPACING, SUPPORT
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient, disc_hessian, polygon_hessian


HESSIAN = (Request((0, 0), (0, 0)), Request((0, 0), (0, 1)), Request((0, 0), (1, 1)))


def reference(center, radius, queries, h, order=160):
    return np.array([disc_hessian(center, radius, x, z, order) for x, z in zip(queries, h)])


def compare(actual, expected, h, budget):
    scaled = h.astype(float)[:, None]**2
    entries = expected[:, (0, 0, 1), (0, 1, 1)]
    assert np.max(abs(actual-entries)*scaled/(1+abs(entries)*scaled)) <= budget, (actual, entries)
    trace = np.trace(expected, axis1=1, axis2=2)
    actual_trace = actual[:, 0].astype(float)+actual[:, 2]
    assert np.max(abs(actual_trace-trace)*scaled[:, 0]/(1+abs(trace)*scaled[:, 0])) <= budget


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_oblique_mirror_laplacian_and_refined_polygon(device, precision, budget, oracle, monkeypatch):
    sites = np.array([OBLIQUE_LATTICE, [15,7], [16,8], [17,8], [18,8], [17,0], [16,0],
                      [14,0], [12,0], [20,0], [0,0]], dtype=precision)*SPACING
    center = np.zeros(2, dtype=precision)
    h = np.full(len(sites), SUPPORT, dtype=precision)
    geo, search, grid, c, r, x, d = inputs([center], [RADIUS], sites, h, precision, device)
    terms = (MASS, *GRADIENT, *HESSIAN, Request((0,0),(1,0)), AREA)
    ev = Evaluator(geo, terms, precision=precision, device=device, search=search)
    batch = ev.prepare_device(x,d,pair_capacity=len(sites))
    batch.launch()
    batch.check()
    values = batch.numpy()
    np.testing.assert_array_equal(values[:, 4], values[:, 6])
    expected = reference(center,RADIUS,sites,h)
    np.testing.assert_allclose(expected,reference(center,RADIUS,sites,h,96),atol=1e-10,rtol=1e-12)
    compare(values[:, 3:6],expected,h,budget)
    np.testing.assert_array_equal(values[5:8,4],0.)
    np.testing.assert_array_equal(values[[8,9,10],3:6],0.)
    expected_gradient = np.array([disc_gradient(center,RADIUS,s,z,160) for s,z in zip(sites,h)])
    np.testing.assert_allclose(values[:,1:3]*h[:,None],expected_gradient*h[:,None],rtol=budget,atol=budget)
    expected_mass = [oracle(RADIUS/float(z),np.linalg.norm(s.astype(float))/float(z),128) for s,z in zip(sites,h)]
    np.testing.assert_allclose(values[:,0],expected_mass,rtol=budget,atol=budget)
    lap = values[0,3]+values[0,5]
    assert lap > 0.
    relative = np.array([.375,-.5])
    acceleration = (-2*.0625*.875/1.25)*lap*relative
    reference_acceleration = (-2*.0625*.875/1.25)*np.trace(expected[0])*relative
    np.testing.assert_allclose(acceleration,reference_acceleration,rtol=budget,atol=0.)
    assert acceleration@relative < 0.
    assert not batch.pairs.size and not batch.work.size and not batch.neighbors.build_reverse

    caller = ev.bind_device(batch.neighbors)
    stream = ev.prepare_streamed_device(x,d,query_capacity=4,pair_capacity=4)
    out, status = wp.empty_like(batch.values),wp.zeros(1,dtype=int,device=device)
    caller.launch(out=out,status=status)
    stream.launch()
    with monkeypatch.context() as patch:
        block(patch,geo.device,True)
        batch.launch()
        caller.launch(out=out,status=status)
        stream.launch()
    caller.check()
    stream.check()
    np.testing.assert_array_equal(values,out.numpy())
    np.testing.assert_array_equal(values,stream.values.numpy())

    errors = []
    real = getattr(wp,precision)
    for sides in (64,256,1024,4096):
        angles = np.arange(sides)*(2*np.pi/sides)
        vertices = (RADIUS*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
        edges = np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
        exact_polygon = polygon_hessian(edges,sites[0].astype(float),float(h[0]),32)
        np.testing.assert_allclose(exact_polygon,polygon_hessian(edges,sites[0].astype(float),float(h[0]),20),
                                   rtol=1e-12,atol=1e-10)
        errors.append(np.linalg.norm(exact_polygon-expected[0])/np.linalg.norm(expected[0]))
        if precision == "float64" or sides <= 1024:
            poly = Geometry.polygon(wp.array(edges,dtype=real,device=device))
            ss = DeviceSearch(poly,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              cell_capacity=sides*64,device=device)
            pb = Evaluator(poly,HESSIAN,precision=precision,device=device,search=ss
                           ).prepare_device(x,d,pair_capacity=sides*len(sites))
            pb.launch()
            pb.check()
            compare(pb.numpy()[:1],exact_polygon[None,:,:],h[:1],budget)
    assert np.all(np.array(errors[1:])<.16*np.array(errors[:-1]))
    assert errors[-1]<1e-5

    r.assign(np.array([RADIUS/2],dtype=precision))
    x.assign(np.pad(sites/2,((0,0),(0,1))))
    d.assign(h/2)
    grid.update(sites/2,h/2)
    with monkeypatch.context() as patch:
        block(patch,geo.device,True)
        geo.update_device(c,r)
        search.rebuild_device()
        batch.update_device(x,d)
        batch.launch()
    batch.check()
    compare(batch.numpy()[:,3:6],4*expected,h/2,budget)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_hessian_resolved_shapes_and_small_discs(device,precision,budget,oracle):
    for ratio in (.125,.25,.375,.5,.625,.75,.875,.9375,.999,1.,1.125,1.5,2.,7.,16.):
        radius = ratio*SUPPORT
        offsets = np.array([-1.,-.96,-.875,-.6,-.25,0.,.25,.6,.875,.96,1.])
        q = np.vstack(((radius+offsets*SUPPORT)[:,None]*[.6,.8],[0.,0.])).astype(precision)
        if ratio == 16.:
            # Resolved oblique wall point where rounding hypot before
            # subtracting the solid radius used to move the physical trace.
            near = (ratio-.015625)*SUPPORT*np.array([15/17,8/17])
            q = np.vstack((near.astype(precision),q))
        if ratio < 1.:
            radial = np.linspace(0.,ratio+1.,101)
            if ratio == .375:
                radial = np.r_[radial,.50875]
            if ratio == .625:
                radial = np.r_[radial,.69875]
            q = (radial[:,None]*SUPPORT*np.array([15/17,8/17])).astype(precision)
            exact = SUPPORT*np.array([[1.-ratio,0.],[1.+ratio,0.],[0.,0.]],dtype=precision)
            q = np.vstack((q,exact))
        h = np.full(len(q),SUPPORT,dtype=precision)
        geo,search,_,_,_,x,d = inputs([[0,0]],[radius],q,h,precision,device)
        requests = (MASS,*GRADIENT,*HESSIAN) if ratio < 1. else HESSIAN
        batch = Evaluator(geo,requests,precision=precision,device=device,search=search
                          ).prepare_device(x,d,pair_capacity=len(q))
        batch.launch()
        batch.check()
        values = batch.numpy()
        compare(values[:,-3:],reference([0,0],float(np.asarray(radius,dtype=precision)),q,h),h,budget)
        if ratio < 1.:
            typed_radius = float(np.asarray(radius,dtype=precision))
            expected_gradient = np.array([disc_gradient([0,0],typed_radius,p,SUPPORT,160) for p in q])
            mass = [oracle(typed_radius/SUPPORT,np.linalg.norm(p.astype(float))/SUPPORT,128) for p in q]
            np.testing.assert_allclose(values[:,0],mass,atol=budget,rtol=budget)
            np.testing.assert_allclose(values[:,1:3]*SUPPORT,expected_gradient*SUPPORT,atol=budget,rtol=budget)
        centre = values[-1,-3:]
        assert centre[1] == 0. and centre[0] == centre[2]
        if ratio >= 1.:
            np.testing.assert_array_equal(centre,0.)
        else:
            assert centre[0] < 0.

    q = [[SUPPORT,0.]]
    g,s,_,_,_,x,h = inputs([[0,0]],[.0625*SUPPORT],q,[SUPPORT],precision,device)
    batch = Evaluator(g,HESSIAN,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
    batch.launch()
    with pytest.raises(ValueError,match="0.125 <= radius/support <= 16"):
        batch.check()
