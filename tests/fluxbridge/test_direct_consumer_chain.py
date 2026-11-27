"""Complete canonical constant field/material chains before cost comparisons."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Evaluator,Request,ResistanceMaterial,local_response
from test_direct_triangle_adoption import prepare,REQUESTS
from test_resident_search import DEVICES,TYPES,block


@pytest.mark.parametrize("device", DEVICES)
def test_constant_snapshot_c6_weights_on_clipped_triangles(device):
    from direct_triangle_reference import boundary_oracle
    from warpSPHBoundaries.fluxbridge import FieldEvaluator, PolynomialField

    vertices = np.array([[[0, 0], [.8, 0], [0, .8]],
                         [[.8, 0], [.8, .8], [0, .8]],
                         [[-.6, 0], [-.1, 0], [-.6, .7]]], dtype=np.float32)
    queries = np.array([[.18, .22], [.65, .4], [3, 3]], dtype=np.float32)
    supports = np.array([.9, .8, .9], dtype=np.float32)
    coefficients = np.array([[1, .4], [-.3, .7], [.8, -.2]], dtype=np.float32)
    raw, _, q, h = prepare(vertices, queries, supports, REQUESTS, "float32", device, "w6")
    ev = raw.evaluator
    field = PolynomialField.constant(ev.geometry, wp.array(coefficients, dtype=wp.float32, device=device))
    weights = np.array([[boundary_oracle(tuple(v.astype(float).ravel()), tuple(x.astype(float)),
                                         float(r), 8, 96) for v in vertices]
                        for x, r in zip(queries, supports)])
    loads = wp.ones((len(queries), 2), dtype=wp.float32, device=device)
    volumes = wp.ones(len(queries), dtype=wp.float32, device=device)
    for column, derivative in enumerate(((), (0,), (1,), (0, 0), (0, 1), (1, 1))):
        owner = FieldEvaluator(field, derivative=derivative, precision="float32", device=device,
                               kernel="w6", search=ev.device_search)
        expected = weights[:, :, column]
        for cache in (False, True):
            batch = owner.prepare_device(q, h, pair_capacity=9, transpose=cache)
            assert owner.evaluator.plan is None and batch.work.size == 0
            assert batch.field_weights.size == (9 if cache else 0)
            if not cache:
                assert batch.pairs.size == batch.moments.size == 0
                with pytest.raises(RuntimeError, match="retain no pair results"):
                    batch.reduce_into()
            values = batch.launch()
            out = wp.empty_like(owner.coefficients)
            batch.transpose_device(loads, volumes, out)
            batch.check()
            np.testing.assert_allclose(values.numpy(), expected @ coefficients, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(out.numpy()[:, 0], expected.T @ np.ones((3, 2)), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision,budget", TYPES)
def test_cached_load_reduction_long_uneven_rows(device, precision, budget):
    from direct_triangle_reference import boundary_oracle
    from warpSPHBoundaries.fluxbridge import FieldEvaluator, PolynomialField

    vertices = np.array([[[0, 0], [.8, 0], [0, .8]],
                         [[3, 0], [4, 0], [3, 1]]], dtype=precision)
    sites = np.array([[.18, .22], [.65, .4], [2, 2]], dtype=precision)
    indices = np.arange(1031) % len(sites)
    raw, _, q, h = prepare(vertices, sites[indices], np.ones(len(indices), dtype=precision),
                           REQUESTS, precision, device, "w6")
    ev = raw.evaluator
    real = ev.api.real
    field = PolynomialField.constant(ev.geometry, wp.ones((2, 3), dtype=real, device=device))
    owner = FieldEvaluator(field, derivative=(1,), kernel="w6", precision=precision,
                           device=device, search=ev.device_search)
    batch = owner.prepare_device(q, h, pair_capacity=2*len(indices), transpose=True)
    batch.launch()
    out = wp.empty_like(owner.coefficients)
    weights = np.array([[boundary_oracle(tuple(v.astype(float).ravel()), tuple(x.astype(float)),
                                         1., 8, 96)[2] for x in sites] for v in vertices])
    loads = np.random.default_rng(51).normal(size=(len(indices), 3)).astype(precision)
    volumes = np.linspace(.03, 1, len(indices), dtype=precision)
    lw = wp.array(loads, dtype=real, device=device)
    vw = wp.array(volumes, dtype=real, device=device)
    batch.transpose_device(lw, vw, out)
    batch.check()
    first = out.numpy()
    expected = weights[:, indices] @ (volumes.astype(float)[:, None] * loads)
    np.testing.assert_allclose(first[:, 0], expected, atol=budget, rtol=budget)
    out.fill_(wp.nan)
    batch.transpose_device(lw, vw, out)
    batch.check()
    np.testing.assert_array_equal(out.numpy(), first)
    lw.zero_()
    batch.transpose_device(lw, vw, out)
    batch.check()
    np.testing.assert_array_equal(out.numpy(), 0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_bound_fields_jet_transpose_and_live_updates(device,precision,budget,kernel,monkeypatch):
    v=np.array([[[0.,0.],[1.,0.],[0.,1.]],[[1.,1.],[0.,1.],[1.,0.]]])
    q=np.array([[.2,.2],[.7,.7],[3.,3.]]);h=np.ones(3)
    raw,_,x,hw=prepare(v,q,h,REQUESTS,precision,device,kernel)
    ev=raw.evaluator
    # Existing shared factory owns the reverse indices used by coefficient loads.
    n=ev.device_search.workspace(3,6,scales=ev.scales,status_source=ev.geometry_status,build_reverse=True)
    n.update(x,hw);b=ev.bind_device(n)
    real=ev.api.real
    values=wp.array([[.7,-.2,.3],[-.1,.5,.2]],dtype=real,device=device)
    out=wp.empty((3,len(REQUESTS),3),dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device)
    loads=wp.array(np.random.default_rng(71).normal(size=out.shape),dtype=real,device=device)
    volumes=wp.array([.7,.3,.8],dtype=real,device=device);coefficient=wp.empty((2,3),dtype=real,device=device)
    b.interpolate_device(values,out=out,status=status);b.transpose_device(loads,volumes,coefficient,status=status);b.check()
    assert b.values.size==b.work.size==b.pairs.size==0
    lhs=np.sum(out.numpy()*loads.numpy()*volumes.numpy()[:,None,None]);rhs=np.sum(values.numpy()*coefficient.numpy())
    assert abs(lhs-rhs)/(1+abs(lhs))<=budget
    old=out.numpy().copy()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        values.zero_();b.interpolate_device(values,out=out,status=status);b.transpose_device(loads,volumes,coefficient,status=status)
    b.check();np.testing.assert_array_equal(out.numpy(),0.)
    values.fill_(.3);b.interpolate_device(values,out=out,status=status);b.check()
    assert np.any(out.numpy()!=old)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:b.interpolate_device(values,out=out,status=status)
        with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        b.check()
    volumes.fill_(-1.);b.transpose_device(loads,volumes,coefficient,status=status)
    assert status.numpy()[0]==5 and np.isnan(coefficient.numpy()).all()
    volumes.fill_(.2);b.transpose_device(loads,volumes,coefficient,status=status);b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
@pytest.mark.parametrize('precompute',[False,True])
def test_complete_constant_material_integrals_response_and_body_force(device,precision,budget,kernel,precompute,monkeypatch):
    raw,_,q,h=prepare([[[0.,0.],[1.,0.],[0.,1.]]],np.array([[.2,.2],[.4,.1]]),[1.,1.],(Request((0,0)),),precision,device,kernel)
    ev=raw.evaluator;real=ev.api.real
    D=np.array([[[[.7,.1],[.1,1.3]]]],dtype=precision);us=np.array([[[.1,-.2]]],dtype=precision)
    Dw=wp.array(D,dtype=real,device=device);sw=wp.array(us,dtype=real,device=device)
    owner=ResistanceMaterial(ev.geometry,Dw,sw,resistance_degree=0,velocity_degree=0,precompute=precompute).compile(kernel=kernel,precision=precision,device=device,search=ev.device_search)
    b=owner.prepare_device(q,h,pair_capacity=3)
    u=wp.array([[.4,.2],[-.3,.1]],dtype=real,device=device);m=wp.array([.7,1.2],dtype=real,device=device)
    b.apply_device(u,m);b.check()
    assert b.batch.work.size==b.batch.pairs.size==b.batch.moments.size==0
    integrals=b.prepare_integrals_device();A,f=integrals.launch();integrals.check()
    assert integrals.batch.work.size==integrals.batch.pairs.size==0
    raw.launch();raw.check();occupancy=raw.numpy()[:,0]
    np.testing.assert_allclose(A.numpy(),occupancy[:,None,None]*D[0,0],atol=budget,rtol=budget)
    np.testing.assert_allclose(f.numpy(),occupancy[:,None]*(D[0,0]@us[0,0]),atol=budget,rtol=budget)
    dt=wp.full(1,.1,dtype=real,device=device);y=wp.empty_like(u);B=wp.empty((2,2,2),dtype=real,device=device)
    status=wp.zeros(1,dtype=int,device=device)
    def response():return local_response(A,u,f,dt,out=(y,B),status=status,precision=precision,device=device)
    response();assert status.numpy()[0]==0
    expected_B=np.linalg.inv(np.eye(2)+float(dt.numpy()[0])*A.numpy())
    expected_y=np.einsum('qij,qj->qi',expected_B,u.numpy()+float(dt.numpy()[0])*f.numpy())
    np.testing.assert_allclose(y.numpy(),expected_y,atol=budget,rtol=budget)
    np.testing.assert_allclose(B.numpy(),expected_B,atol=budget,rtol=budget)
    ownership=wp.zeros(1,dtype=int,device=device);loads=b.prepare_body_loads(ownership,1,torque=False)
    loads.apply_device();loads.check()
    np.testing.assert_allclose(loads.force.numpy().sum(0),-b.force.numpy().sum(0),atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True);b.apply_device(u,m);integrals.launch();response();loads.apply_device()
    b.check();integrals.check();loads.check()
    stream=owner.prepare_streamed_device(q,h,query_capacity=1,pair_capacity=2)
    stream.apply_device(u,m);stream.check()
    np.testing.assert_allclose(stream.force.numpy(),b.force.numpy(),atol=budget,rtol=budget)
    np.testing.assert_allclose(stream.reaction.numpy(),b.reaction.numpy(),atol=budget,rtol=budget)
    np.testing.assert_allclose(stream.power.numpy(),b.power.numpy(),atol=budget,rtol=budget)
    np.testing.assert_allclose(stream.dissipation.numpy(),b.dissipation.numpy(),atol=budget,rtol=budget)
    assert all(x.batch.work.size==x.batch.pairs.size==x.batch.moments.size==0 for x in stream.batches)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True);u.fill_(.3);stream.apply_device(u,m)
    stream.check()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:stream.apply_device(u,m)
        u.fill_(.1);wp.capture_launch(capture.graph);stream.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_linear_material_integrals_initialize_collected_plan(device,precision,budget):
    raw,_,q,h=prepare([[[0.,0.],[1.,0.],[0.,1.]]],np.array([[.2,.2]]),[1.],(Request((0,0)),),precision,device,'w2')
    ev=raw.evaluator;real=ev.api.real
    D=wp.array([[[[1.,0.],[0.,2.]],[[1.,0.],[0.,2.]],[[1.,0.],[0.,2.]]]],dtype=real,device=device)
    us=wp.array([[[.1,-.2]]],dtype=real,device=device)
    owner=ResistanceMaterial(ev.geometry,D,us,resistance_degree=1,velocity_degree=0).compile(kernel='w2',precision=precision,device=device,search=ev.device_search)
    integrals=owner.prepare_integrals_device(q,h,pair_capacity=1);A,f=integrals.launch();integrals.check()
    raw.launch();raw.check();w=raw.numpy()[0,0]
    np.testing.assert_allclose(A.numpy()[0],w*np.diag([1.,2.]),atol=budget,rtol=budget)
    np.testing.assert_allclose(f.numpy()[0],w*np.array([.1,-.4]),atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_constant_material_wide_rows_and_local_element_groups(device,precision,budget,kernel,monkeypatch):
    from direct_triangle_reference import boundary_oracle
    angle=np.arange(8)*np.pi/4+.2;polygon=.3*np.stack((np.cos(angle),np.sin(angle)),axis=1)
    local=np.array([[[0.,0.],polygon[j],polygon[(j+1)%8]] for j in range(8)])
    v=np.concatenate((local,local+[2.,0.])).astype(precision)
    queries=np.array([[.02,.35],[.28,.25],[-.1,.43],[-.35,.1]])
    q=np.concatenate((queries,queries+[2.,0.],[[9.,9.]])).astype(precision);h=np.full(len(q),.6,dtype=precision)
    raw,_,x,hw=prepare(v,q,h,(Request((0,0)),),precision,device,kernel)
    ev=raw.evaluator;real=ev.api.real;power={'w2':4,'w4':6,'w6':8}[kernel]
    D=np.array([[[[.7+.03*j,.1],[.1,1.3]]] for j in range(16)],dtype=precision)
    us=np.array([[[.01*j,-.02*j]] for j in range(16)],dtype=precision)
    owner=ResistanceMaterial(ev.geometry,wp.array(D,dtype=real,device=device),wp.array(us,dtype=real,device=device),resistance_degree=0,velocity_degree=0).compile(kernel=kernel,precision=precision,device=device,search=ev.device_search)
    b=owner.prepare_device(x,hw,pair_capacity=len(q)*len(v))
    u=np.tile([.3,-.1],(len(q),1)).astype(precision);m=np.linspace(.01,.03,len(q)).astype(precision)
    uw=wp.array(u,dtype=real,device=device);mw=wp.array(m,dtype=real,device=device)
    z=np.array([[boundary_oracle(tuple(tri.astype(float).ravel()),tuple(y.astype(float)),float(r),power,160)[0] for tri in v] for y,r in zip(q,h)])
    slip=u.astype(float)[:,None]-us.astype(float)[None,:,0]
    pairs=m.astype(float)[:,None,None]*z[:,:,None]*np.einsum('eij,qej->qei',D.astype(float)[:,0],slip)
    def run():return b.apply_device(uw,mw)
    run();b.check()
    for a,t in ((b.force,-pairs.sum(1)),(b.reaction,pairs.sum(0)[:,None]),(b.power,np.einsum('qei,qei->q',slip,pairs))):
        np.testing.assert_allclose(a.numpy(),t,atol=budget,rtol=budget)
    with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);run()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:run()
        mw.zero_();wp.capture_launch(capture.graph);b.check()
        for a in (b.force,b.reaction,b.power):np.testing.assert_array_equal(a.numpy(),0.)
