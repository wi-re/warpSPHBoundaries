"""Direct terms through the current frontend, ownership and resident contracts."""
import json
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,PolynomialField,FieldEvaluator
from warpSPHBoundaries.fluxbridge._triangle_direct import supported
from test_resident_search import DEVICES,TYPES,search_for,block
from direct_triangle_reference import boundary_oracle,FIXED

REQUESTS=(Request((0,0)),Request((0,0),(0,)),Request((0,0),(1,)),
          Request((0,0),(0,0)),Request((0,0),(0,1)),Request((0,0),(1,1)),
          Request((1,0)),Request((0,1)),
          Request((1,0),(0,)),Request((1,0),(1,)),Request((0,1),(0,)),Request((0,1),(1,)))


def prepare(vertices,queries,supports,requests,precision,device,kernel='w2',capacity=None):
    real=getattr(wp,precision)
    g=Geometry(wp.array(vertices,dtype=real,device=device),2)
    search,grid=search_for(g,queries,supports)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=search)
    q=wp.array(np.pad(queries,((0,0),(0,1))),dtype=ev.api.vec,device=device)
    h=wp.array(supports,dtype=real,device=device)
    b=ev.prepare_device(q,h,pair_capacity=len(queries)*len(vertices) if capacity is None else capacity)
    return b,grid,q,h


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6'])
def test_direct_frozen_columns_and_duplicate_order(device,precision,budget,kernel):
    cases=json.loads((Path(__file__).parents[1]/'fixtures/fluxbridge-v1.json').read_text())['cases']
    for case in cases:
        if case['dimension']!=2 or case['kernel']!=kernel:continue
        indices=[i for i,r in enumerate(case['requests']) if supported((Request(**r),),kernel,precision)]
        if not indices:continue
        # Reordered/repeated columns must not change the request contract.
        indices=list(reversed(indices))+indices[:1]
        requests=tuple(Request(**case['requests'][i]) for i in indices)
        b,_,_,_=prepare([case['vertices']],np.array([case['query']]),[case['h']],requests,precision,device,kernel)
        assert b.direct and b.evaluator.plan is None
        assert b.work.size==b.pairs.size==0 and not b.neighbors.build_reverse
        b.launch();b.check()
        expected=np.array(case['values'],dtype=float)[indices]
        assert max(abs(b.numpy()[0]-expected)/(1+abs(expected)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('fixture',FIXED,ids=[f'w{p-2}-case{i}' for p,i,_,_ in FIXED])
def test_repaired_caps_through_frontend(device,precision,budget,fixture):
    power,_,h,v=fixture;v=np.asarray(v,dtype=precision)
    h=float(np.asarray(h,dtype=precision));q=np.zeros((1,2),dtype=precision)
    b,_,_,_=prepare([v],q,[h],REQUESTS,precision,device,f'w{power-2}')
    if power==4 and fixture[1]==48 and precision=='float32':
        # This raw-primitive diagnostic has best vertex-basis condition ~9e4.
        # Keep the current public geometry guard (1e4) rather than expanding
        # its accepted domain just to import a historical arithmetic fixture.
        b.launch()
        with pytest.raises(ValueError):b.check()
        assert int(b.evaluator.geometry.status.numpy()[0])==4
        assert np.isnan(b.numpy()).all()
        return
    b.launch();b.check()
    args=(tuple(v.astype(float).ravel()),(0.,0.),h,power)
    expected=boundary_oracle(*args,192)[:12];coarse=boundary_oracle(*args,128)[:12]
    assert max(abs(expected-coarse)/(1+abs(expected)))<budget/4
    assert max(abs(b.numpy()[0]-expected)/(1+abs(expected)))<=budget


@pytest.mark.parametrize('device', DEVICES)
def test_c2_scalar_laplacian_preserves_clipped_cap(device):
    from warpSPHBoundaries.fluxbridge._triangle_direct_jets import functions

    # Cap 26 exposes cancellation of the scalar boundary flux across its
    # clipped edges. Mirror viscosity uses this dedicated scalar operation.
    _, _, h, vertices = next(case for case in FIXED if case[:2] == (4, 26))
    vertices = np.asarray(vertices, dtype=np.float32)
    h = np.float32(h)
    triangles = []
    for perm in ([0, 1], [1, 0]):
        for signs in ([1, 1], [-1, 1], [1, -1], [-1, -1]):
            triangle = (vertices[:, perm] * signs).astype(np.float32)
            triangles.extend([triangle, triangle[::-1]])
    api = functions('float32', 4)
    radial = wp.vec4(1., 4., 0., 0.)
    normalization = wp.float32(7. / np.pi)

    @wp.kernel(module='unique', enable_backward=False)
    def evaluate(vertices: wp.array2d(dtype=wp.vec2), support: float,
                 output: wp.array(dtype=float)):
        i = wp.tid()
        output[i] = api.laplacian(vertices[i, 0], vertices[i, 1], vertices[i, 2],
                                  wp.vec2(0., 0.), support, radial, normalization)

    data = wp.array(np.asarray(triangles), dtype=wp.vec2, device=device)
    out = wp.empty(len(triangles), dtype=float, device=device)
    wp.launch(evaluate, dim=len(triangles), inputs=[data, float(h), out], device=device)
    reference = boundary_oracle(tuple(vertices.astype(float).ravel()), (0., 0.), float(h), 4, 192)
    trace = reference[3] + reference[5]
    np.testing.assert_array_less(np.abs(out.numpy() - trace), 1e-5 * (1 + abs(trace)))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_resident_updates_nonfinite_recovery_and_explicit_pair_consumer(device,precision,budget,monkeypatch):
    v=np.array([[[0.,0.],[1.,0.],[0.,1.]],[[1.,1.],[0.,1.],[1.,0.]]])
    q=np.array([[.25,.25],[.8,.8],[4.,4.]]);h=np.ones(3)
    b,grid,x,r=prepare(v,q,h,REQUESTS,precision,device,capacity=8)
    b.launch();b.check();before=b.numpy().copy()
    with pytest.raises(RuntimeError,match='retain no pair results'):b.reduce_into()
    pair_out=wp.empty((b.count,b.columns),dtype=b.evaluator.api.real,device=device)
    b.integrate_into(pair_out)
    # Explicit pair results exist only in caller-owned storage.
    values=pair_out.numpy();offsets=b.offsets.numpy()
    for i in range(3):np.testing.assert_allclose(values[offsets[i]:offsets[i+1]].sum(0),before[i],atol=budget,rtol=budget)
    pointers=[a.ptr for a in (b.q,b.h,b.values,b.pairs,b.work)]
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        b.values.fill_(wp.nan);b.update_device(x,r);b.launch()
    b.check();np.testing.assert_array_equal(b.numpy(),before)
    assert pointers==[a.ptr for a in (b.q,b.h,b.values,b.pairs,b.work)]
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:b.launch()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        b.check();np.testing.assert_array_equal(b.numpy(),before)
    moved=q[[2,1,0]].copy();x.assign(wp.array(np.pad(moved,((0,0),(0,1))),dtype=x.dtype,device=device))
    grid.update(moved,h)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True);b.update_device(x,r);b.launch()
    b.check();np.testing.assert_allclose(b.numpy(),before[[2,1,0]],atol=budget,rtol=budget)
    b.evaluator.geometry.update_device(b.evaluator.geometry.elements)
    b.launch()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.numpy()).all()
    b.evaluator.device_search.rebuild_device();b.update_device(x,r);b.launch();b.check()
    np.testing.assert_allclose(b.numpy(),before[[2,1,0]],atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_triangle_sector_uses_existing_api(device,precision,budget,monkeypatch):
    # The unit disk lies entirely in the two-triangle square. Sectors have
    # independent exact area h^2*half_angle, including zero/full and a wrap.
    v=np.array([[[-2.,-2.],[2.,-2.],[2.,2.]],[[-2.,-2.],[2.,2.],[-2.,2.]]])
    q=np.zeros((4,2));h=np.array([1.,.7,1.,.5])
    b,_,_,_=prepare(v,q,h,(),precision,device)
    assert b.evaluator.plan is None and not b.values.size and not b.work.size
    real=b.evaluator.api.real
    axes=wp.array([[0,0,0],[.6,.8,0],[-1.,-.01,0],[0,0,0]],dtype=b.evaluator.api.vec,device=device)
    half=wp.array([0.,.8,2.4,np.pi],dtype=real,device=device)
    out=wp.empty(4,dtype=real,device=device)
    b.sector_area_device(axes,half,out);b.check()
    expected=h*h*np.asarray([0.,.8,2.4,np.pi],dtype=precision)
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True);b.sector_area_device(axes,half,out)
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    half.fill_(-1.);b.sector_area_device(axes,half,out)
    with pytest.raises(ValueError):b.check()
    assert np.isnan(out.numpy()).all()
    half.zero_();b.update_device(b.q,b.h);b.sector_area_device(axes,half,out);b.check()
    np.testing.assert_array_equal(out.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_linear_field_consumer_keeps_explicit_staged_contract(device,precision,budget):
    b,_,q,h=prepare([[[0.,0.],[1.,0.],[0.,1.]]],np.array([[.2,.2]]),[1.],(Request((0,0)),),precision,device)
    ev=b.evaluator
    # Constant polynomial represented on the degree-one physical monomial basis.
    coeff=wp.array([[[1.],[0.],[0.]]],dtype=ev.api.real,device=device)
    field=PolynomialField(ev.geometry,coeff,degree=1)
    owner=FieldEvaluator(field,precision=precision,device=device,search=ev.device_search)
    f=owner.prepare_device(q,h,pair_capacity=1,transpose=True)
    b.launch();f.launch();b.check();f.check()
    np.testing.assert_allclose(f.numpy(),b.numpy(),atol=budget,rtol=budget)
    assert not owner.evaluator.direct and owner.evaluator.plan is not None


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_direct_streams_and_blocked_construction(device,precision,budget,monkeypatch):
    v=np.array([[[0.,0.],[2.,0.],[0.,2.]]]);q=np.array([[.2+i*.02,.3] for i in range(7)])
    b,grid,x,h=prepare(v,q,np.ones(7),REQUESTS,precision,device)
    b.launch();b.check();ev=b.evaluator
    stream=ev.prepare_streamed_device(x,h,query_capacity=3,pair_capacity=3)
    stream.launch();stream.check()
    np.testing.assert_allclose(stream.values.numpy(),b.numpy(),atol=budget,rtol=budget)
    assert all(not bb.pairs.size and not bb.work.size and not bb.neighbors.build_reverse for bb in stream.batches)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True);stream.launch()
    stream.check();np.testing.assert_allclose(stream.values.numpy(),b.numpy(),atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device))
        fresh=Evaluator(ev.geometry,REQUESTS,precision=precision,device=device,search=ev.device_search)
        new=fresh.prepare_device(x,h,pair_capacity=7);new.launch()
    new.check();np.testing.assert_allclose(new.numpy(),b.numpy(),atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_partial_triangle_sectors_against_independent_polar_area(device,precision,budget):
    from test_polygon_domain import rectangle_sector_reference
    lo=np.array([-.5,-.4]);hi=np.array([.8,.7])
    v=np.array([[lo,[hi[0],lo[1]],hi],[lo,hi,[lo[0],hi[1]]]])
    q=np.array([[0.,0.],[.9,.9],[.8,.3],[-.5,-.4],[1.2,0.]])
    h=np.array([1.,.7,.8,.5,1.]);angle=np.array([.3,2.5,-3.1,0.,2.8]);half=np.array([.7,2.4,1.2,.5,1.7])
    b,_,_,_=prepare(v,q,h,(),precision,device)
    axes=wp.array(np.column_stack((np.cos(angle),np.sin(angle),np.zeros(5))),dtype=b.evaluator.api.vec,device=device)
    halves=wp.array(half,dtype=b.evaluator.api.real,device=device);out=wp.empty(5,dtype=b.evaluator.api.real,device=device)
    b.sector_area_device(axes,halves,out);b.check()
    expected=np.array([rectangle_sector_reference(lo,hi,x,r,a,t) for x,r,a,t in zip(q,h,angle,half)])
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
def test_p0_material_retains_force_work_and_control_updates(device,precision,budget,precompute,monkeypatch):
    from warpSPHBoundaries.fluxbridge import ResistanceMaterial
    b,_,q,h=prepare([[[0.,0.],[1.,0.],[0.,1.]]],np.array([[.2,.2],[.4,.1]]),[1.,1.],(Request((0,0)),),precision,device)
    ev=b.evaluator;real=ev.api.real
    D=np.array([[[[.7,.1],[.1,1.3]]]],dtype=precision);us=np.array([[[.1,-.2]]],dtype=precision)
    Dw=wp.array(D,dtype=real,device=device);sw=wp.array(us,dtype=real,device=device)
    model=ResistanceMaterial(ev.geometry,Dw,sw,resistance_degree=0,velocity_degree=0,precompute=precompute)
    owner=model.compile(precision=precision,device=device,search=ev.device_search)
    material=owner.prepare_device(q,h,pair_capacity=2)
    u=np.array([[.4,.2],[-.3,.1]],dtype=precision);m=np.array([.7,1.2],dtype=precision)
    uw=wp.array(u,dtype=real,device=device);mw=wp.array(m,dtype=real,device=device)
    b.launch();b.check();occupancy=b.numpy()[:,0]
    material.apply_device(uw,mw);material.check()
    for changed in (False,True):
        if changed:
            sw.zero_();owner.update_device(Dw,sw)
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True);material.apply_device(uw,mw)
        material.check()
        boundary=np.zeros(2) if changed else us[0,0]
        slip=u-boundary;expected=-m[:,None]*occupancy[:,None]*(slip@D[0,0].T)
        np.testing.assert_allclose(material.force.numpy(),expected,atol=budget,rtol=budget)
        np.testing.assert_allclose(material.reaction.numpy().sum((0,1)),-expected.sum(0),atol=budget,rtol=budget)
        work=np.sum(expected*u)+np.sum(material.reaction.numpy()*boundary)
        np.testing.assert_allclose(material.power.numpy().sum(),-work,atol=budget,rtol=budget)
