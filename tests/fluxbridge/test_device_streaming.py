"""Bounded resident windows: existing hash, selected type, physical work/lifetimes."""
from math import prod
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,PolynomialField,FieldEvaluator,ResistanceMaterial,AffineResistanceMaterial,pullback_gradient
from test_resident_search import DEVICES,TYPES,search_for,block
from test_device_materials import inputs


def setup(device,precision,kind,n=7,p=1,precompute=True,kernel='w2'):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices,D,us,vw,Dw,sw=inputs(device,precision,p,rd=1,elements=2)
    g=Geometry(vw,2)
    q=np.array([[.2+i*.025,.2] for i in range(n)],dtype=precision).reshape(n,2)
    search,grid=search_for(g,q,np.ones(n,dtype=precision))
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(n,dtype=real,device=device)
    if kind=='raw':owner=Evaluator(g,[Request((0,0)),Request((1,1),derivative=(0,))],kernel=kernel,precision=precision,device=device,search=search)
    elif kind in ('field','differential'):
        f=PolynomialField.from_controls(g,sw,degree=p)
        owner=FieldEvaluator(f,differential=kind=='differential',hessian=kind=='differential',kernel=kernel,precision=precision,device=device,search=search)
    else:
        cls=AffineResistanceMaterial if kind=='affine' else ResistanceMaterial
        model=cls(g,Dw,sw,resistance_degree=1,velocity_degree=p,precompute=precompute)
        owner=model.compile(kernel=kernel,precision=precision,device=device,search=search)
    return owner,x,h,grid,(vertices,D,us,Dw,sw)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kind,p',[('raw',1),('field',1),('differential',0),('differential',1),('differential',3)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_evaluation_windows_and_transpose(device,precision,budget,kind,p,kernel,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    owner,q,h,grid,data=setup(device,precision,kind,p=p,kernel=kernel)
    b=owner.prepare_device(q,h,pair_capacity=16,**({'transpose':True} if kind=='differential' else {}));b.launch();b.check()
    s=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6,transpose=kind!='raw');s.launch();s.check()
    source=b.results if kind=='differential' else {'values':b.values}
    for k,out in s.outputs.items():np.testing.assert_allclose(out.numpy(),source[k].numpy(),atol=budget,rtol=budget)
    assert len(s.batches)==2 and len(s.windows)==3
    assert sum((bb.neighbors.pair_capacity for bb in s.batches))==12
    before={k:v.numpy().copy() for k,v in s.outputs.items()};ptrs=[a.ptr for a in s.retained_arrays()]
    with monkeypatch.context() as patch:block(patch,device,True);s.launch()
    assert ptrs==[a.ptr for a in s.retained_arrays()]
    for k,v in s.outputs.items():np.testing.assert_array_equal(v.numpy(),before[k])
    if kind!='raw':
        rng=np.random.default_rng(729)
        loads={k:wp.array(rng.normal(size=v.numpy().shape).astype(precision),dtype=v.dtype,device=device) for k,v in s.results.items()} if kind=='differential' else wp.full(s.values.shape,.3,dtype=real,device=device)
        vol=wp.full(7,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients);expected=wp.empty_like(out)
        b.transpose_device(loads,vol,expected);b.check()
        s.transpose_device(loads,vol,out);s.check();np.testing.assert_allclose(out.numpy(),expected.numpy(),atol=budget,rtol=budget)
        with monkeypatch.context() as patch:block(patch,device,True);s.transpose_device(loads,vol,out)
        np.testing.assert_allclose(out.numpy(),expected.numpy(),atol=budget,rtol=budget)
        with pytest.raises(ValueError,match='overlap'):s.transpose_device(loads,vol,owner.coefficients)
        rhs=np.sum(out.numpy()*owner.coefficients.numpy());lhs=sum(np.sum(v.numpy()*loads[k].numpy()) for k,v in s.results.items())*.7 if kind=='differential' else np.sum(s.values.numpy()*loads.numpy())*.7
        np.testing.assert_allclose(rhs,lhs,atol=budget,rtol=budget)
    # Borrowed inputs are consumed afresh every action, no old complete snapshot.
    q.fill_(owner.evaluator.api.vec(9,9,0) if kind!='raw' else owner.api.vec(9,9,0));grid.update([[9,9]]*7,[1]*7)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as cap:s.launch()
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(cap.graph)
    else:
        with monkeypatch.context() as patch:block(patch,device,True);s.launch()
    s.check()
    for out in s.outputs.values():np.testing.assert_array_equal(out.numpy(),0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
@pytest.mark.parametrize('p,affine',[(p,False) for p in range(4)]+[(p,True) for p in range(1,4)])
def test_material_windows_work_reactions_updates_and_graphs(device,precision,budget,affine,precompute,p,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision);n=7
    owner,q,h,grid,data=setup(device,precision,'affine' if affine else 'point',p=p,precompute=precompute)
    b=owner.prepare_device(q,h,pair_capacity=n*2)
    s=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6)
    u=wp.full((n,2),.3,dtype=real,device=device);mass=wp.full(n,.7,dtype=real,device=device);L=wp.full((n,2,2),.1,dtype=real,device=device)
    def run(batch):return batch.apply_device(u,mass,L) if affine else batch.apply_device(u,mass)
    run(b);b.check();run(s);s.check()
    names=('force','power','reaction','dissipation')+(('gradient_load','rhs') if affine else ())
    for name in names:np.testing.assert_allclose(getattr(s,name).numpy(),getattr(b,name).numpy(),atol=budget,rtol=budget)
    np.testing.assert_allclose(s.force.numpy().sum(0)+s.reaction.numpy().sum((0,1)),0,atol=budget,rtol=budget)
    work=np.sum(s.force.numpy()*u.numpy())+np.sum(s.reaction.numpy()*owner.material.controls.numpy())
    if affine:work+=np.sum(s.gradient_load.numpy()*L.numpy())
    np.testing.assert_allclose(work,-s.dissipation.numpy()[0],atol=budget,rtol=budget)
    body=s.prepare_body_loads(wp.zeros(2,dtype=int,device=device),1,torque=p!=0)
    centers=wp.zeros((1,2),dtype=real,device=device) if p else None
    body.apply_device(centers);body.check();np.testing.assert_allclose(body.force.numpy()[0],s.reaction.numpy().sum((0,1)),atol=budget,rtol=budget)
    if affine:
        out=wp.empty_like(u);status=wp.zeros(1,dtype=int,device=device)
        def zero(load,out,status):out.zero_()
        with monkeypatch.context() as patch:block(patch,device,True);pullback_gradient(s,zero,out=out,status=status)
        np.testing.assert_array_equal(out.numpy(),s.force.numpy())
    pointers=[a.ptr for a in s.retained_arrays()];expected={k:getattr(s,k).numpy().copy() for k in names}
    with monkeypatch.context() as patch:block(patch,device,True);run(s);body.apply_device(centers)
    for k,v in expected.items():np.testing.assert_array_equal(getattr(s,k).numpy(),v)
    assert pointers==[a.ptr for a in s.retained_arrays()]
    # Only the last window is invalid; every complete output must be gated.
    bad=np.full(n,.7,dtype=precision);bad[-1]=-1;mass.assign(bad);run(s)
    with pytest.raises(ValueError):s.check()
    for name in names:assert np.isnan(getattr(s,name).numpy()).all()
    mass.fill_(.7);run(s);s.check()
    for k,v in expected.items():np.testing.assert_array_equal(getattr(s,k).numpy(),v)
    changed=wp.full(data[-1].shape,.05,dtype=real,device=device)
    owner.update_device(data[-2],changed)
    with pytest.raises(ValueError,match='stale'):s.check()
    run(b);run(s);s.check()
    for name in names:np.testing.assert_allclose(getattr(s,name).numpy(),getattr(b,name).numpy(),atol=budget,rtol=budget)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as cap:run(s);body.apply_device(centers)
        u.fill_(.4)
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(cap.graph)
        run(b);s.check();body.check()
        for name in names:np.testing.assert_allclose(getattr(s,name).numpy(),getattr(b,name).numpy(),atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('n',[0,1,6,7])
def test_empty_exact_tail_overflow_and_metadata(device,precision,budget,n):
    owner,q,h,grid,_=setup(device,precision,'raw',n=n)
    s=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6);s.launch();s.check()
    assert s.values.shape==(n,2)
    if n:
        bad=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=0);bad.launch()
        with pytest.raises(OverflowError):bad.check()
        assert np.isnan(bad.values.numpy()).all()
    with pytest.raises(ValueError):owner.prepare_streamed_device(q,h,query_capacity=0,pair_capacity=6)
    with pytest.raises(ValueError):owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6,transpose=True)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
@pytest.mark.parametrize('framed',[False,True])
def test_periodic_spanning_walls_and_world_loads(device,precision,budget,precompute,framed,monkeypatch):
    from warpSPHBoundaries.validation.periodic_channel import channel
    c=channel(device,precision);n=len(c.q);e=len(c.v)
    real=c.real;dev=wp.get_device(device)
    # The same spanning walls also exercise ordinary (unframed) periodic images.
    if not framed:
        from warpSPHBoundaries.fluxbridge import DeviceSearch
        g=Geometry(wp.array(c.vertices,dtype=real,device=device),2)
        c.search=DeviceSearch(g,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,cell_capacity=e*1024,
            periodic=c.slots.periodicT,image_capacity=e*8,device=device)
        c.geo=g;c.queries=wp.array(np.pad(c.q,((0,0),(0,1))),dtype=c.queries.dtype,device=device)
    D=wp.array(np.tile(np.array([[[2.,.25],[.25,3.]]],dtype=precision),(e,1,1,1)),dtype=real,device=device)
    us=wp.full((e,3,2),.1,dtype=real,device=device)
    owner=AffineResistanceMaterial(c.geo,D,us,precompute=precompute).compile(precision=precision,device=device,search=c.search)
    b=owner.prepare_device(c.queries,c.hw,pair_capacity=n*e)
    s=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=3,pair_capacity=3*e)
    u=wp.full((n,2),.3,dtype=real,device=device);m=wp.full(n,.7,dtype=real,device=device);L=wp.full((n,2,2),.1,dtype=real,device=device)
    ids=wp.array(c.ids,dtype=int,device=device);centers=wp.array([[2.,-.125],[2.,2.125]],dtype=real,device=device)
    full=b.prepare_body_loads(ids,2);stream=s.prepare_body_loads(ids,2)
    for step in range(2):
        if step:
            c.q[:,0]+=np.asarray(4.,dtype=precision);c.x.assign(c.q);c.slots.update_device(c.x,c.hw)
            if framed:
                c.C[0]+=.125;c.center.assign(c.C);c.search.update_frame_device(c.center,c.rotation)
            else:c.queries.assign(np.pad(c.q,((0,0),(0,1))))
        def run():
            if framed:c.search.local_queries_device(c.x,out=c.queries,status=c.status)
            b.update_device(c.queries,c.hw);b.apply_device(u,m,L);full.apply_device(centers)
            s.apply_device(u,m,L);stream.apply_device(centers)
        run();s.check();stream.check()
        for name in ('force','gradient_load','power','reaction','dissipation','rhs'):
            np.testing.assert_allclose(getattr(s,name).numpy(),getattr(b,name).numpy(),atol=budget,rtol=budget)
        np.testing.assert_allclose(stream.force.numpy(),full.force.numpy(),atol=budget,rtol=budget)
        np.testing.assert_allclose(stream.torque.numpy(),full.torque.numpy(),atol=budget,rtol=budget)
        with monkeypatch.context() as patch:block(patch,dev,True);run()
        if dev.is_cuda:
            with wp.ScopedCapture(device=dev) as capture:run()
            with monkeypatch.context() as patch:block(patch,dev,True);wp.capture_launch(capture.graph)
            s.check();stream.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kind',['field','differential','point','affine'])
def test_empty_streamed_consumers_and_invalid_last_load(device,precision,budget,kind,monkeypatch):
    dev=wp.get_device(device);real=getattr(wp,precision)
    owner,q,h,grid,data=setup(device,precision,kind,n=0,precompute=False)
    field=kind in ('field','differential')
    s=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=0,transpose=field)
    if field:
        s.launch();vol=wp.empty(0,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
        loads={k:wp.empty_like(v) for k,v in s.results.items()} if kind=='differential' else wp.empty_like(s.values)
        s.transpose_device(loads,vol,out);s.check();np.testing.assert_array_equal(out.numpy(),0)
        with monkeypatch.context() as patch:block(patch,dev,True);s.transpose_device(loads,vol,out)
    else:
        u=wp.empty((0,2),dtype=real,device=device);mass=wp.empty(0,dtype=real,device=device);L=wp.empty((0,2,2),dtype=real,device=device)
        def run():s.apply_device(u,mass,L) if kind=='affine' else s.apply_device(u,mass)
        run();s.check();np.testing.assert_array_equal(s.reaction.numpy(),0);np.testing.assert_array_equal(s.dissipation.numpy(),0)
        with monkeypatch.context() as patch:block(patch,dev,True);run()
    if not field:return
    owner,q,h,grid,data=setup(device,precision,kind)
    s=owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6,transpose=True)
    loads={k:wp.full(v.shape,.1,dtype=v.dtype,device=device) for k,v in s.results.items()} if kind=='differential' else wp.full(s.values.shape,.1,dtype=real,device=device)
    vol=wp.full(7,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    s.transpose_device(loads,vol,out);expected=out.numpy().copy()
    a=vol.numpy();a[-1]=-1;vol.assign(a);s.transpose_device(loads,vol,out)
    with pytest.raises(ValueError):s.check()
    assert np.isnan(out.numpy()).all()
    for v in s.outputs.values():assert np.isnan(v.numpy()).all()
    vol.fill_(.7);s.transpose_device(loads,vol,out);s.check();np.testing.assert_array_equal(out.numpy(),expected)
    if dev.is_cuda:
        with wp.ScopedCapture(device=dev) as cap:s.transpose_device(loads,vol,out)
        vol.fill_(-1);wp.capture_launch(cap.graph)
        with pytest.raises(ValueError):s.check()
        assert np.isnan(out.numpy()).all()
        vol.fill_(.7);wp.capture_launch(cap.graph);s.check();np.testing.assert_array_equal(out.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('p',[0,1,3,9])
def test_differential_transpose_periodic_frame_and_work(device,precision,budget,p,monkeypatch):
    from warpSPHBoundaries.validation.periodic_channel import channel
    c=channel(device,precision);dev=wp.get_device(device);n=len(c.q);e=len(c.v)
    controls=wp.full((e,(p+1)*(p+2)//2,2),.1,dtype=c.real,device=device)
    field=PolynomialField(c.geo,controls,degree=p) if p==9 else PolynomialField.from_controls(c.geo,controls,p)
    owner=FieldEvaluator(field,differential=True,hessian=True,precision=precision,device=device,search=c.search)
    b=owner.prepare_device(c.queries,c.hw,pair_capacity=n*e,transpose=True)
    s=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=3,pair_capacity=3*e,transpose=True)
    loads={k:wp.full(v.shape,.13,dtype=v.dtype,device=device) for k,v in s.results.items()}
    volumes=wp.full(n,.7,dtype=c.real,device=device);out=wp.empty_like(owner.coefficients);expected=wp.empty_like(out)
    def action():
        c.search.local_queries_device(c.x,out=c.queries,status=c.status)
        b.update_device(c.queries,c.hw);b.launch();b.transpose_device(loads,volumes,expected)
        s.transpose_device(loads,volumes,out)
    for step in range(2):
        if step:
            c.C[0]+=.125;c.center.assign(c.C);c.q[:,0]+=np.asarray(4.,dtype=precision);c.x.assign(c.q)
            c.slots.update_device(c.x,c.hw);c.search.update_frame_device(c.center,c.rotation)
            with pytest.raises(ValueError,match='stale'):s.check()
        action();b.check();s.check()
        np.testing.assert_allclose(out.numpy(),expected.numpy(),atol=budget,rtol=budget)
        lhs=sum(np.sum(v.numpy().astype(float)*loads[k].numpy()) for k,v in s.results.items())*float(volumes.numpy()[0])
        rhs=np.sum(owner.coefficients.numpy().astype(float)*out.numpy())
        np.testing.assert_allclose(lhs,rhs,atol=budget,rtol=budget)
        for key,v in s.results.items():np.testing.assert_allclose(v.numpy(),b.results[key].numpy(),atol=budget,rtol=budget)
        with monkeypatch.context() as patch:block(patch,dev,True);action()
        if dev.is_cuda:
            with wp.ScopedCapture(device=dev) as cap:action()
            with monkeypatch.context() as patch:block(patch,dev,True);wp.capture_launch(cap.graph)
            s.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True])
def test_material_stream_rejects_field_transpose_before_allocation(device,precision,budget,precompute,monkeypatch):
    owner,q,h,grid,_=setup(device,precision,'point',precompute=precompute)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        with pytest.raises(ValueError,match='polynomial field evaluator'):
            owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6,transpose=True)
