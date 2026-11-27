"""Independent physical checks for the control-only material execution path."""
from functools import lru_cache
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from test_device_materials import inputs
from test_triangle_primals import material_oracle
from test_resident_search import DEVICES,TYPES,search_for,block


@lru_cache(None)
def reference(precision,rd,p,affine,kernel,zero=False):
    v,D,us,_,_,_=inputs('cpu',precision,p,rd=rd,elements=1)
    if zero:us.fill(0)
    q=np.array([.2,.2],dtype=precision);u=np.array([.3,-.2],dtype=precision)
    L=np.array([[.1,.2],[-.1,.3]],dtype=precision) if affine else np.zeros((2,2),dtype=precision)
    a=material_oracle(v[0],D[0],us[0],q,u,L,.7,kernel,360,rd=rd,vd=p)
    b=material_oracle(v[0],D[0],us[0],q,u,L,.7,kernel,512,rd=rd,vd=p)
    # Cubic has an internal knot; its independent area rule converges more
    # slowly. Refinement is reported and remains below the physical budget.
    for x,y in zip(a,b):np.testing.assert_allclose(x,y,atol=1e-11,rtol=1e-11)
    return b


def construct(device,precision,rd,p,affine,kernel='w2'):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,vw,Dw,sw=inputs(device,precision,p,rd=rd,elements=1)
    g=Geometry(vw,2);search,grid=search_for(g,[[.2,.2]],[1.])
    cls=AffineResistanceMaterial if affine else ResistanceMaterial
    model=cls(g,Dw,sw,resistance_degree=rd,velocity_degree=p,precompute=False)
    owner=model.compile(precision=precision,device=device,search=search,kernel=kernel)
    q=wp.array([[.2,.2,0]],dtype=vec,device=device);h=wp.ones(1,dtype=real,device=device)
    batch=owner.prepare_device(q,h,pair_capacity=3)
    u=wp.array([[.3,-.2]],dtype=real,device=device);mass=wp.full(1,.7,dtype=real,device=device)
    L=wp.array([[[.1,.2],[-.1,.3]]],dtype=real,device=device)
    def apply():return batch.apply_device(u,mass,L) if affine else batch.apply_device(u,mass)
    return model,owner,batch,apply,(Dw,sw,q,h,u,mass,L,grid)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('rd',range(4))
@pytest.mark.parametrize('p,affine',[(p,False) for p in range(4)]+[(p,True) for p in range(1,4)])
def test_direct_controls_physical_outputs(device,precision,budget,rd,p,affine):
    model,owner,b,apply,data=construct(device,precision,rd,p,affine)
    # No physical coefficient or product arrays are hidden in either snapshot.
    for m in (model,owner.material):
        assert not any(hasattr(m,name) for name in ('field','resistance','skeleton','_update_fields','_Du'))
    apply();b.check()
    expected=reference(precision,rd,p,affine,'w2')
    observed=(b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else expected[1],b.reaction.numpy()[0],b.power.numpy()[0])
    for a,z in zip(observed,expected):assert np.max(abs(a-z)/(1+abs(z)))<=budget
    np.testing.assert_allclose(b.dissipation.numpy()[0],expected[3],atol=budget,rtol=budget)
    np.testing.assert_allclose(observed[0]+observed[2].sum(0),0,atol=budget)
    assert b.batch.pairs.shape==(3,2*model.test.shape[0]+(9 if affine else 3))
    np.testing.assert_array_equal(b.batch.pairs.numpy()[1:],0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w4','w6','cubic'])
@pytest.mark.parametrize('affine',[False,True])
def test_direct_p3_other_kernels(device,precision,budget,kernel,affine):
    _,_,b,apply,_=construct(device,precision,3,3,affine,kernel)
    apply();b.check();expected=reference(precision,3,3,affine,kernel)
    for a,z in zip((b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else expected[1],b.reaction.numpy()[0],b.power.numpy()[0]),expected):
        assert np.max(abs(a-z)/(1+abs(z)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_direct_updates_graphs_guards_and_body_loads(device,precision,budget,affine,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    model,owner,b,apply,data=construct(device,precision,3,3,affine)
    D,us,q,h,u,mass,L,grid=data
    ids=wp.zeros(1,dtype=int,device=device);centers=wp.zeros((1,2),dtype=real,device=device)
    loads=b.prepare_body_loads(ids,1);apply();loads.apply_device(centers)
    pointers=[a.ptr for a in (b.batch.work,b.batch.pairs,b.force,b.reaction,b.power,b.dissipation,owner.material.controls)]
    zeros=wp.zeros_like(us)
    def update():owner.update_device(D,zeros);apply();loads.apply_device(centers)
    with monkeypatch.context() as patch:block(patch,device,True);update()
    b.check();loads.check()
    assert pointers==[a.ptr for a in (b.batch.work,b.batch.pairs,b.force,b.reaction,b.power,b.dissipation,owner.material.controls)]
    expected=reference(precision,3,3,affine,'w2',True)
    for a,z in zip((b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else expected[1],b.reaction.numpy()[0],b.power.numpy()[0]),expected):
        assert np.max(abs(a-z)/(1+abs(z)))<=budget
    np.testing.assert_allclose(loads.force.numpy()[0],b.reaction.numpy()[0].sum(0),atol=budget,rtol=budget)
    bad=wp.full(mass.shape,-1,dtype=real,device=device)
    b.apply_device(u,bad,L) if affine else b.apply_device(u,bad)
    with pytest.raises(ValueError):b.check()
    for a in (b.force,b.reaction,b.power,b.dissipation):assert np.isnan(a.numpy()).all()
    update();b.check()
    invalid=wp.full(D.shape,wp.nan,dtype=real,device=device)
    owner.update_device(invalid,zeros);apply()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.reaction.numpy()).all()
    update()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:update()
        zeros.fill_(.05);wp.capture_launch(capture.graph);b.check();loads.check()
        assert np.max(abs(b.force.numpy()[0]-expected[0]))>1e-4
    # Changed queries clear all outputs; no stale pair tails.
    q.fill_(b.batch.evaluator.api.vec(9,9,0));grid.update([[9.,9.]],[1.])
    with monkeypatch.context() as patch:block(patch,device,True);b.update_device(q,h);apply()
    b.check()
    for a in (b.force,b.reaction,b.power,b.dissipation):np.testing.assert_array_equal(a.numpy(),0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_direct_units_geometry_refresh_and_zero_mass(device,precision,budget):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,_,_,_=inputs(device,precision,3,elements=1)
    observed=[]
    for scale in (1.,.25,4.):
        selected=(v*np.array(scale,dtype=precision)).astype(precision)
        geo=Geometry(wp.array(selected,dtype=real,device=device),2)
        query=np.array([[.2,.2]],dtype=precision)*scale;search,_=search_for(geo,query,[scale])
        dw=wp.array(D,dtype=real,device=device);sw=wp.array(us,dtype=real,device=device)
        owner=AffineResistanceMaterial(geo,dw,sw,resistance_degree=3,velocity_degree=3,precompute=False).compile(precision=precision,device=device,search=search)
        q=wp.array(np.pad(query,((0,0),(0,1))),dtype=vec,device=device);h=wp.full(1,scale,dtype=real,device=device)
        b=owner.prepare_device(q,h,pair_capacity=2)
        u=wp.array([[.3,-.2]],dtype=real,device=device);mass=wp.full(1,.7,dtype=real,device=device)
        L=wp.array(np.array([[[.1,.2],[-.1,.3]]],dtype=precision)/scale,dtype=real,device=device)
        b.apply_device(u,mass,L);b.check()
        values=[b.force.numpy().copy(),b.reaction.numpy().copy(),b.power.numpy().copy(),b.gradient_load.numpy()/scale,b.rhs.numpy().copy()]
        observed.append(values)
        # Deform/reprepare geometry with the same controls. There are no cached
        # material basis coefficients to invalidate or regenerate.
        geo.update_device(wp.array(selected*.9,dtype=real,device=device));search.rebuild_device();b.update_device(q,h)
        b.apply_device(u,mass,L);b.check()
        assert np.max(abs(b.force.numpy()-values[0]))>1e-5
        mass.zero_();b.apply_device(u,mass,L);b.check()
        for a in (b.force,b.reaction,b.power,b.gradient_load):np.testing.assert_array_equal(a.numpy(),0)
        assert np.isfinite(b.rhs.numpy()).all()
    for values in observed[1:]:
        for a,z in zip(values,observed[0]):np.testing.assert_allclose(a,z,atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_direct_empty_and_unrepresentable_action(device,precision,budget):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.empty((0,3,2),dtype=real,device=device),2)
    q=wp.empty(0,dtype=vec,device=device);h=wp.empty(0,dtype=real,device=device)
    search,_=search_for(g,[],[])
    m=AffineResistanceMaterial(g,wp.empty((0,10,2,2),dtype=real,device=device),wp.empty((0,10,2),dtype=real,device=device),resistance_degree=3,velocity_degree=3,precompute=False)
    b=m.compile(precision=precision,device=device,search=search).prepare_device(q,h,pair_capacity=0)
    b.apply_device(wp.empty((0,2),dtype=real,device=device),wp.empty(0,dtype=real,device=device),wp.empty((0,2,2),dtype=real,device=device));b.check()
    np.testing.assert_array_equal(b.dissipation.numpy(),0)
    _,_,b,apply,data=construct(device,precision,3,3,True)
    D,us,q,h,u,mass,L,grid=data
    u.fill_(1.e30 if real==wp.float32 else 1.e200)
    # Every input is finite; the requested energy cannot be represented.
    apply()
    with pytest.raises(ValueError):b.check()
    for a in (b.force,b.reaction,b.power,b.dissipation,b.gradient_load,b.rhs):assert np.isnan(a.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_direct_snapshot_ownership_staleness_and_rejected_update(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    model,owner,b,apply,data=construct(device,precision,3,3,True)
    D,us,q,h,u,mass,L,grid=data
    apply();expected=b.force.numpy().copy()
    assert len({us.ptr,model.controls.ptr,owner.material.controls.ptr})==3
    zeros=wp.zeros_like(us)
    # Changing the source model cannot change a separately compiled snapshot.
    with monkeypatch.context() as patch:block(patch,device,True);model.update_device(D,zeros);apply()
    np.testing.assert_array_equal(b.force.numpy(),expected)
    wrong=wp.zeros(us.shape,dtype=wp.float64 if real==wp.float32 else wp.float32,device=device)
    before=owner.material.controls.numpy().copy()
    with pytest.raises(ValueError):owner.update_device(D,wrong)
    np.testing.assert_array_equal(owner.material.controls.numpy(),before)
    owner.update_device(D,zeros)
    with pytest.raises(ValueError,match='stale'):b.check()
    apply();b.check();assert np.max(abs(b.force.numpy()-expected))>1e-4


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_direct_construction_blocks_host_numerics(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    model,owner,b,apply,data=construct(device,precision,3,3,True)
    D,us,q,h,u,mass,L,grid=data
    geo=model.geometry;search=b.batch.neighbors.search
    apply();expected=b.force.numpy().copy()
    with monkeypatch.context() as patch:
        block(patch,device)
        m=AffineResistanceMaterial(geo,D,us,resistance_degree=3,velocity_degree=3,precompute=False)
        compiled=m.compile(precision=precision,device=device,search=search)
        result=compiled.prepare_device(q,h,pair_capacity=3)
        result.apply_device(u,mass,L)
    result.check();np.testing.assert_array_equal(result.force.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_direct_partial_blocks_and_reused_tiles(device,precision,budget,affine,monkeypatch):
    """Independent physical checks across shared lanes, partial blocks and tiles."""
    from warpSPHBoundaries.fluxbridge import _device_material_direct as direct
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,vw,dw,sw=inputs(device,precision,3,rd=3,elements=1)
    sample=np.array([[.2,.2],[.31,.18],[.15,.35]],dtype=precision)
    selection=np.arange(259)%3;query=sample[selection]
    geometry=Geometry(vw,2);search,_=search_for(geometry,query,np.ones(len(query),dtype=precision))
    cls=AffineResistanceMaterial if affine else ResistanceMaterial
    owner=cls(geometry,dw,sw,resistance_degree=3,velocity_degree=3,precompute=False).compile(precision=precision,device=device,search=search)
    q=wp.array(np.pad(query,((0,0),(0,1))),dtype=vec,device=device)
    h=wp.ones(len(query),dtype=real,device=device)
    # Bound the existing tile to exercise reuse without a huge particle fixture.
    # 131 is intentionally not divisible by the CUDA action block size.
    with monkeypatch.context() as patch:
        width=owner.evaluator.api.workspace_columns
        if width is None:width=owner.evaluator.evaluator.width
        patch.setattr(direct,'WORKSPACE_BYTES',131*(width+len(owner.evaluator.alphas)+1)*wp.types.type_size_in_bytes(real))
        b=owner.prepare_device(q,h,pair_capacity=300)
    assert b.batch.work.shape[0]==131
    host_u=np.array([[.3,-.2],[.1,.25],[-.2,.15]],dtype=precision)
    gradient=np.array([[.1,.2],[-.1,.3]],dtype=precision) if affine else np.zeros((2,2),dtype=precision)
    velocity=wp.array(host_u[selection],dtype=real,device=device)
    mass=wp.full(len(query),.7,dtype=real,device=device)
    L=wp.array(np.repeat(gradient[None],len(query),axis=0),dtype=real,device=device)
    def apply():return b.apply_device(velocity,mass,L) if affine else b.apply_device(velocity,mass)
    apply();b.check()
    pointers=[a.ptr for a in (b.batch.work,b.batch.moments,b.batch.pairs,b.force,b.reaction,b.power)]
    for changed in (False,True):
        if changed:
            velocity.fill_(.125)
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:apply()
                with monkeypatch.context() as patch:
                    block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
            else:
                with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);apply()
        b.check()
        expected=[]
        for k,point in enumerate(sample):
            u=np.full(2,.125,dtype=precision) if changed else host_u[k]
            fine=material_oracle(v[0],D[0],us[0],point,u,gradient,.7,'w2',512,rd=3,vd=3)
            coarse=material_oracle(v[0],D[0],us[0],point,u,gradient,.7,'w2',360,rd=3,vd=3)
            for a,z in zip(fine,coarse):np.testing.assert_allclose(a,z,atol=1e-11,rtol=1e-11)
            expected.append(fine)
        for array,index in [(b.force,0),(b.power,3)]+([(b.gradient_load,1)] if affine else []):
            ref=np.array([expected[k][index] for k in selection])
            assert np.max(abs(array.numpy()-ref)/(1+abs(ref)))<=budget
        reaction=sum((expected[k][2] for k in selection))
        assert np.max(abs(b.reaction.numpy()[0]-reaction)/(1+abs(reaction)))<=budget
        np.testing.assert_array_equal(b.batch.pairs.numpy()[len(query):],0)
        assert pointers==[a.ptr for a in (b.batch.work,b.batch.moments,b.batch.pairs,b.force,b.reaction,b.power)]
