"""F4 physical-input failure/recovery and independent device-energy checks."""
from math import fsum
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.fluxbridge._device_actions import DeviceSum,SUM_BLOCK
from test_resident_search import DEVICES,TYPES,search_for,block


def material_batch(device,precision,affine,empty=False,precompute=False):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device)
    g=Geometry(vertices,2)
    q=np.empty((0,2),dtype=precision) if empty else [[.2,.2],[9.,9.]]
    search,_=search_for(g,q,[] if empty else [1.,1.])
    D=wp.array([[[[1.,0.],[0.,2.]]]],dtype=real,device=device)
    us=wp.array([[[.1,-.2]]*(3 if affine else 1)],dtype=real,device=device)
    model=AffineResistanceMaterial if affine else ResistanceMaterial
    m=model(g,D,us,resistance_degree=0,velocity_degree=1 if affine else 0,precompute=precompute)
    owner=m.compile(precision=precision,device=device,search=search)
    x=wp.empty(0,dtype=vec,device=device) if empty else wp.array([[.2,.2,0.],[9.,9.,0.]],dtype=vec,device=device)
    n=len(q);b=owner.prepare_device(x,wp.ones(n,dtype=real,device=device),pair_capacity=n)
    u=wp.full((n,2),.3,dtype=real,device=device);mass=wp.ones(n,dtype=real,device=device)
    L=wp.full((n,2,2),.1,dtype=real,device=device)
    return b,u,mass,L


def apply(b,u,mass,L,affine):
    return b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)


def outputs(b,affine):
    return [b.force,b.reaction,b.power,b.dissipation]+([b.gradient_load,b.rhs] if affine else [])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_physical_input_guards_recovery_and_retained_energy(device,precision,budget,affine,monkeypatch):
    device=wp.get_device(device);b,u,mass,L=material_batch(device,precision,affine)
    apply(b,u,mass,L,affine);b.check()
    expected=[a.numpy().copy() for a in outputs(b,affine)]
    np.testing.assert_allclose(b.dissipation.numpy()[0],fsum(float(x) for x in b.power.numpy()),rtol=budget,atol=budget)
    assert b.dissipation.dtype==getattr(wp,precision)
    # Action buffers/workspace must remain stable across invalid and valid inputs.
    arrays=outputs(b,affine)+[b.action_status]+b.energy_reduction.levels
    pointers=[a.ptr for a in arrays]
    bad_cases=[('u',np.nan),('u',np.inf),('mass',-1.),('mass',np.nan),('mass',np.inf)]
    if affine:bad_cases += [('L',np.nan),('L',np.inf)]
    for which,value in bad_cases:
        target={'u':u,'mass':mass,'L':L}[which]
        host=target.numpy();host[-1]=value  # Invalid query has NO interactions.
        target.assign(host)
        with monkeypatch.context() as patch:
            block(patch,device,True);apply(b,u,mass,L,affine)
        with pytest.raises(ValueError,match='physical material inputs'):b.check()
        assert all(np.isnan(a.numpy()).all() for a in outputs(b,affine))
        assert b.batch.neighbors.status.numpy()[0]==0
        assert b.batch.evaluator.status_source.numpy()[0]==0
        target.fill_(.3 if which=='u' else .1 if which=='L' else 1.)
        with monkeypatch.context() as patch:
            block(patch,device,True);apply(b,u,mass,L,affine)
        b.check()
        for a,z in zip(outputs(b,affine),expected):np.testing.assert_array_equal(a.numpy(),z)
    assert pointers==[a.ptr for a in arrays]
    # Zero mass is valid; poisoned scalar and query outputs must be overwritten.
    mass.zero_();b.dissipation.fill_(wp.nan)
    apply(b,u,mass,L,affine);b.check()
    for a in (b.force,b.reaction,b.power,b.dissipation):np.testing.assert_array_equal(a.numpy(),0.)
    if affine:np.testing.assert_array_equal(b.gradient_load.numpy(),0.)
    # Wrong metadata rejects before changing outputs/status.
    snapshot=[a.numpy().copy() for a in outputs(b,affine)]
    other=wp.float64 if precision=='float32' else wp.float32
    bad_mass=wp.ones(mass.shape,dtype=other,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        with pytest.raises(ValueError,match='masses'):apply(b,u,bad_mass,L,affine)
    for a,z in zip(outputs(b,affine),snapshot):np.testing.assert_array_equal(a.numpy(),z)
    if device.is_cuda:
        mass.fill_(1.)
        with wp.ScopedCapture(device=device) as capture:apply(b,u,mass,L,affine)
        mass.fill_(-1.);wp.capture_launch(capture.graph)
        with pytest.raises(ValueError,match='physical material inputs'):b.check()
        assert np.isnan(b.dissipation.numpy()).all()
        mass.fill_(1.);wp.capture_launch(capture.graph);b.check()
        for a,z in zip(outputs(b,affine),expected):np.testing.assert_array_equal(a.numpy(),z)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_transpose_physical_guards_do_not_poison_integration(device,precision,budget,monkeypatch):
    device=wp.get_device(device);material,u,mass,L=material_batch(device,precision,False,precompute=True)
    from warpSPHBoundaries.fluxbridge import FieldEvaluator
    # A general polynomial coefficient transpose is an explicit field consumer,
    # not an implicit full product pack in the physical material workspace.
    field=material.material.prepare_fields_device()
    source=material.batch
    owner=FieldEvaluator(field,precision=precision,device=device,search=source.evaluator.device_search)
    b=owner.prepare_device(source.queries,source.h,pair_capacity=source.count)
    b.launch();real=getattr(wp,precision)
    loads=wp.full((b.query_count,b.owner.components),.4,dtype=real,device=device)
    volumes=wp.ones(b.query_count,dtype=real,device=device);out=wp.empty_like(b.owner.coefficients)
    b.transpose_device(loads,volumes,out);b.check();expected=out.numpy().copy()
    for target,value in ((loads,np.nan),(loads,np.inf),(volumes,-1.),(volumes,np.nan),(volumes,np.inf)):
        host=target.numpy();host[-1]=value;target.assign(host)
        with monkeypatch.context() as patch:
            block(patch,device,True);b.transpose_device(loads,volumes,out)
        with pytest.raises(ValueError,match='physical transpose inputs'):b.check()
        assert np.isnan(out.numpy()).all()
        assert b.status.numpy()[0]==0
        target.fill_(.4 if target is loads else 1.)
        with monkeypatch.context() as patch:
            block(patch,device,True);b.transpose_device(loads,volumes,out)
        b.check();np.testing.assert_array_equal(out.numpy(),expected)
    volumes.zero_();b.transpose_device(loads,volumes,out);b.check();np.testing.assert_array_equal(out.numpy(),0.)
    if device.is_cuda:
        volumes.fill_(1.)
        with wp.ScopedCapture(device=device) as capture:b.transpose_device(loads,volumes,out)
        volumes.fill_(-1.);wp.capture_launch(capture.graph)
        with pytest.raises(ValueError,match='physical transpose inputs'):b.check()
        volumes.fill_(1.);wp.capture_launch(capture.graph);b.check();np.testing.assert_array_equal(out.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('size',[0,1,255,256,257,65537])
def test_deterministic_energy_sum_against_fsum(device,precision,budget,size,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    rng=np.random.default_rng(582);values=(10.**rng.uniform(-8,3,size)).astype(precision)
    source=wp.array(values,dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device)
    reduction=DeviceSum(size,precision,device);reduction.run(source,status)
    expected=fsum(float(x) for x in values)
    np.testing.assert_allclose(reduction.output.numpy()[0],expected,atol=budget,rtol=budget)
    first=reduction.output.numpy().copy()
    with monkeypatch.context() as patch:
        block(patch,device,True);reduction.run(source,status)
    np.testing.assert_array_equal(reduction.output.numpy(),first)
    assert reduction.array_bytes <= max(1,(size+SUM_BLOCK-1)//SUM_BLOCK)*wp.types.type_size_in_bytes(real)*2
    status.fill_(5);reduction.run(source,status);assert np.isnan(reduction.output.numpy()).all()
    status.zero_();source.zero_();reduction.run(source,status);np.testing.assert_array_equal(reduction.output.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_empty_energy_and_invalid_material_status(device,precision,budget,affine):
    b,u,mass,L=material_batch(device,precision,affine,empty=True)
    b.dissipation.fill_(wp.nan);apply(b,u,mass,L,affine);b.check()
    np.testing.assert_array_equal(b.dissipation.numpy(),0.)
    b.batch.evaluator.status_source.fill_(4)
    apply(b,u,mass,L,affine)
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.dissipation.numpy()).all()
    b.batch.evaluator.status_source.zero_();apply(b,u,mass,L,affine);b.check()
    np.testing.assert_array_equal(b.dissipation.numpy(),0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_material_input_aliases_reject_before_action(device,precision,budget,affine,monkeypatch):
    from test_device_streaming import setup
    for precompute in (False,True):
        owner,q,h,grid,_=setup(device,precision,'affine' if affine else 'point',precompute=precompute)
        for b in (owner.prepare_device(q,h,pair_capacity=14),owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6)):
            u=wp.full((7,2),.3,dtype=getattr(wp,precision),device=device);m=wp.ones(7,dtype=u.dtype,device=device)
            L=wp.full((7,2,2),.1,dtype=u.dtype,device=device)
            apply(b,u,m,L,affine);before=b.force.numpy().copy()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                with pytest.raises(ValueError,match='overlap'):apply(b,b.force,m,L,affine)
                if affine:
                    with pytest.raises(ValueError,match='overlap'):apply(b,u,m,b.gradient_load,affine)
            np.testing.assert_array_equal(b.force.numpy(),before)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precompute',[False,True])
def test_nonrepresentable_material_outputs_fail_transactionally(device,precision,budget,affine,precompute,monkeypatch):
    # Deliberate output overflow checks failure handling only; it establishes no
    # extreme physical support domain and adds no alternative solve/integration.
    from test_device_streaming import setup
    owner,q,h,grid,_=setup(device,precision,'affine' if affine else 'point',precompute=precompute)
    real=getattr(wp,precision);u=wp.full((7,2),.3,dtype=real,device=device);mass=wp.full(7,.7,dtype=real,device=device);L=wp.full((7,2,2),.1,dtype=real,device=device)
    for b in (owner.prepare_device(q,h,pair_capacity=14),owner.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=6)):
        apply(b,u,mass,L,affine);expected=[a.numpy().copy() for a in outputs(b,affine)]
        u.fill_(10);mass.fill_(float(np.finfo(precision).max*.5))
        with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);apply(b,u,mass,L,affine)
        assert b.action_status.numpy()[0]==6
        with pytest.raises(ValueError):b.check()
        for array in outputs(b,affine):assert np.isnan(array.numpy()).all()
        u.fill_(.3);mass.fill_(.7);apply(b,u,mass,L,affine);b.check()
        for a,z in zip(outputs(b,affine),expected):np.testing.assert_array_equal(a.numpy(),z)
