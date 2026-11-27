"""Retained-result invalidation, including independent CUDA graph replay."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import (
    Geometry,PolynomialField,FieldEvaluator,ResistanceMaterial,AffineResistanceMaterial,pullback_gradient,
)
from warpSPHBoundaries.fluxbridge.fields import FieldBatch
from test_resident_search import DEVICES,TYPES,search_for,block,reject


def setup(device,precision):
    device=wp.get_device(device);real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    search,grid=search_for(g,[[.25,.25],[9.,9.]],[1.,1.])
    x=wp.array([[.25,.25,0.],[9.,9.,0.]],dtype=vec,device=device);h=wp.ones(2,dtype=real,device=device)
    return device,real,g,search,grid,x,h


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_borrowed_grid_binding_changes_reject_before_device_work(device,precision,budget,monkeypatch):
    device,real,g,s,grid,x,h=setup(device,precision)
    grid.status=wp.zeros(1,dtype=int,device=device)
    # Bind status along with all the other published producer arrays.
    s,_=search_for(g,None,None,grid)
    owner=FieldEvaluator(PolynomialField.constant(g,wp.ones((1,1),dtype=real,device=device)),precision=precision,device=device,search=s)
    b=owner.prepare_device(x,h,pair_capacity=2);b.launch()
    before=b.values.numpy().copy()
    for name in (*s._bindings,'status'):
        saved=getattr(grid,name);replacement=wp.clone(saved)
        setattr(grid,name,replacement)
        with monkeypatch.context() as patch:
            block(patch,device,True);patch.setattr(wp,'launch',reject);patch.setattr(wp,'copy',reject)
            with pytest.raises(ValueError,match='binding changed'):b.update_device(x,h)
            with pytest.raises(ValueError,match='binding changed'):owner.prepare_device(x,h,pair_capacity=2)
        np.testing.assert_array_equal(b.values.numpy(),before)
        # Exact aliases preserve the promised binding; object identity is not
        # required and no physical array comparison/copy is necessary.
        alias=wp.array(ptr=saved.ptr,shape=saved.shape,strides=saved.strides,dtype=saved.dtype,device=device,copy=False)
        setattr(grid,name,alias)
        with monkeypatch.context() as patch:block(patch,device,True);b.update_device(x,h);b.launch()
        np.testing.assert_array_equal(b.values.numpy(),before)
        setattr(grid,name,saved)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_saved_weights_and_shared_adjacency_are_invalidated(device,precision,budget,monkeypatch):
    device,real,g,s,grid,x,h=setup(device,precision)
    f=PolynomialField.constant(g,wp.ones((1,1),dtype=real,device=device))
    owner=FieldEvaluator(f,precision=precision,device=device,search=s)
    a=owner.prepare_device(x,h,pair_capacity=2,transpose=True)
    b=FieldBatch(owner,a.neighbors,transpose=True)
    loads=wp.ones((2,1),dtype=real,device=device);volumes=wp.ones(2,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    b.launch();b.transpose_device(loads,volumes,out);expected=out.numpy().copy()
    pointers=[v.ptr for v in (b.work,b.field_weights,b.values,b.weights_generation,out)]
    def update():a.update_device(x,h)
    def consume():b.transpose_device(loads,volumes,out)
    def recompute():b.launch();consume()
    # Separate graphs are essential: a Python flag cannot observe update replay.
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:update()
        with wp.ScopedCapture(device=device) as consumer:consume()
        with monkeypatch.context() as patch:
            block(patch,device,True);wp.capture_launch(capture.graph);wp.capture_launch(consumer.graph)
    else:
        with monkeypatch.context() as patch:block(patch,device,True);update();consume()
    assert b.transpose_status.numpy()[0]==7;assert np.isnan(out.numpy()).all()
    with pytest.raises(ValueError,match='stale'):b.check()
    with monkeypatch.context() as patch:block(patch,device,True);recompute()
    np.testing.assert_array_equal(out.numpy(),expected)
    assert pointers==[v.ptr for v in (b.work,b.field_weights,b.values,b.weights_generation,out)]
    # Updating between staged moment and weight work must not bless stale data.
    b.integrate();update()
    with monkeypatch.context() as patch:block(patch,device,True);b.translate();b.contract()
    assert b.status.numpy()[0]==7;assert np.isnan(b.values.numpy()).all()
    with monkeypatch.context() as patch:block(patch,device,True);consume()
    assert b.transpose_status.numpy()[0]==7;assert np.isnan(out.numpy()).all()
    recompute();b.check();np.testing.assert_array_equal(out.numpy(),expected)
    # Coefficient changes leave physical coefficient-transpose weights reusable.
    owner.update_coefficients_device(wp.full(owner.coefficients.shape,2.,dtype=real,device=device));consume()
    assert b.transpose_status.numpy()[0]==0;np.testing.assert_array_equal(out.numpy(),expected)
    with pytest.raises(ValueError,match='stale field result'):b.check()
    b.contract();b.check()  # Reusing valid weights really recomputes new values.
    # Saved error status is as important as the generation. Repairing a
    # coefficient owner must not resurrect weights generated while it was bad.
    valid=wp.clone(owner.coefficients);invalid=wp.full(valid.shape,wp.nan,dtype=real,device=device)
    owner.update_coefficients_device(invalid);b.integrate();b.translate()
    owner.update_coefficients_device(valid)
    with monkeypatch.context() as patch:block(patch,device,True);consume()
    assert b.transpose_status.numpy()[0]==4;assert np.isnan(out.numpy()).all()
    b.contract()
    with pytest.raises(ValueError,match='invalid retained field result'):b.check()
    recompute();b.check();np.testing.assert_array_equal(out.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('changed',['queries','coefficients'])
def test_material_results_require_reapply_after_updates(device,precision,budget,affine,changed,monkeypatch):
    device,real,g,s,grid,x,h=setup(device,precision)
    D=wp.array([[[[2.,.25],[.25,1.]]]],dtype=real,device=device)
    c=wp.full((1,3 if affine else 1,2),.1,dtype=real,device=device)
    model=AffineResistanceMaterial if affine else ResistanceMaterial
    material=model(g,D,c,resistance_degree=0,velocity_degree=1 if affine else 0)
    owner=material.compile(precision=precision,device=device,search=s);b=owner.prepare_device(x,h,pair_capacity=2)
    u=wp.full((2,2),.3,dtype=real,device=device);mass=wp.ones(2,dtype=real,device=device);L=wp.zeros((2,2,2),dtype=real,device=device)
    out=wp.empty_like(u);status=wp.empty(1,dtype=int,device=device)
    bodies=b.prepare_body_loads(wp.zeros(1,dtype=int,device=device),1,torque=False)
    def transpose(M,out,status):out.zero_()  # Supplied zero reconstruction, matching L=0.
    def action():b.apply_device(u,mass,L) if affine else b.apply_device(u,mass)
    def update():
        if changed=='queries':b.update_device(x,h)
        else:owner.update_device(D,c)
    def consume():
        bodies.apply_device()
        if affine:pullback_gradient(b,transpose,out=out,status=status)
    action();consume();expected=bodies.force.numpy().copy()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:update()
        with wp.ScopedCapture(device=device) as consumer:consume()
        with monkeypatch.context() as patch:
            block(patch,device,True);wp.capture_launch(capture.graph);wp.capture_launch(consumer.graph)
    else:
        with monkeypatch.context() as patch:block(patch,device,True);update();consume()
    assert bodies.status.numpy()[0]==7;assert np.isnan(bodies.force.numpy()).all()
    if affine:assert status.numpy()[0]==7 and np.isnan(out.numpy()).all()
    with pytest.raises(ValueError,match='stale'):b.check()
    # The same prepared buffers recover after a complete action, without a
    # search rebuild for coefficient-only changes or host inspection of status.
    with monkeypatch.context() as patch:block(patch,device,True);action();consume()
    b.check();bodies.check();np.testing.assert_array_equal(bodies.force.numpy(),expected)
    if affine:assert status.numpy()[0]==0;np.testing.assert_array_equal(out.numpy(),b.force.numpy())
