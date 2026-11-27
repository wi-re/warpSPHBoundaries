"""Bounded raw/value execution and explicitly requested reusable field weights."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import FieldEvaluator,Evaluator,Request
from test_resident_search import DEVICES,TYPES,block
from test_device_differential import prepare,reference


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,3,9])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_bounded_values_and_explicit_cached_transpose(device,precision,budget,degree,kernel,monkeypatch):
    field,previous,_,coeff,q,h,_=prepare(device,precision,degree,(2,),kernel)
    owner=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=previous.evaluator.device_search)
    capacity=200000
    a=owner.prepare_device(q,h,pair_capacity=capacity)
    b=owner.prepare_device(q,h,pair_capacity=capacity,transpose=True)
    assert a.field_weights.capacity==a.field_relative.capacity==0
    assert b.field_weights.ptr==b.moments.ptr and b.field_relative.capacity==0
    limit=128*1024**2 if wp.get_device(device).is_cuda else 8*1024**2
    assert a.work_storage.capacity+a.moments_storage.capacity<=limit
    assert a.moments.shape[0]<=capacity and b.work.shape[0]<capacity
    if degree==9 or wp.get_device(device).is_cuda:assert a.moments.shape[0]<capacity
    expected=reference(kernel,coeff,degree,(2,),field.origins.numpy()[0,:2])['interpolation']
    for batch in (a,b):
        values=batch.launch();batch.check()
        assert np.max(abs(values.numpy()[0]-expected)/(1+abs(expected)))<=budget
        np.testing.assert_array_equal(values.numpy()[1],0)
    real=getattr(wp,precision);loads=wp.full((2,2),.13,dtype=real,device=device)
    volumes=wp.full(2,.7,dtype=real,device=device);oa=wp.empty_like(owner.coefficients);ob=wp.empty_like(oa)
    a.transpose_device(loads,volumes,oa);b.transpose_device(loads,volumes,ob);a.check();b.check()
    assert np.max(abs(oa.numpy()-ob.numpy())/(1+abs(ob.numpy())))<=budget
    lhs=np.sum(a.values.numpy().astype(float)*loads.numpy())*float(volumes.numpy()[0])
    rhs=np.sum(oa.numpy().astype(float)*owner.coefficients.numpy())
    assert abs(lhs-rhs)/(1+abs(lhs))<=budget
    addresses=[v.ptr for v in (a.work,a.moments,a.pairs,a.values,b.field_weights,oa,ob)]
    def action():a.launch();a.transpose_device(loads,volumes,oa);b.launch();b.transpose_device(loads,volumes,ob)
    with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);action()
    a.check();b.check()
    assert addresses==[v.ptr for v in (a.work,a.moments,a.pairs,a.values,b.field_weights,oa,ob)]
    # Cached translation is in place, but repeated translation is idempotent.
    original=b.field_weights.numpy().copy();b.translate();b.contract();b.check()
    np.testing.assert_array_equal(b.field_weights.numpy(),original)
    with pytest.raises(ValueError,match='transpose=True'):a.integrate()
    if wp.get_device(device).is_cuda and kernel=='w2':
        with wp.ScopedCapture(device=device) as capture:action()
        with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        a.check();b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_raw_workspace_is_bounded_and_tail_is_cleared(device,precision,budget,monkeypatch):
    field,old,_,_,q,h,_=prepare(device,precision,0,(2,))
    owner=Evaluator(field.geometry,[Request((0,0))],precision=precision,device=device,search=old.evaluator.device_search)
    b=owner.prepare_device(q,h,pair_capacity=200000 if wp.get_device(device).is_cuda else 2048)
    limit=128*1024**2 if wp.get_device(device).is_cuda else 8*1024**2
    assert b.work_storage.capacity<=limit and b.work.shape[0]<b.count
    b.launch();b.check();expected=b.values.numpy().copy()
    b.pairs.fill_(wp.nan);b.work.fill_(wp.nan)
    with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);b.launch()
    b.check();np.testing.assert_array_equal(b.values.numpy(),expected)
    np.testing.assert_array_equal(b.pairs.numpy()[1:],0)
