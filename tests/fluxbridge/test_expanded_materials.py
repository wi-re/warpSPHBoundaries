"""Expanded material basis, shared storage and physical coefficient work."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,FieldEvaluator,PolynomialField
from test_resident_search import DEVICES,TYPES,search_for,block
from test_triangle_primals import material_data


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_expanded_shared_weights_staged_reuse_and_coefficient_work(device,precision,budget,monkeypatch):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    _,D,c,_,_=material_data(precision,device)
    v=np.array([[[0.,0.],[1.,0.],[.2,.03]]],dtype=precision)
    q=v[0].mean(0,dtype=np.dtype(precision));g=Geometry(wp.array(v,dtype=real,device=device),2)
    search,_=search_for(g,[q],[.25]);model=ResistanceMaterial(g,wp.array(D,dtype=real,device=device),wp.array(c,dtype=real,device=device),resistance_degree=3,velocity_degree=3,precompute=True)
    model.prepare_fields_device()
    assert model.field.coordinates=='bernstein' and model.resistance.coordinates=='barycentric'
    qw=wp.array([[*q,0]],dtype=vec,device=device);hw=wp.full(1,.25,dtype=real,device=device)
    rng=np.random.default_rng(42)
    for field in (model.field,model.resistance):
        owner=FieldEvaluator(field,precision=precision,device=device,search=search,kernel='cubic')
        batch=owner.prepare_device(qw,hw,pair_capacity=3);batch.launch();batch.check()
        assert batch.field_weights.ptr==batch.moments.ptr
        assert owner.terms.size==owner.factors.size==owner.term_offsets.size==0
        original=batch.values.numpy().copy();address=batch.moments.ptr
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True);batch.translate();batch.contract()
        batch.check();np.testing.assert_array_equal(batch.values.numpy(),original)
        loads=rng.normal(size=(1,owner.components)).astype(precision);volumes=np.array([.7],dtype=precision)
        lw=wp.array(loads,dtype=real,device=device);vw=wp.array(volumes,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True);batch.transpose_device(lw,vw,out)
        batch.check()
        primal=np.sum(original.astype(float)*loads.astype(float)*volumes[:,None])
        dual=np.sum(field.coefficients.numpy().astype(float)*out.numpy().astype(float))
        assert abs(primal-dual)/(1+abs(primal))<=budget
        changed=wp.zeros_like(field.coefficients);owner.update_coefficients_device(changed)
        with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);batch.contract()
        batch.check();np.testing.assert_array_equal(batch.values.numpy(),0)
        assert batch.moments.ptr==address
    with pytest.raises(NotImplementedError,match='physical derivative'):
        FieldEvaluator(model.field,precision=precision,device=device,search=search,derivative=(0,))
    physical=PolynomialField.constant(g,wp.ones(1,dtype=real,device=device))
    with pytest.raises(ValueError,match='coordinate frame'):model.resistance.product(physical)
