"""Explicit material conditioning study; independent of runtime execution.

Run with pytest on this file explicitly. It is excluded from default test
collection: the thin mesh remains a diagnostic, not an unconditional mesh gate.
Failures remain failures; no xfail, widened arithmetic or relaxed budget.
"""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tests/fluxbridge'))
from functools import lru_cache
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from test_triangle_primals import material_oracle,material_data
from test_resident_search import DEVICES,TYPES,search_for


def fixture(precision,case):
    v=np.array([[0.,0.],[1.,0.],[.2,.03]])
    if 'rotated' in case:v=v@np.array([[.8,-.6],[.6,.8]])
    if case=='clockwise_clipped':v=v[[2,1,0]]
    if case=='regular_exterior':v=np.array([[0.,0.],[2.,0.],[0.,2.]])
    v=v.astype(precision);q=v.mean(0,dtype=np.dtype(precision));h=np.asarray(.25 if 'clipped' in case else 1.,dtype=precision)
    if case=='thin_exterior':q=q+np.array([0.,.05],dtype=precision)
    if case=='regular_exterior':q=np.array([-.1,.2],dtype=precision)
    return v,q,h


@lru_cache(None)
def reference(precision,case,kernel,affine):
    v,q,h=fixture(precision,case);_,D,us,u,L=material_data(precision,'cpu')
    if not affine:L.fill(0.)
    # FP64 oracle arithmetic on the exact selected input values, including area.
    # This rescaling belongs only to the independent validation oracle.
    hf=float(h);args=(v.astype(float)/hf,D[0].astype(float),us[0].astype(float),q.astype(float)/hf,u[0].astype(float),L[0].astype(float)*hf,float(np.asarray(.7,dtype=precision)),kernel)
    coarse_order,fine_order=(720,1024) if kernel=='cubic' else (360,512)
    fine=list(material_oracle(*args,fine_order));coarse=list(material_oracle(*args,coarse_order))
    fine[1]*=hf;coarse[1]*=hf
    uncertainty=max(float(np.max(abs(a-z)/(1+abs(z)))) for a,z in zip(fine,coarse))
    assert uncertainty<=1e-11,('oracle refinement',case,kernel,uncertainty)
    return fine


@lru_cache(None)
def rhs_reference(precision,case,kernel):
    v,q,h=fixture(precision,case);_,D,us,_,L=material_data(precision,'cpu');hf=float(h)
    # Unit mass and zero particle velocity make force equal the affine RHS.
    args=(v.astype(float)/hf,D[0].astype(float),us[0].astype(float),q.astype(float)/hf,np.zeros(2),L[0].astype(float)*hf,1.,kernel)
    lo,hi=(720,1024) if kernel=='cubic' else (360,512)
    coarse=material_oracle(*args,lo)[0];fine=material_oracle(*args,hi)[0]
    assert np.max(abs(fine-coarse)/(1+abs(fine)))<=1e-11
    return fine


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('case',['thin','thin_rotated','thin_clipped','thin_rotated_clipped','clockwise_clipped','thin_exterior','regular_exterior'])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_reference_material_physics(device,precision,budget,kernel,affine,case,record_property,precompute):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,q,h=fixture(precision,case);_,D,us,u,L=material_data(precision,device)
    if not affine:L.fill(0.)
    geometry=Geometry(wp.array(v[None],dtype=real,device=device),2)
    search,_=search_for(geometry,[q],[h])
    cls=AffineResistanceMaterial if affine else ResistanceMaterial
    owner=cls(geometry,wp.array(D,dtype=real,device=device),wp.array(us,dtype=real,device=device),resistance_degree=3,velocity_degree=3,precompute=precompute).compile(precision=precision,device=device,search=search,kernel=kernel)
    b=owner.prepare_device(wp.array([[q[0],q[1],0.]],dtype=vec,device=device),wp.full(1,float(h),dtype=real,device=device),pair_capacity=3)
    uw=wp.array(u,dtype=real,device=device);mass=wp.full(1,.7,dtype=real,device=device);lw=wp.array(L,dtype=real,device=device)
    b.apply_device(uw,mass,lw) if affine else b.apply_device(uw,mass)
    b.check();expected=reference(precision,case,kernel,affine)
    observed=(b.force.numpy()[0].copy(),b.gradient_load.numpy()[0].copy() if affine else expected[1],b.reaction.numpy()[0].copy(),b.power.numpy()[0])
    errors={}
    for name,a,z in zip(['force','gradient','reaction','power'],observed,expected):
        error=float(np.max(abs(a-z)/(1+abs(z))))
        record_property(name+"_error",error)
        errors[name]=error
    if affine:
        actual_rhs=b.rhs.numpy()[0].copy();expected_rhs=rhs_reference(precision,case,kernel)
        error=float(np.max(abs(actual_rhs-expected_rhs)/(1+abs(expected_rhs))))
        record_property('rhs_error',error);errors['rhs']=error
        mass.zero_();uw.fill_(.47);b.apply_device(uw,mass,lw);b.check()
        invariance=float(np.max(abs(b.rhs.numpy()[0]-actual_rhs)/(1+abs(actual_rhs))))
        record_property('rhs_invariance_error',invariance)
        assert invariance<=budget
    assert max(errors.values())<=budget,(case,kernel,precision,affine,errors)
    np.testing.assert_allclose(observed[0]+observed[2].sum(0),0.,atol=budget,rtol=budget)
    work=float(np.sum(observed[0].astype(float)*u[0])+np.sum(observed[2].astype(float)*us[0]))
    if affine:work+=float(np.sum(observed[1].astype(float)*L[0]))
    assert abs(work+observed[3])/(1+abs(observed[3]))<=budget
    assert observed[3]>=-budget


# The ordinary scaling witness is now a standard regression, unlike the thin
# diagnostic matrix above. Retain this explicit-study entry point too.
from test_material_profile_primitives import test_regular_w6_benchmark_witness
