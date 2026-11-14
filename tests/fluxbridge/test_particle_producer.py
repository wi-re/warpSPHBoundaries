"""Actual Core producer + canonical typed FluxBridge, without host numerics."""
from types import SimpleNamespace
from importlib import import_module
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Evaluator,Request,DeviceSearch,PolynomialField,FieldEvaluator
from test_resident_search import block,BlockNumerics,reject

DEVICES=['cpu']+(['cuda:0'] if wp.is_cuda_available() else [])


def inputs(device,real):
    d=SimpleNamespace(dim=2,min=wp.array([-2.,-2.],dtype=real,device=device),max=wp.array([10.,10.],dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    vertices=wp.array([[[0.,0.],[2.,0.],[0.,2.]],[[5.,0.],[7.,0.],[5.,2.]]],dtype=real,device=device)
    return d,vertices,wp.ones(1,dtype=real,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-10)])
def test_producer_through_physical_field_action(device,precision,budget,monkeypatch):
    core=pytest.importorskip('warpSPHCore.radiusSearch.compactHash.slots')
    device=wp.get_device(device);real=wp.float32 if precision=='float32' else wp.float64;vec=wp.vec3 if precision=='float32' else wp.vec3d
    d,v,bound=inputs(device,real);q2=wp.array([[.2,.2],[5.2,.2]],dtype=real,device=device)
    q3=wp.array([[.2,.2,0.],[5.2,.2,0.]],dtype=vec,device=device);h=wp.ones(2,dtype=real,device=device)
    coeff=wp.array([[[1.,2.]],[[3.,4.]]],dtype=real,device=device)
    def construct():
        slots=core.makeHashMapSlots(2,d,bound,device=device)
        grid=slots.update_device(q2,h)
        geometry=Geometry(v,2)
        search=DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=72,device=device)
        owner=FieldEvaluator(PolynomialField(geometry,coeff,degree=0),search=search,precision=precision,device=device)
        return slots,owner.prepare_device(q3,h,pair_capacity=2)
    warm,b0=construct();b0.launch()
    with monkeypatch.context() as patch:
        block(patch,device);patch.setattr(core,'np',BlockNumerics())
        slots,b=construct();b.launch()
    expected=b.numpy().copy();np.testing.assert_allclose(expected,b0.numpy(),atol=budget,rtol=budget)
    assert np.all(expected[1]>expected[0]);assert slots.check()==2
    pointers=[a.ptr for a in (slots.positions,slots.hashMap.sortedPositions,slots.hashMap.sortedCellTable,slots.particle_sort.keys[0],slots.cell_sort.keys[1],b.pq,b.pe,b.work,b.values)]
    moved2=wp.array([[5.2,.2],[.2,.2]],dtype=real,device=device);moved3=wp.array([[5.2,.2,0.],[.2,.2,0.]],dtype=vec,device=device)
    def complete():slots.update_device(moved2,h);b.update_device(moved3,h);b.launch()
    with monkeypatch.context() as patch:
        block(patch,device,True);patch.setattr(core,'np',BlockNumerics())
        complete()
    b.check();slots.check();np.testing.assert_allclose(b.numpy(),expected[::-1],atol=budget,rtol=budget)
    assert pointers==[a.ptr for a in (slots.positions,slots.hashMap.sortedPositions,slots.hashMap.sortedCellTable,slots.particle_sort.keys[0],slots.cell_sort.keys[1],b.pq,b.pe,b.work,b.values)]
    # A failed producer is not hidden behind otherwise matching sorted data.
    slots.parameter_status.fill_(4);complete()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(b.numpy()).all()
    slots.parameter_status.fill_(0);complete();b.check()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:complete()
        moved2.fill_(real(9.));moved3.fill_(vec(9.,9.,0.));wp.capture_launch(capture.graph)
        b.check();assert b.neighbors.check()==0;np.testing.assert_array_equal(b.numpy(),0.)


def test_default_frontend_keeps_core_optional():
    # The producer is explicitly selected from Core; importing the canonical
    # frontend must still work without it. The frontend suite enforces imports.
    assert not hasattr(import_module('warpSPHBoundaries.fluxbridge'),'makeHashMapSlots')
