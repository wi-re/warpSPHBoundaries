"""Prepared material factors have explicit consumers and bounded execution state."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from test_resident_search import DEVICES,TYPES,search_for,block
from test_device_materials import inputs,lattice,basis_values


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('p',range(4))
@pytest.mark.parametrize('rd',range(4))
def test_prepared_forcing_against_independent_point_values(device,precision,budget,p,rd):
    v,D,us,vw,Dw,sw=inputs(device,precision,p,rd)
    geo=Geometry(vw,2)
    source=ResistanceMaterial(geo,Dw,sw,resistance_degree=rd,velocity_degree=p,precompute=True)
    assert source._field_export is None and not hasattr(source,'field')
    assert 'forcing_coefficients' not in vars(source)
    source.prepare_forcing_device()
    assert source.forcing_coefficients.shape==(2,len(lattice(rd+p)),2)
    assert source._field_export is None
    bary=np.vstack((np.eye(3),np.random.default_rng(481).dirichlet([1,1,1],30)))
    truth=np.einsum('enij,enj->eni',np.einsum('nb,ebij->enij',basis_values(bary,rd,'bernstein'),D),
                    np.einsum('nb,ebj->enj',basis_values(bary,p,'lagrange'),us))
    from warpSPHBoundaries.fluxbridge import monomials
    z=bary[:,1:]-np.array(1/3,dtype=precision)
    powers=np.stack([z[:,0]**a*z[:,1]**b for a,b in monomials(2,rd+p)],axis=1)
    actual=np.einsum('nb,ebj->enj',powers,source.forcing_coefficients.numpy())
    assert np.max(abs(actual-truth)/(1+abs(truth)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
def test_compact_material_storage_updates_and_no_implicit_export(device,precision,budget,affine,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,vw,Dw,sw=inputs(device,precision,3,elements=1)
    g=Geometry(vw,2);q=np.array([[.2,.2]],dtype=precision);search,_=search_for(g,q,[1.])
    source=(AffineResistanceMaterial if affine else ResistanceMaterial)(g,Dw,sw,resistance_degree=3,velocity_degree=3,precompute=True)
    owner=source.compile(kernel='w6',precision=precision,device=device,search=search)
    assert source._field_export is owner.material._field_export is None
    assert 'forcing_coefficients' not in vars(source)
    m=owner.material;assert owner.evaluator.coefficients.ptr==m.forcing_coefficients.ptr
    # Exactly the two control snapshots and one degree-six vector, not three
    # degree-nine packs and a retained product graph. Status/generation are1cell.
    arrays={name:a for name,a in vars(m).items() if isinstance(a,wp.array)}
    assert set(arrays)=={'resistance_controls','controls','forcing_coefficients','status','generation'}
    assert m.forcing_coefficients.shape==(1,28,2)
    qw=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device)
    batch=owner.prepare_device(qw,wp.ones(1,dtype=real,device=device),pair_capacity=5)
    b=batch.batch;assert b.pairs.shape==(5,29 if affine else 23)
    assert b.values.size==0
    if device.is_cuda:
        assert b.work.strides[0]==wp.types.type_size_in_bytes(real)
        assert b.moments.strides[0]==wp.types.type_size_in_bytes(real)
    u=wp.full((1,2),.2,dtype=real,device=device);mass=wp.ones(1,dtype=real,device=device);L=wp.full((1,2,2),.1,dtype=real,device=device)
    addresses=[a.ptr for a in (*arrays.values(),b.work,b.moments,b.pairs,batch.force,batch.reaction,batch.power)]
    def run():return batch.apply_device(u,mass,L) if affine else batch.apply_device(u,mass)
    run();batch.check();original=batch.force.numpy().copy()
    zero=wp.zeros_like(sw)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        # Attribute inspection and physical work must never prepare the optional
        # wide polynomial export, even through alias checks and body helpers.
        assert not hasattr(source,'field') and not hasattr(m,'field')
        owner.update_device(Dw,zero);run()
    batch.check();assert source._field_export is m._field_export is None
    assert addresses==[a.ptr for a in (*arrays.values(),b.work,b.moments,b.pairs,batch.force,batch.reaction,batch.power)]
    with monkeypatch.context() as patch:block(patch,device,True);owner.update_device(Dw,sw);run()
    batch.check();np.testing.assert_array_equal(batch.force.numpy(),original)
    np.testing.assert_array_equal(source.controls.numpy(),us)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as cap:owner.update_device(Dw,zero);run()
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(cap.graph)
        batch.check();assert m._field_export is None
