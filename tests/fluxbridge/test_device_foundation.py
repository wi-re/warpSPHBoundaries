"""F1 gate: every canonical construction boundary, ownership and explicit updates.

NumPy below is fixture/oracle code only. Runtime numerical aliases, readbacks,
sync and (for rejection/reuse) the real device allocator are blocked.
"""
from importlib import import_module
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from test_resident_search import DEVICES,TYPES,block,reject,search_for


def fixture(device,precision):
    device=wp.get_device(device);real=getattr(wp,precision)
    vertices=wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device)
    geo=fb.Geometry(vertices,2);search,grid=search_for(geo,[[.2,.2]],[1.])
    coeff=wp.ones((1,1,2),dtype=real,device=device)
    D=wp.array([[[[2.,0.],[0.,3.]]]],dtype=real,device=device);c=wp.full((1,3,2),.1,dtype=real,device=device)
    q=wp.array([[.2,.2,0.]],dtype=wp.vec3 if precision=='float32' else wp.vec3d,device=device);h=wp.ones(1,dtype=real,device=device)
    return device,real,vertices,geo,search,grid,coeff,D,c,q,h


def no_work(patch,device):
    block(patch,device,True)
    patch.setattr(wp,'launch',reject);patch.setattr(wp,'copy',reject)
    patch.setattr(wp,'clone',reject)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_all_constructor_rejections_precede_allocation_work_or_copy(device,precision,budget,monkeypatch):
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture(device,precision)
    other=wp.float64 if real==wp.float32 else wp.float32
    wrong=wp.ones(1,dtype=other,device=device)
    field=fb.PolynomialField(g,coeff,degree=0)
    model=fb.AffineResistanceMaterial(g,D,c,resistance_degree=0,velocity_degree=1)
    owner=model.compile(precision=precision,device=device,search=s)
    field_owner=fb.FieldEvaluator(field,precision=precision,device=device,search=s)
    batch=owner.prepare_device(q,h,pair_capacity=1)
    wrong_v=wp.empty((1,3,2),dtype=wp.float16,device=device)
    wrong_D=wp.empty(D.shape,dtype=other,device=device);wrong_c=wp.empty(c.shape,dtype=other,device=device)
    wrong_coeff=wp.empty(coeff.shape,dtype=other,device=device)
    tetra=wp.empty((1,4,3),dtype=real,device=device)
    bad_source_status=wp.zeros(1,dtype=wp.int64,device=device)
    bad_scales=wp.zeros(1,dtype=real,device=device)
    host_vertices=np.zeros((1,3,2),dtype=precision)
    host_resistance=[[np.eye(2)]]
    fake=SimpleNamespace(device_resident=False)
    calls=[
        lambda:fb.Geometry([[[0.,0.],[2.,0.],[0.,2.]]],2),
        lambda:fb.Geometry(host_vertices,2),
        lambda:fb.Geometry(wrong_v,2),
        lambda:fb.Geometry(v[:,:,::2],2),
        lambda:fb.Geometry(v,3),lambda:fb.Geometry.closed_surface(v,[]),
        lambda:fb.PolynomialField(g,[{(0,0):1.}]),lambda:fb.PolynomialField(g,wrong_coeff,degree=0),
        lambda:fb.PolynomialField(fake,coeff,degree=0),lambda:fb.PolynomialField(g,coeff,degree=1),
        lambda:fb.PolynomialField.constant(g,[1.]),lambda:fb.PolynomialField.constant(g,wrong),
        lambda:fb.PolynomialField.basis(fake,1),lambda:fb.PolynomialField.from_controls(g,wrong_c,1),
        lambda:field.product(field,lambda p,q:p*q),lambda:field.product(object()),
        lambda:fb.ResistanceMaterial(fake,D,c),lambda:fb.ResistanceMaterial(g,wrong_D,c),
        lambda:fb.AffineResistanceMaterial(g,D,wrong_c),lambda:fb.ResistanceMaterial(g,host_resistance,c),
        lambda:fb.Evaluator(fake,[fb.Request((0,0))]),
        lambda:fb.Evaluator(g,[fb.Request((0,0))],precision='float64' if precision=='float32' else 'float32',device=device,search=s),
        lambda:fb.Evaluator(g,[fb.Request((0,0))],precision=precision,device=device,search='host'),
        lambda:fb.FieldEvaluator(field,precision='float64' if precision=='float32' else 'float32',device=device,search=s),
        lambda:model.compile(precision='float64' if precision=='float32' else 'float32',device=device,search=s),
        lambda:model.compile(precision=precision,device=device,search=s,nodes=16),
        lambda:model.compile(precision=precision,device=device,search=s,kernel='bad'),
        lambda:model.compile(precision=precision,device=device,search=s,compact=q),
        lambda:fb.Evaluator(g,q,precision=precision,device=device,search=s),
        lambda:fb.Request(q),lambda:fb.Request((0,0),q),
        lambda:fb.FieldEvaluator(field,derivative=q,precision=precision,device=device,search=s),
        lambda:fb.FieldEvaluator(field,differential=q,precision=precision,device=device,search=s),
        lambda:fb.DeviceSearch(fake),lambda:fb.DeviceAdjacency(object(),1,1),lambda:fb.Adjacency(),
        lambda:fb.adjacency(g,[[.2,.2]],1.),
        lambda:fb.DeviceAdjacency(s,1,1,precision='float64' if precision=='float32' else 'float32'),
        lambda:s.workspace(1,1,status_source=bad_source_status),lambda:s.workspace(1,1,scales=bad_scales),
        lambda:s.workspace(1,1,periods=(0.,0.)),
        lambda:fb.DeviceSearch(g,particle_grid=grid,cell_width=wrong,support_bound=grid.bound,cell_capacity=16,device=device),
        lambda:owner.prepare_device(q,wrong,pair_capacity=1),lambda:owner.prepare_device(q,h,pair_capacity=-1),
        lambda:batch.update_device(q,wrong),
        lambda:owner.prepare([[.2,.2]],1.),lambda:field_owner.prepare([[.2,.2]],1.),lambda:model.prepare([[.2,.2]],1.),
    ]
    if device.is_cuda:
        cpu=wp.empty_like(coeff,device='cpu')
        calls.extend((lambda:fb.PolynomialField(g,cpu,degree=0),lambda:model.compile(precision=precision,device='cpu',search=s)))
    # Constructing fixture NumPy expressions must not obscure accidental runtime
    # work; even those calls are reached with every production numerical alias blocked.
    with monkeypatch.context() as patch:
        no_work(patch,device)
        for call in calls:
            with pytest.raises((ValueError,TypeError,NotImplementedError)):call()
    np.testing.assert_array_equal(batch.batch.q.numpy(),q.numpy())


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_each_borrowed_grid_array_rejects_wrong_layout_before_work(device,precision,budget,monkeypatch):
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture(device,precision)
    base={name:getattr(grid,name) for name in ('sortedPositions','sortedSupports','sortIndex','hashTable','sortedCellTable','qMin','numCells')}
    replacements={name:wp.empty(a.shape,dtype=wp.float64 if a.dtype!=wp.float64 else wp.float32,device=device) for name,a in base.items()}
    replacements['status']=wp.zeros(1,dtype=wp.int64,device=device)
    for name,bad in replacements.items():
        changed=SimpleNamespace(D=2,**{**base,name:bad})
        with monkeypatch.context() as patch:
            no_work(patch,device)
            with pytest.raises(ValueError):fb.DeviceSearch(g,particle_grid=changed,cell_width=grid.width,support_bound=grid.bound,cell_capacity=16,device=device)


def test_constructor_source_policy_does_not_claim_whole_execution_acceptance(tmp_path):
    import json,subprocess,sys
    from pathlib import Path
    script=Path(__file__).parents[2]/'scripts/bench/fluxbridge_execution_audit.py'
    result=subprocess.run([sys.executable,str(script),'--phase','F1','--output',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
    report=json.loads((tmp_path/'execution-audit.json').read_text())
    assert report['f1_source_passed'] and len(report['construction'])==67
    assert any(x['symbol']=='MaterialIntegrals.__init__' for x in report['construction'])
    assert report['accepted'] is False  # A source audit alone cannot close F6.
    assert report['findings']==[]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_optional_torch_hash_views_borrow_exact_buffers_without_tensor_computation(device,precision,budget,monkeypatch):
    torch=pytest.importorskip('torch')
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture(device,precision)
    arrays={name:wp.to_torch(getattr(grid,name)) for name in ('sortedPositions','sortedSupports','sortIndex','hashTable','sortedCellTable','qMin','numCells')}
    for value in arrays.values():
        if value.is_floating_point():value.requires_grad_(True)
    borrowed=SimpleNamespace(D=2,**arrays)
    def construct():
        search=fb.DeviceSearch(g,particle_grid=borrowed,cell_width=grid.width,support_bound=grid.bound,cell_capacity=64,device=device)
        owner=fb.Evaluator(g,[fb.Request((0,0))],precision=precision,device=device,search=search)
        return search,owner.prepare_device(q,h,pair_capacity=1)
    warm,before=construct();before.launch();expected=before.values.numpy().copy()
    with monkeypatch.context() as patch:
        block(patch,device)
        for name in ('cpu','numpy','item','tolist','to','type','float','double','copy_','sum','matmul'):
            patch.setattr(torch.Tensor,name,reject)
        current,b=construct();b.launch()
    assert current.sorted_positions.ptr==arrays['sortedPositions'].data_ptr()
    for a in (current.sorted_positions,current.sorted_supports,current.qmin,current.width,b.q,b.h):
        assert not a.requires_grad and a.grad is None
    np.testing.assert_array_equal(b.values.numpy(),expected)


@pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA execution unavailable')
@pytest.mark.parametrize('precision,budget',TYPES)
def test_cross_stream_updates_use_explicit_events_and_owned_snapshots(precision,budget,monkeypatch):
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture('cuda:0',precision)
    owner=fb.FieldEvaluator(fb.PolynomialField(g,coeff,degree=0),precision=precision,device=device,search=s)
    b=owner.prepare_device(q,h,pair_capacity=1);b.launch();expected=b.values.numpy().copy()
    changed=wp.full(owner.coefficients.shape,2.,dtype=real,device=device)
    producer=wp.Stream(device=device);consumer=wp.Stream(device=device)
    initial=wp.Event(device=device);ready=wp.Event(device=device);done=wp.Event(device=device)
    with wp.ScopedDevice(device),monkeypatch.context() as patch:
        block(patch,device,True)
        wp.record_event(initial)
        with wp.ScopedStream(producer,sync_enter=False,sync_exit=False):
            wp.wait_event(initial);owner.update_coefficients_device(changed);b.update_device(q,h);wp.record_event(ready)
        with wp.ScopedStream(consumer,sync_enter=False,sync_exit=False):
            wp.wait_event(ready);b.launch();wp.record_event(done)
        # Source writes after the explicit copy-complete event cannot change
        # the compiled snapshot read by an independently ordered consumer.
        wp.wait_event(ready);changed.fill_(9.);wp.wait_event(done)
    np.testing.assert_allclose(b.values.numpy(),expected*2,atol=budget,rtol=budget);b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_whole_construction_owns_primal_snapshots_and_rejects_new_geometry_search(device,precision,budget,monkeypatch):
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture(device,precision)
    # Requires-grad source buffers must not allocate unrequested AD companions.
    for source in (v,coeff,D,c):source.requires_grad=True
    def construct():
        geometry=fb.Geometry(v,2);search,_=search_for(geometry,None,None,grid)
        field=fb.PolynomialField(geometry,coeff,degree=0)
        basis=fb.PolynomialField.basis(geometry,3)
        control=fb.PolynomialField.from_controls(geometry,c,1,'lagrange')
        product=control.product(control,'dot')
        model=fb.AffineResistanceMaterial(geometry,D,c,resistance_degree=0,velocity_degree=1,precompute=True)
        owner=model.compile(precision=precision,device=device,search=search)
        model.prepare_fields_device();owner.material.prepare_fields_device()
        field_owner=fb.FieldEvaluator(field,precision=precision,device=device,search=search)
        return geometry,field,basis,control,product,model,owner,field_owner
    expected=construct()
    with monkeypatch.context() as patch:block(patch,device);objects=construct()
    geometry,field,basis,control,product,model,owner,field_owner=objects
    pairs=[(v,geometry.elements),(coeff,field.coefficients),(c,control._device_plan.controls),
           (D,model.resistance_controls),(c,model.controls),(model.controls,owner.material.controls),
           (model.field.coefficients,owner.evaluator.coefficients),(coeff,field_owner.coefficients)]
    for original,snapshot in pairs:
        assert original.ptr!=snapshot.ptr
        assert snapshot.dtype==real and snapshot.device==device
        assert not snapshot.requires_grad and snapshot.grad is None
    values=[o.coefficients.numpy().copy() for o in (field,basis,control,product,model.field,owner.material.field)]
    v.fill_(0.);coeff.fill_(9.);D.fill_(0.);c.fill_(7.)
    for o,before in zip((field,basis,control,product,model.field,owner.material.field),values):np.testing.assert_array_equal(o.coefficients.numpy(),before)
    # A new geometry owner cannot silently borrow a search compiled for another.
    with monkeypatch.context() as patch:
        no_work(patch,device)
        with pytest.raises(ValueError,match='snapshot'):fb.Evaluator(geometry,[fb.Request((0,0))],precision=precision,device=device,search=s)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_control_updates_are_explicit_snapshots_not_live_dependency_aliases(device,precision,budget,monkeypatch):
    device,real,v,g,s,grid,coeff,D,c,q,h=fixture(device,precision)
    field=fb.PolynomialField.from_controls(g,c,1,'lagrange');product=field.product(field,'dot')
    compiled=fb.FieldEvaluator(field,precision=precision,device=device,search=s)
    model=fb.AffineResistanceMaterial(g,D,c,precompute=True);owner=model.compile(precision=precision,device=device,search=s)
    owner.material.prepare_fields_device()
    previous=[o.coefficients.numpy().copy() for o in (product,compiled,owner.material.field)]
    changed=wp.full(c.shape,.4,dtype=real,device=device)
    pointer=field.coefficients.ptr
    with monkeypatch.context() as patch:block(patch,device,True);field.update_controls_device(changed);model.update_device(D,changed)
    assert field.coefficients.ptr==pointer
    for o,before in zip((product,compiled,owner.material.field),previous):np.testing.assert_array_equal(o.coefficients.numpy(),before)
    with monkeypatch.context() as patch:block(patch,device,True);compiled.update_coefficients_device(field.coefficients);owner.update_device(D,changed)
    assert not np.array_equal(compiled.coefficients.numpy(),np.full_like(previous[1],.1))
    np.testing.assert_array_equal(owner.material.controls.numpy(),changed.numpy())
