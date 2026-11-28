"""Framed groups borrow one adjacency and retain only sparse projection rows."""
import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator, Geometry, Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_framed_bodies_keep_one_snapshot_and_sparse_row_budget(device,precision,budget,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    def array(data,dtype=real):
        return wp.array(data,dtype=dtype,device=device)

    q = [[.1,.35],[-.2,.35],[.2,-.35]]
    h = [.4]*len(q)
    grid = ParticleHashFixture(q,h,precision=precision,device=device,qmin=(-1.,-1.),
                               cells=(8,8),width=.25,bound=.4)
    world,supports = array(q),array(h)
    rotation = array([[1.,0.],[0.,1.]])
    first = (Geometry.discs(array([[0.,0.]]),array([.25])),array([0.,0.]),rotation)
    second = (Geometry.discs(array([[0.,0.]]),array([.25])),array([.125,0.]),rotation)
    # Give each individual body enough capacity. The shared sparse projection
    # must still reject if those body/query rows do not fit collectively.
    options = dict(particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=64,
                   project_gradient=True)
    requests = (Request((0,0)),)
    failed = Evaluator.prepare_framed_bodies_device((first,second),requests,pair_capacity=3,**options)
    failed.update_device(world,supports)
    failed.launch()
    with pytest.raises(OverflowError,match='projection-row capacity'):
        failed.check()
    status = wp.empty(1,dtype=wp.int32,device=device)
    control = array([[.25,.5,.1],[.1,-.75,-.125]])
    packing = array([1.])
    out = wp.empty(len(q),dtype=real,device=device)
    failed.rigid_body_gradient_device(control,out,packing=packing,status=status)
    assert status.numpy()[0] == 3 and np.isnan(out.numpy()).all()

    batch = Evaluator.prepare_framed_bodies_device((first,second),requests,pair_capacity=12,**options)
    batch.update_device(world,supports)
    batch.launch()
    batch.check()
    assert batch.retained_pair_value_bytes == 0
    assert batch.projection.capacity == 6
    assert batch.projection.bytes == 6*(16 if precision == 'float32' else 28)+12
    a,b = batch._batches
    assert a.neighbors.positions is b.neighbors.positions and a.neighbors.scan is b.neighbors.scan
    assert a.evaluator.device_search.work_cells is b.evaluator.device_search.work_cells
    assert a.values is b.values
    rows = batch.projection.rows
    coefficients = batch.projection.coefficients
    transpose = wp.empty((2,3),dtype=real,device=device)
    weight = array([.125,-.25,.5])
    distance = wp.empty(len(q),dtype=real,device=device)
    normal = wp.empty(len(q),dtype=vec,device=device)
    feature = wp.empty(len(q),dtype=wp.int32,device=device)
    linear,spin = array([.1,-.1]),array([.2])

    def contact():
        return batch.rigid_contact_device(distance,normal,feature,status=status,body_id=0,body_frame=first,
            linear_velocity=linear,angular_velocity=spin,additional_bodies=((second,1,linear,spin),))

    def project():
        batch.rigid_body_gradient_device(control,out,packing=packing,status=status)
        batch.rigid_body_gradient_device(weight,transpose,packing=packing,status=status,mode='transpose')

    contact()
    project()
    old_distance,old_force = distance.numpy().copy(),out.numpy().copy()
    np.testing.assert_allclose(weight.numpy() @ old_force,np.sum(control.numpy()*transpose.numpy()),atol=budget,rtol=budget)
    updated_pose = array([-.375,0.])
    wp.copy(first[1],updated_pose)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        search_type = type(a.evaluator.device_search)
        def reject_rebuild(*args,**kwargs):
            pytest.fail('prepared contact or projection rebuilt body search')
        patch.setattr(search_type,'rebuild_device',reject_rebuild)
        contact()
        project()
    np.testing.assert_array_equal(distance.numpy(),old_distance)
    np.testing.assert_array_equal(out.numpy(),old_force)
    with pytest.raises(ValueError,match='overlap'):
        batch.rigid_body_gradient_device(control,out,packing=packing,status=batch.status)

    # Invalid caller controls may be corrected using the same geometry snapshot.
    wp.copy(spin,array([np.nan]))
    contact()
    assert status.numpy()[0] != 0
    batch.check()
    wp.copy(spin,array([.2]))
    contact()
    assert status.numpy()[0] == 0
    batch.launch()
    contact()
    project()
    assert not np.array_equal(distance.numpy(),old_distance)
    assert not np.array_equal(out.numpy(),old_force)
    assert batch.projection.rows is rows and batch.projection.coefficients is coefficients


@pytest.mark.parametrize('device',DEVICES)
def test_framed_disc_ratio_error_identifies_integration(device):
    def array(data):
        return wp.array(data,dtype=wp.float32,device=device)

    q,h = [[.49,0.]],[.5]
    grid = ParticleHashFixture(q,h,precision='float32',device=device,qmin=(-1.,-1.),
                               cells=(8,8),width=.25,bound=.5)
    disc = Geometry.discs(array([[0.,0.]]),array([.04]))
    body = (disc,array([0.,0.]),array([[1.,0.],[0.,1.]]))
    batch = Evaluator.prepare_framed_bodies_device((body,),(Request((0,0)),),particle_grid=grid,
        cell_width=grid.width,support_bound=grid.bound,cell_capacity=64,pair_capacity=8)
    batch.update_device(array(q),array(h))
    assert np.isnan(batch.launch().numpy()).all()
    with pytest.raises(ValueError,match='partial disc evaluation requires 0.125 <= radius/support <= 16'):
        batch.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('shape',('triangle','disc'))
def test_framed_sector_input_error_is_recoverable(device,shape):
    def array(data,dtype=wp.float32):
        return wp.array(data,dtype=dtype,device=device)

    q,h = [[.25,.1]],[.3]
    grid = ParticleHashFixture(q,h,precision='float32',device=device,qmin=(-1.,-1.),
                               cells=(8,8),width=.25,bound=.3)
    if shape=='disc':
        geometry = Geometry.discs(array([[0.,0.]]),array([.2]))
    else:
        geometry = Geometry(array([[[-.2,-.2],[.2,-.2],[.2,.2]]]),2,
                            boundary_sides=array([0,1,2],wp.int32))
    body = (geometry,array([0.,0.]),array([[1.,0.],[0.,1.]]))
    batch = Evaluator.prepare_framed_bodies_device((body,),(Request((0,0),profile='support'),),particle_grid=grid,
        cell_width=grid.width,support_bound=grid.bound,cell_capacity=64,pair_capacity=8,project_gradient=True)
    batch.update_device(array(q),array(h))
    batch.launch()
    out,axes,angle = array([0.]),array([[-1.,0.,0.]],wp.vec3),array([1.])
    batch.sector_area_device(axes,angle,out)
    valid = out.numpy().copy()
    assert valid[0]>0.
    wp.copy(angle,array([-.2]))
    batch.sector_area_device(axes,angle,out)
    assert np.isnan(out.numpy()).all() and batch.sector_status.numpy()[0]!=0
    batch.check()
    wp.copy(angle,array([1.]))
    batch.sector_area_device(axes,angle,out)
    assert batch.sector_status.numpy()[0]==0
    np.testing.assert_array_equal(out.numpy(),valid)
