"""Single-body physical contact point and material velocity in world coordinates."""
import numpy as np
import pytest
import torch
import warp as wp

from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.scene.scene import Body
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from test_resident_search import DEVICES, TYPES, block


@pytest.fixture
def producer_stream(device):
    dev = wp.get_device(device)
    if dev.is_cuda:
        # Pose controls are Torch tensors. Share the producer's stream when
        # consuming their storage via zero-copy views.
        stream = wp.Stream(dev)
        with wp.ScopedStream(stream), torch.cuda.stream(wp.stream_to_torch(stream)):
            yield
    else:
        yield


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('mesh',['triangles','polygon'])
def test_world_contact_at_material_point(device,precision,budget,mesh,monkeypatch,producer_stream):
    real = getattr(wp,precision)
    tdtype = getattr(torch,precision)
    dev = wp.get_device(device)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    arr = lambda x,t=real: wp.array(x,dtype=t,device=dev)
    tensor = lambda x: torch.tensor(x,dtype=tdtype,device=device)
    c = np.array([.25,-.5])
    rotation = np.array([[.6,-.8],[.8,.6]])
    body = Body(bodyId=73,center=tensor(c),linearVelocity=tensor([.75,-.5]),
                angularVelocity=tensor(2.),angle=tensor(np.arctan2(.8,.6)),dtype=tdtype)
    centre = wp.empty(2,dtype=real,device=dev)
    R = wp.empty((2,2),dtype=real,device=dev)
    status = wp.empty(1,dtype=wp.int32,device=dev)
    body.pose.copy_frame_device(centre,R,status)
    corner = np.array([[0,0],[2,0],[2,1],[0,1]])
    if mesh=='triangles':
        triangles = corner[[[0,1,2],[0,3,2]]]
        geometry = Geometry(arr(triangles),2,boundary_sides=arr([0,1,4,3],wp.int32))
    else:
        geometry = Geometry.polygon(arr(np.stack([corner,np.roll(corner,-1,axis=0)],axis=1)))
    local = np.array([[.5,-.25],[2.25,1.25],[.6,.2]])
    hit = np.array([[.5,0],[2,1],[.6,0]])
    unit = np.array([[0,-1],[1/np.sqrt(2),1/np.sqrt(2)],[0,-1]])
    world = local @ rotation.T + c
    h = np.full(len(local),.3)
    grid = ParticleHashFixture(world,h,precision=precision,device=dev)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          cell_capacity=1024,device=dev,frame=(centre,R))
    ev = Evaluator(geometry,[Request((0,0))],precision=precision,device=dev,search=search)
    q = wp.empty(len(h),dtype=vec,device=dev)
    search.local_queries_device(arr(world),out=q,status=status)
    batch = ev.prepare_device(q,arr(h),pair_capacity=len(h)*geometry.element_count)
    d = wp.empty(len(h),dtype=real,device=dev)
    normal,point,u = [wp.empty_like(q) for _ in range(3)]
    f,ids = [wp.empty(len(h),dtype=wp.int32,device=dev) for _ in range(2)]
    overlap = wp.empty(len(h),dtype=wp.bool,device=dev)
    omega = wp.from_torch(body.angularVelocity.reshape(1))
    lin = wp.from_torch(body.linearVelocity)
    args = dict(world_point=point,wall_velocity=u,linear_velocity=lin,angular_velocity=omega,
                body_id=body.bodyId,body_ids=ids,status=status,solid_support=overlap)

    def check_state():
        bdist = np.array([.25,np.sqrt(.125),-.2])
        np.testing.assert_allclose(d.numpy(),bdist,rtol=budget,atol=budget)
        pad = lambda xy: np.pad(xy,((0,0),(0,1)))
        np.testing.assert_allclose(normal.numpy(),pad(unit@rotation.T),rtol=budget,atol=budget)
        np.testing.assert_allclose(point.numpy(),pad(hit@rotation.T+c),rtol=budget,atol=budget)
        expected = body.velocityAt(tensor(hit@rotation.T+c)).cpu().numpy()
        np.testing.assert_allclose(u.numpy(),pad(expected),rtol=budget,atol=budget)
        np.testing.assert_array_equal(f.numpy(),[0,1,0])
        np.testing.assert_array_equal(ids.numpy(),[73]*len(h))
        np.testing.assert_array_equal(overlap.numpy(),bdist<h)
        assert status.numpy()[0]==0

    batch.rigid_contact_device(d,normal,f,**args)
    check_state()
    batch.rigid_contact_device(d,normal,f,**{**args,'body_ids':None,'solid_support':None})
    assert status.numpy()[0] == 0
    body.linearVelocity.add_(1.5)
    body.angularVelocity.fill_(-.75)
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        batch.rigid_contact_device(d,normal,f,**args)
    check_state()
    if dev.is_cuda:
        with wp.ScopedCapture(device=dev) as graph:
            batch.rigid_contact_device(d,normal,f,**args)
        omega.fill_(1.25)
        wp.capture_launch(graph.graph)
        check_state()
    with pytest.raises(ValueError,match='overlap'):
        batch.rigid_contact_device(d,normal,f,**{**args,'world_point':normal})
    with pytest.raises(ValueError,match='body_id'):
        batch.rigid_contact_device(d,normal,f,**{**args,'body_id':-1})
    omega.fill_(float('nan'))
    batch.rigid_contact_device(d,normal,f,**args)
    assert status.numpy()[0]!=0
    for a in (d,normal,point,u):
        assert np.isnan(a.numpy()).all()
    np.testing.assert_array_equal(ids.numpy(),-1)
    np.testing.assert_array_equal(f.numpy(),-1)
    assert not overlap.numpy().any()
    # A finite rate can overflow at one hit. The action invalidates the
    # entire output set and leaves the shared search reusable on recovery.
    omega.fill_(np.finfo(precision).max)
    batch.rigid_contact_device(d,normal,f,**args)
    assert status.numpy()[0]!=0 and np.isnan(u.numpy()).all()
    np.testing.assert_array_equal(ids.numpy(),-1)
    omega.fill_(.75)
    batch.rigid_contact_device(d,normal,f,**args)
    check_state()

    # Pose motion invalidates prepared local queries, including contact state.
    c += [.5,.25]
    rotation = np.eye(2)
    body.center.copy_(tensor(c))
    body.angle.zero_()
    body.pose.copy_frame_device(centre,R,status)
    search.update_frame_device(centre,R)
    batch.rigid_contact_device(d,normal,f,**args)
    assert status.numpy()[0]!=0 and np.isnan(point.numpy()).all()
    np.testing.assert_array_equal(ids.numpy(),-1)
    world = local @ rotation.T + c
    grid.update(world,h)
    search.local_queries_device(arr(world),out=q,status=status)
    batch.update_device(q,arr(h))
    batch.rigid_contact_device(d,normal,f,**args)
    check_state()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_nearest_rigid_surface_moves_and_breaks_ties_by_body_label(device, precision, budget, monkeypatch):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    dev = wp.get_device(device)
    arr = lambda x, dtype=real: wp.array(x, dtype=dtype, device=dev)
    world = np.array([[-1.75, 0.], [0., 0.], [1.25, 0.]])
    h = np.array([.375, .375, .375])
    grid = ParticleHashFixture(world, h, precision=precision, device=dev)
    vertices = np.array([[-.5,-.5], [.5,-.5], [.5,.5], [-.5,.5]])
    poly = Geometry.polygon(arr(np.stack([vertices, np.roll(vertices,-1,axis=0)],axis=1)))
    triangles = Geometry(arr(vertices[[[0,1,2],[0,2,3]]]), 2,
                         boundary_sides=arr([0,1,4,5],wp.int32))
    status = wp.empty(1,dtype=int,device=dev)
    world_q = arr(world)
    supports = arr(h)
    identity = arr(np.eye(2))

    def make(geometry, center):
        search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              cell_capacity=1024,device=dev,frame=(arr(center),identity))
        q = wp.empty(len(h),dtype=vec,device=dev)
        search.local_queries_device(world_q,out=q,status=status)
        ev = Evaluator(geometry,[Request((0,0))],precision=precision,device=dev,search=search)
        return ev.prepare_device(q,supports,pair_capacity=len(h)*geometry.element_count),q

    left, _ = make(poly, [-1,0])
    right, right_q = make(triangles, [1,0])
    u1, u2, spin = arr([1,2]), arr([-1,3]), arr([2])
    d = wp.empty(len(h),dtype=real,device=dev)
    normal,point,velocity = [wp.empty(len(h),dtype=vec,device=dev) for _ in range(3)]
    feature,ids = [wp.empty(len(h),dtype=int,device=dev) for _ in range(2)]
    overlap = wp.empty(len(h),dtype=wp.bool,device=dev)
    kwargs = dict(world_point=point,wall_velocity=velocity,status=status,body_ids=ids,solid_support=overlap)
    left_body = (left, 15, u1, spin)
    right_body = (right, 3, u2, spin)

    def launch(first, other, **options):
        return first[0].rigid_contact_device(d,normal,feature,linear_velocity=first[2],angular_velocity=first[3],
            body_id=first[1],additional_bodies=(other,),world_positions=world_q,**{**kwargs,**options})

    def check_initial():
        assert status.numpy()[0] == 0
        np.testing.assert_array_equal(ids.numpy(),[15,3,3])
        np.testing.assert_array_equal(feature.numpy(),[3,3,1])
        np.testing.assert_allclose(d.numpy(),[.25,.5,-.25],atol=budget)
        np.testing.assert_allclose(point.numpy(),[[-1.5,0,0],[.5,0,0],[1.5,0,0]],atol=budget)
        np.testing.assert_allclose(normal.numpy(),[[-1,0,0],[-1,0,0],[1,0,0]],atol=budget)
        np.testing.assert_allclose(velocity.numpy(),[[1,1,0],[-1,2,0],[-1,4,0]],atol=budget)
        np.testing.assert_array_equal(overlap.numpy(),[True,False,True])

    launch(left_body,right_body)
    check_initial()
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        launch(right_body,left_body)
    check_initial()
    launch(left_body,right_body,body_ids=None,solid_support=None)
    np.testing.assert_allclose(velocity.numpy()[1],[-1,2,0],atol=budget)
    with pytest.raises(ValueError,match='distinct'):
        launch(left_body,(right,15,u2,spin))
    # Aliasing the other body's kinematics must fail before any output is touched.
    with pytest.raises(ValueError,match='overlap'):
        launch(left_body,(right,3,d[:2],spin))

    # The old query snapshot becomes stale even if the moved body would lose.
    search = right.evaluator.device_search
    search.update_frame_device(arr([2,0]),arr([[0.,-1.],[1.,0.]]))
    launch(left_body,right_body)
    assert status.numpy()[0] != 0 and np.isnan(point.numpy()).all()
    np.testing.assert_array_equal(ids.numpy(),-1)
    assert not overlap.numpy().any()
    search.local_queries_device(world_q,out=right_q,status=status)
    right.update_device(right_q,supports)
    launch(left_body,right_body)
    assert status.numpy()[0] == 0
    np.testing.assert_array_equal(ids.numpy(),[15,15,3])
    np.testing.assert_allclose(point.numpy(),[[-1.5,0,0],[-.5,0,0],[1.5,0,0]],atol=budget)
    np.testing.assert_allclose(d.numpy(),[.25,.5,.25],atol=budget)
    np.testing.assert_allclose(velocity.numpy(),[[1,1,0],[1,3,0],[-1,2,0]],atol=budget)

    # Reusing a grid object across time steps does not imply matching body
    # snapshots. The other body is rebuilt for new world queries first.
    moved_world = world.copy()
    moved_world[0,1] += .125
    world_q.assign(moved_world.astype(precision))
    grid.update(moved_world,h)
    search.local_queries_device(world_q,out=right_q,status=status)
    right.update_device(right_q,supports)
    launch(left_body,right_body)
    assert status.numpy()[0] != 0
    np.testing.assert_array_equal(ids.numpy(), -1)
    assert np.isnan(d.numpy()).all()

    # Both solids contain query zero after their poses move. Its distances to
    # the left and right surfaces are 0.25 and 0.125. Select the closer surface
    # and its signed distance/velocity regardless of submission order.
    world_q.assign(world.astype(precision))
    grid.update(world,h)
    left_q = wp.empty_like(right_q)
    for source, q, center in ((left,left_q,[-1.5,0]), (right,right_q,[-1.375,0])):
        body_search = source.evaluator.device_search
        body_search.update_frame_device(arr(center),identity)
        body_search.local_queries_device(world_q,out=q,status=status)
        source.update_device(q,supports)
    for a,b in ((left_body,right_body),(right_body,left_body)):
        launch(a,b)
        assert status.numpy()[0] == 0
        assert ids.numpy()[0] == 3
        assert abs(d.numpy()[0] + .125) <= budget
        np.testing.assert_allclose(point.numpy()[0],[-1.875,0,0],atol=budget)
        np.testing.assert_allclose(velocity.numpy()[0],[-1,2,0],atol=budget)
