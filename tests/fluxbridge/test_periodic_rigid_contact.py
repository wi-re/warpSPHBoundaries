"""Unrestricted nearest surface and physical material velocity of compact periodic bodies."""
from itertools import product

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from test_resident_search import DEVICES, TYPES, block


def rectangle_oracle(world, center, rotation, vertices, flags, linear, omega):
    """Independent explicit translated polygons, Euclidean projections in world space."""
    result = []
    for x in world:
        best = None
        centre_copy=np.where(flags,np.floor((x-center)/4+.5),0).astype(int)
        copies=product(*[range(-4, 5) if periodic else [0] for periodic in flags])
        # Equal-radius solutions keep the centre copy first, then x, y, xy.
        copies=sorted(copies,key=lambda k: int(k[0]!=centre_copy[0])+2*int(k[1]!=centre_copy[1]))
        for image in copies:
            image_center = center + 4 * np.array(image)
            v = vertices @ rotation.T + image_center
            local = (x-image_center) @ rotation
            inside = (vertices.min(0) < local).all() and (local < vertices.max(0)).all()
            for row, (a,b) in enumerate(zip(v,np.roll(v,-1,axis=0))):
                segment = b-a
                t = np.clip((x-a)@segment/(segment@segment),0,1)
                point = a if t == 0 else b if t == 1 else a + t*segment
                distance = np.linalg.norm(x-point)
                if best is not None and distance >= abs(best[0]):
                    continue
                signed = -distance if inside else distance
                normal = ((x-point)/signed if distance else np.array([segment[1],-segment[0]])/np.linalg.norm(segment))
                lever = point-image_center
                material_velocity = linear+omega*np.array([-lever[1],lever[0]])
                best = signed, normal, row, point, material_velocity, image
        result.append(best)
    return result


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_live_body_frame_keeps_original_image_across_two_periods(device,precision,budget):
    dev = wp.get_device(device)
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    array = lambda data,dtype=real: wp.array(data,dtype=dtype,device=dev)
    numeric = np.dtype(precision).type
    period = numeric(.7)
    world = np.array([[.66,.39],[.66+2*float(period),.39]],dtype=precision)
    wrapped = world.copy()
    wrapped[1,0] -= numeric(2.)*period
    h = np.full(2,.1,dtype=precision)
    grid = ParticleHashFixture(wrapped,h,precision=precision,device=dev,qmin=(0.,0.),cells=(7,7),width=.1,bound=.1)
    corners = np.array([[-.08,-.06],[.08,-.06],[.08,.06],[-.08,.06]])
    geometry = Geometry(array(corners[[[0,1,2],[0,2,3]]]),2,boundary_sides=array([0,1,4,5],wp.int32))
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          periodic=array([True,False],wp.bool),domain_max=array([period,.7]),
                          cell_capacity=64,image_capacity=18,device=dev)
    q = array(np.column_stack((world,np.zeros(2,dtype=precision))),vec)
    batch = Evaluator(geometry,(),precision=precision,device=dev,search=search).prepare_device(q,array(h),pair_capacity=8)
    distance = wp.empty(2,dtype=real,device=dev)
    normal, point, speed, translation = (wp.empty_like(q) for _ in range(4))
    feature = wp.empty(2,dtype=wp.int32,device=dev)
    status = wp.empty(1,dtype=wp.int32,device=dev)
    centre, rotation = array([.025,.3]), array(np.eye(2))
    batch.rigid_contact_device(distance,normal,feature,body_frame=(geometry,centre,rotation),
        world_positions=array(world),world_point=point,wall_velocity=speed,source_translation=translation,
        linear_velocity=array([.1,.2]),angular_velocity=array([2.]),body_id=7,status=status)
    assert status.numpy()[0] == 0
    np.testing.assert_array_equal(translation.numpy()[:,0],period*np.array([1,3],dtype=precision))
    np.testing.assert_array_equal(translation.numpy()[:,1:],0.)
    np.testing.assert_allclose(distance.numpy(),.03,atol=budget)
    np.testing.assert_allclose(point.numpy()[:,:2],np.column_stack((world[:,0],[.36,.36])),atol=budget)
    np.testing.assert_allclose(speed.numpy()[:,:2],[[-.02,.07],[-.02,.07]],atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('flags',[(True,False), (True,True)])
@pytest.mark.parametrize('polygon',[False, True])
def test_compact_periodic_physical_hit(device,precision,budget,flags,polygon,monkeypatch):
    dev=wp.get_device(device)
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    ar=lambda data,dtype=real:wp.array(data,dtype=dtype,device=dev)
    vertices=np.array([[-.25,-.25],[1.5,-.25],[1.5,1.25],[-.25,1.25]])
    center=np.array([1.875,1.875 if flags[1] else .375])
    world=np.array([[0.,0. if flags[1] else .5],[-1.125,-1.5 if flags[1] else .625],
                    [6.125,6.0 if flags[1] else .25],[-5.6875,.25],[1.75,1.75 if flags[1] else .25],
                    [center[0]+2.625,center[1]+.1875]])
    rotation=np.eye(2); linear=np.array([.375,-.5]); omega=1.25
    projected=world.copy()
    for j in range(2):
        if flags[j]:projected[:,j]=(projected[:,j]+2)%4-2
    h=np.full(len(world),.25)
    grid=ParticleHashFixture(projected,h,precision=precision,device=dev,qmin=(-2,-2),cells=(8,8),width=.5,bound=.25)
    def source(v):
        return ar(np.stack((v,np.roll(v,-1,axis=0)),axis=1) if polygon else v[[[0,1,2],[0,2,3]]])

    if polygon:
        mesh=Geometry.polygon(source(vertices))
    else:
        mesh=Geometry(source(vertices),2,boundary_sides=ar([0,1,4,5],int))
    search=DeviceSearch(mesh,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,frame=(ar(center),ar(rotation)),
                        periodic=ar(flags,bool),domain_max=ar([2,2]),cell_capacity=2048,image_capacity=32,device=dev)
    ev=Evaluator(mesh,[Request((0,0))],precision=precision,kernel='w2',device=dev,search=search)
    q=wp.empty(len(world),dtype=vec,device=dev); x=ar(world); radius=ar(h)
    status=wp.empty(1,dtype=int,device=dev)
    search.local_queries_device(x,out=q,status=status)
    batch=ev.prepare_device(q,radius,pair_capacity=64)
    d=wp.empty_like(radius)
    normal,point,velocity=[wp.empty_like(q) for _ in range(3)]
    translation=wp.empty_like(q)
    feature,body=[wp.empty(len(world),dtype=int,device=dev) for _ in range(2)]
    overlap=wp.empty(len(world),dtype=bool,device=dev)
    kwargs=dict(world_point=point,wall_velocity=velocity,linear_velocity=ar(linear),angular_velocity=ar([omega]),
                body_id=19,body_ids=body,solid_support=overlap,status=status,world_positions=x,
                source_translation=translation)
    def action():
        return batch.rigid_contact_device(d,normal,feature,**kwargs)

    def check():
        assert status.numpy()[0]==0
        refs=rectangle_oracle(world,center,rotation,vertices,flags,linear,omega)
        expected=np.array([row[0] for row in refs])
        np.testing.assert_allclose(d.numpy(),expected,atol=budget,rtol=budget)
        for output,j in ((normal,1),(point,3),(velocity,4)):
            np.testing.assert_allclose(output.numpy()[:,:2],np.array([r[j] for r in refs]),rtol=budget,atol=budget)
            np.testing.assert_array_equal(output.numpy()[:,2],0)
        np.testing.assert_equal(feature.numpy(),[r[2] for r in refs])
        np.testing.assert_equal(overlap.numpy(),expected<h)
        np.testing.assert_equal(body.numpy(),19)
        np.testing.assert_array_equal(translation.numpy()[:,:2],4*np.asarray([r[-1] for r in refs]))
        np.testing.assert_array_equal(translation.numpy()[:,2],0)
        return refs

    action()
    refs=check()
    # The query sees the far side of the translated rectangle. It has no
    # supported interaction and the nearest *centre* image is a different copy.
    assert tuple(refs[0][-1]) == ((-1,-1) if flags[1] else (-1,0))
    assert d.numpy()[0]>h[0] and batch.neighbors.offsets.numpy()[1]==0
    # The final query is exactly midway between two periodic *surfaces*.
    # Its nearest-centre copy has the left face; the neighbouring copy has the
    # opposite normal and a different material velocity.
    assert feature.numpy()[-1] == 3
    np.testing.assert_allclose(normal.numpy()[-1,:2],[-1,0],atol=budget)

    # Compare the public cross-body choice against full explicit image sets.
    other_center=np.array([-.875,-.375]);other_linear=np.array([-.25,1.])
    other_search=DeviceSearch(mesh,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              frame=(ar(other_center),ar(rotation)),periodic=ar(flags,bool),
                              domain_max=ar([2,2]),cell_capacity=2048,image_capacity=32,device=dev)
    other_search.local_queries_device(x,out=q,status=status)
    other_ev=Evaluator(mesh,[Request((0,0))],precision=precision,kernel='w2',device=dev,search=other_search)
    other=other_ev.prepare_device(q,radius,pair_capacity=64)
    other_u=ar(other_linear);other_omega=ar([-.75])
    more_kwargs={**kwargs, 'additional_bodies':((other,2,other_u,other_omega),)}
    batch.rigid_contact_device(d,normal,feature,**more_kwargs)
    other_refs=rectangle_oracle(world,other_center,rotation,vertices,flags,other_linear,-.75)
    expected_id=np.where([abs(a[0])<abs(b[0]) for a,b in zip(refs,other_refs)],19,2)
    assert set(expected_id)=={2,19}
    chosen=[a if label==19 else b for a,b,label in zip(refs,other_refs,expected_id)]
    np.testing.assert_equal(body.numpy(),expected_id)
    np.testing.assert_allclose(point.numpy()[:,:2],[r[3] for r in chosen],atol=budget)
    np.testing.assert_allclose(velocity.numpy()[:,:2],[r[4] for r in chosen],atol=budget)
    def direct_action():
        batch.rigid_contact_device(d,normal,feature,**(more_kwargs | dict(
            body_frame=(mesh,search.frame_center,search.frame_rotation),
            additional_bodies=(((mesh,other_search.frame_center,other_search.frame_rotation),2,other_u,other_omega),))))
    direct_action()
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        direct_action()
    assert status.numpy()[0]==0
    np.testing.assert_equal(body.numpy(),expected_id)
    np.testing.assert_allclose(point.numpy()[:,:2],[r[3] for r in chosen],atol=budget)
    np.testing.assert_allclose(velocity.numpy()[:,:2],[r[4] for r in chosen],atol=budget)
    np.testing.assert_array_equal(translation.numpy()[:,:2],4*np.asarray([r[-1] for r in chosen]))
    mismatch=ar(world+np.array([0.,.125]))
    batch.rigid_contact_device(d,normal,feature,**(kwargs | dict(
        body_frame=(mesh,search.frame_center,search.frame_rotation),world_positions=mismatch)))
    assert status.numpy()[0]!=0 and np.isnan(translation.numpy()).all()
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        action()
    check()
    if dev.is_cuda:
        with wp.ScopedCapture(device=dev) as capture:action()
        def replay():wp.capture_launch(capture.graph)
    else:
        replay=action
    # Move continuously away from axis-aligned frames, keeping the original
    # world query coordinates (including particles outside the primary box).
    rotation[:]=[[.6,-.8],[.8,.6]]
    search.update_frame_device(ar(center),ar(rotation))
    search.local_queries_device(x,out=q,status=status)
    batch.update_device(q,radius)
    replay()
    check()
    rotation[:]=[[0.,-1.],[1.,0.]];center[:]=[-1.875, .5]
    search.update_frame_device(ar(center),ar(rotation))
    replay()
    assert status.numpy()[0]!=0 and np.isnan(point.numpy()).all()
    assert np.isnan(translation.numpy()).all()
    search.local_queries_device(x,out=q,status=status)
    batch.update_device(q,radius)
    replay()
    check()
    # A source tile reaching halfway to its own next image is not a compact
    # body. Integral search can still prepare it, but contact rejects it.
    enlarged=vertices.copy()
    enlarged[:,1]*=2
    mesh.update_device(source(enlarged))
    search.rebuild_device()
    search.local_queries_device(x,out=q,status=status)
    batch.update_device(q,radius)
    if not polygon:
        batch.check()
    replay()
    assert status.numpy()[0]!=0
    assert np.isnan(d.numpy()).all() and np.isnan(velocity.numpy()).all()
    np.testing.assert_equal(body.numpy(),-1)


def channel_tile(parts, precision, device):
    real = getattr(wp, precision)
    vertices, sides, seams, face_at = [], [], [], {}
    cuts = np.linspace(-2, 2, parts+1)
    for lo, hi in [(-.5, 0), (2, 2.5)]:
        left = right = None
        for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            base = 3*len(vertices)
            vertices.extend([[[a, lo], [b, lo], [b, hi]], [[a, lo], [b, hi], [a, hi]]])
            for side, y in [(base, lo), (base+4, hi)]:
                face_at[len(sides)] = y
                sides.append(side)
            if i == 0:
                left = len(sides)
                sides.append(base+5)
            if i == parts-1:
                right = len(sides)
                sides.append(base+1)
        seams.append([left, right])
    return (wp.array(vertices, dtype=real, device=device),
            wp.array(sides, dtype=int, device=device), wp.array(seams, dtype=int, device=device), face_at)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_spanning_channel_physical_contact(device, precision, budget, monkeypatch):
    dev = wp.get_device(device)
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    ar = lambda a, dtype=real: wp.array(a, dtype=dtype, device=dev)
    world = np.array([[-2.125, .125], [-1.875, .125], [2., .25], [1.875, -.125],
                      [-6.125, 1.875], [2.125, 2.125], [.125, 1.], [2., 0.],
                      [6.125, 4.], [1.75, -1.], [.25, -.25]])
    projected = world.copy()
    projected[:, 0] = (projected[:, 0]+2)%4-2
    h = np.full(len(world), .1875)
    grid = ParticleHashFixture(projected, h, precision=precision, device=dev,
                               qmin=(-2, -2), cells=(8, 16), width=.5, bound=.25)
    positions, supports = ar(world), ar(h)
    periodic, upper, rotation = ar([True, False], bool), ar([2, 6]), ar(np.eye(2))
    q = wp.empty(len(world), dtype=vec, device=dev)
    status = wp.empty(1, dtype=int, device=dev)
    d = wp.empty_like(supports)
    normal, point, velocity = [wp.empty_like(q) for _ in range(3)]
    feature, body = [wp.empty(len(q), dtype=int, device=dev) for _ in range(2)]
    overlap = wp.empty(len(q), dtype=bool, device=dev)
    linear, omega = ar([.375, -.5]), ar([0])
    options = dict(world_point=point, wall_velocity=velocity, linear_velocity=linear, angular_velocity=omega,
                   body_id=19, body_ids=body, solid_support=overlap, status=status, world_positions=positions)

    def search_for_mesh(mesh, center):
        return DeviceSearch(mesh, particle_grid=grid, cell_width=grid.width, support_bound=grid.bound,
                            frame=(center, rotation), periodic=periodic, domain_max=upper,
                            cell_capacity=4096, image_capacity=64, device=dev)

    def prepare(mesh, search):
        search.local_queries_device(positions, out=q, status=status)
        ev = Evaluator(mesh, [Request((0, 0))], precision=precision, device=dev, search=search)
        return ev.prepare_device(q, supports, pair_capacity=128)

    physical_faces = np.array([-.5, 0, 2, 2.5])
    fluid_normals = np.array([-1., 1., -1., 1.])
    baseline = None
    for parts in (1, 2):
        coordinates, sides, seams, face_at = channel_tile(parts, precision, device)
        mesh = Geometry(coordinates, 2, boundary_sides=sides, periodic_seams=seams)
        mesh.check()
        seams.fill_(-1)  # The geometry owns its validated topology snapshot.
        center = ar([0, 0])
        search = search_for_mesh(mesh, center)
        batch = prepare(mesh, search)

        def action(**overrides):
            batch.rigid_contact_device(d, normal, feature, **(options | overrides))

        def check(y_shift=0):
            assert status.numpy()[0] == 0
            y = world[:, 1]-y_shift
            face = np.argmin(np.abs(y[:, None]-physical_faces), axis=1)
            expected = (y-physical_faces[face])*fluid_normals[face]
            np.testing.assert_allclose(d.numpy(), expected, rtol=budget, atol=budget)
            np.testing.assert_allclose(normal.numpy(), np.column_stack((np.zeros(len(q)), fluid_normals[face], np.zeros(len(q)))), atol=budget)
            np.testing.assert_allclose(point.numpy(), np.column_stack((world[:, 0], physical_faces[face]+y_shift, np.zeros(len(q)))), atol=budget)
            np.testing.assert_allclose(velocity.numpy(), np.tile([.375, -.5, 0], (len(q), 1)), atol=budget)
            np.testing.assert_equal(body.numpy(), 19)
            np.testing.assert_equal(overlap.numpy(), expected < h)
            np.testing.assert_equal([face_at[row] for row in feature.numpy()], physical_faces[face])
            if parts == 1 and y_shift == 0:
                assert feature.numpy()[6] == 1  # Opposing physical faces tie.
                assert feature.numpy()[-1] == 0  # Both faces of the lower strip tie.

        action()
        check()
        assert batch.neighbors.offsets.numpy()[3] == batch.neighbors.offsets.numpy()[2]
        batch.launch()
        batch.check()
        if baseline is None:
            baseline = batch.numpy().copy()
        np.testing.assert_allclose(batch.numpy(), baseline, rtol=budget, atol=budget)
        with monkeypatch.context() as patch:
            block(patch, dev, True)
            action()
        check()
        if dev.is_cuda:
            with wp.ScopedCapture(device=dev) as capture:
                action()
            def replay():
                wp.capture_launch(capture.graph)
        else:
            replay = action

        # Move the cut through the fixed physical wall and wrap its frame
        # origin through the grid seam. Restore the live query snapshot.
        center.assign([3.875, 0])
        search.update_frame_device(center, rotation)
        replay()
        assert status.numpy()[0] != 0 and np.isnan(d.numpy()).all()
        search.local_queries_device(positions, out=q, status=status)
        batch.update_device(q, supports)
        replay()
        check()
        batch.launch()
        batch.check()
        np.testing.assert_allclose(batch.numpy(), baseline, rtol=budget, atol=budget)

        # A compact obstacle in an adjacent periodic image competes for the
        # row at x=2, y=.25. Its bottom face ties the channel's lower wall.
        obstacle = Geometry(ar([[[-.25,.5],[.25,.5],[.25,.75]],
                                [[-.25,.5],[.25,.75],[-.25,.75]]]),
                            2, boundary_sides=ar([0,1,4,5], int))
        other = prepare(obstacle, search_for_mesh(obstacle, ar([-2,0])))
        obstacle_speed, obstacle_spin = ar([-.25, .75]), ar([.5])
        action(additional_bodies=((other, 3, obstacle_speed, obstacle_spin),))
        assert status.numpy()[0] == 0
        assert body.numpy()[2] == 3 and body.numpy()[6] == 19
        np.testing.assert_allclose(point.numpy()[2], [2, .5, 0], atol=budget)
        np.testing.assert_allclose(normal.numpy()[2], [0, -1, 0], atol=budget)
        np.testing.assert_allclose(velocity.numpy()[2], [-.5, .75, 0], atol=budget)
        action(additional_bodies=((other, 29, obstacle_speed, obstacle_spin),))
        assert body.numpy()[2] == 19

        center.assign([3.875, .0625])
        search.update_frame_device(center, rotation)
        search.local_queries_device(positions, out=q, status=status)
        batch.update_device(q, supports)
        replay()
        check(.0625)
        action(angular_velocity=ar([.25]))
        assert status.numpy()[0] != 0
        assert np.isnan(point.numpy()).all()
        np.testing.assert_equal(body.numpy(), -1)


@pytest.mark.parametrize('device', DEVICES)
def test_spanning_cut_preparation_guards(device):
    vertices, sides, seams, _ = channel_tile(1, 'float32', device)
    pairs = seams.numpy()
    for invalid in (pairs[:1], [pairs[0], pairs[0]], [[-1, 3], pairs[1]], [[0, 2], pairs[1]]):
        mesh = Geometry(vertices, 2, boundary_sides=sides,
                        periodic_seams=wp.array(invalid, dtype=int, device=device))
        with pytest.raises(ValueError):
            mesh.check()
    mesh = Geometry(vertices, 2, boundary_sides=sides, periodic_seams=seams)
    mesh.check()
    moved = vertices.numpy()
    moved[2:, :, 0] += .25
    mesh.update_device(wp.array(moved, dtype=wp.float32, device=device))
    with pytest.raises(ValueError):
        mesh.check()


@pytest.mark.parametrize('device', DEVICES)
def test_spanning_local_y_cut(device):
    real = wp.float32
    def array(a,dtype=real):
        return wp.array(np.asarray(a),dtype=dtype,device=device)
    vertices,sides,seams,_ = channel_tile(1,'float32',device)
    rotation = np.array([[0.,-1.],[1.,0.]])
    mesh = Geometry(array(vertices.numpy()@rotation.T),2,boundary_sides=sides,periodic_seams=seams)
    world = np.array([[-.125,1.875],[-.125,-2.125],[-.125,2.]])
    h = np.full(len(world),.25)
    canonical = world.copy()
    canonical[:,1] = (canonical[:,1]+2)%4-2
    grid = ParticleHashFixture(canonical,h,precision='float32',device=device,qmin=(-2,-2),
                               cells=(8,8),width=.5,bound=.25)
    pos,support = array(world),array(h)
    search = DeviceSearch(mesh,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,device=device,
                          frame=(array([0,0]),array(np.eye(2))),periodic=array([False,True],bool),
                          domain_max=array([2,2]),cell_capacity=2048,image_capacity=32)
    query = wp.empty(len(world),dtype=wp.vec3,device=device)
    status = wp.empty(1,dtype=int,device=device)
    search.local_queries_device(pos,out=query,status=status)
    batch = Evaluator(mesh,[],precision='float32',device=device,search=search).prepare_device(query,support,pair_capacity=48)
    distance = wp.empty_like(support)
    normal,hit,velocity = [wp.empty_like(query) for _ in range(3)]
    feature = wp.empty(len(world),dtype=int,device=device)
    batch.rigid_contact_device(distance,normal,feature,world_point=hit,wall_velocity=velocity,
                               linear_velocity=array([.25,-.5]),angular_velocity=array([0.]),body_id=7,
                               status=status,world_positions=pos)
    assert status.numpy()[0] == 0
    np.testing.assert_array_equal(distance.numpy(),.125)
    np.testing.assert_array_equal(normal.numpy(),np.tile([-1,0,0],(len(world),1)))
    np.testing.assert_array_equal(hit.numpy()[:,1],world[:,1])
