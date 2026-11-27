"""A fixed polygon uses one constant PSD tensor and velocity for the domain."""
import numpy as np
import pytest
import warp as wp

from test_polygon_domain import edges
from test_resident_search import DEVICES, TYPES, block, search_for
from warpSPHBoundaries.fluxbridge import Geometry, ResistanceMaterial
from warpSPHBoundaries.validation.polygon_field import rectangle_monomials


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('solid', ['inside','outside'])
@pytest.mark.parametrize('kernel', ['w2','w4','w6','cubic'])
def test_polygon_constant_material_work(device,precision,budget,solid,kernel,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(a,dtype=real):
        return wp.array(np.asarray(a),dtype=dtype,device=device)
    outer = np.array([[0,0],[2,0],[2,2],[0,2]])
    inner = np.array([[.5,.5],[1.5,.5],[1.5,1.5],[.5,1.5]])
    domain = Geometry.polygon(array(np.concatenate((edges(outer),edges(inner[::-1])))),solid=solid)
    q = np.array([[-.125,1],[.125,.125],[.625,.5625],[1,1],[4,4],[2,1]])
    h = np.full(len(q),.375)
    search, _ = search_for(domain,q,h)
    tensor = np.array([[1.5,.25],[.25,.75]])
    skeleton = np.array([.25,-.125])
    velocity = np.array([[.5,-.375],[3.,.25],[-.125,.625],[.875,-.375],[-.5,.125],[.25,-.125]])
    mass = np.array([.5,.25,1.25,1.,.5,.875])
    state,masses = array(velocity),array(mass)
    model = ResistanceMaterial(domain,array(tensor[None,None]),array(skeleton[None,None]),velocity_degree=0)
    forcing = model.prepare_forcing_device()
    assert forcing.shape == (1,1,2)
    np.testing.assert_allclose(forcing.numpy()[0,0],tensor@skeleton,rtol=budget,atol=budget)
    owner = model.compile(precision=precision,device=device,kernel=kernel,search=search)
    batch = owner.prepare_device(array(np.pad(q,((0,0),(0,1))),vec),array(h),pair_capacity=64)
    assert batch.batch.pairs.size == batch.batch.values.size == batch.batch.work.size == 0
    integrals = batch.prepare_integrals_device()
    assert integrals.batch.pairs.size == integrals.batch.work.size == 0
    bodies = batch.prepare_body_loads(array([0],wp.int32),2)
    centers = np.array([[.25,-.75],[1.25,.625]])
    center_array = array(centers)

    def basis(center,order):
        alphas = ((0,0),(1,0),(0,1))
        return np.array([rectangle_monomials(outer[[0,2]],x,H,center,alphas,kernel,order)
                         -rectangle_monomials(inner[[0,2]],x,H,center,alphas,kernel,order)
                         for x,H in zip(q,h)])
    fine = basis(centers[0],96)
    np.testing.assert_allclose(basis(centers[0],64),fine,rtol=1.e-12,atol=1.e-12)
    reference = fine if solid=='inside' else np.column_stack((np.ones(len(q)),q-centers[0]))-fine
    measure = reference[:,0]

    def action():
        bodies.apply_device(center_array,velocity=state,masses=masses)
        integrals.launch()

    def check(D,us,body=0):
        batch.check()
        integrals.check()
        bodies.check()
        slip = velocity-us
        traction = mass[:,None]*(slip@D.T)
        expected = -measure[:,None]*traction
        power = -np.sum(expected*slip,axis=1)
        np.testing.assert_allclose(batch.force.numpy(),expected,rtol=budget,atol=budget)
        np.testing.assert_allclose(batch.reaction.numpy()[0,0],-expected.sum(0),rtol=budget,atol=budget)
        np.testing.assert_allclose(batch.power.numpy(),power,rtol=budget,atol=budget)
        np.testing.assert_allclose(batch.dissipation.numpy()[0],power.sum(),rtol=budget,atol=budget)
        np.testing.assert_allclose(np.sum(batch.force.numpy()*velocity)+batch.reaction.numpy()[0,0]@us,
                                   -batch.dissipation.numpy()[0],rtol=budget,atol=budget)
        assert np.min(batch.power.numpy()) >= -budget
        np.testing.assert_allclose(integrals.resistance.numpy(),measure[:,None,None]*D,rtol=budget,atol=budget)
        np.testing.assert_allclose(integrals.forcing.numpy(),measure[:,None]*(D@us),rtol=budget,atol=budget)
        force = -expected.sum(0)
        arms = reference[:,1:]-measure[:,None]*(centers[body]-centers[0])
        torque = np.sum(arms[:,0]*traction[:,1]-arms[:,1]*traction[:,0])
        np.testing.assert_allclose(bodies.force.numpy()[body],force,rtol=budget,atol=budget)
        np.testing.assert_allclose(bodies.torque.numpy()[body],torque,rtol=budget,atol=budget)
        np.testing.assert_array_equal(bodies.force.numpy()[1-body],0)
        np.testing.assert_array_equal(bodies.torque.numpy()[1-body],0)

    action()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        action()
    check(tensor,skeleton)
    with pytest.raises(ValueError,match='current velocity and masses'):
        bodies.apply_device(center_array)
    force_only = batch.prepare_body_loads(array([0],wp.int32),2,torque=False)
    _, torque = force_only.apply_device()
    assert torque is None
    force_only.check()
    np.testing.assert_array_equal(force_only.force.numpy(),bodies.force.numpy())
    bodies.update_device(array([1],wp.int32))
    with pytest.raises(ValueError,match='stale'):
        bodies.check()
    bodies.apply_device(center_array,velocity=state,masses=masses)
    check(tensor,skeleton,1)
    tensor[0,1] = tensor[1,0] = -.375
    skeleton += [.125,.5]
    D,u = array(tensor[None,None]),array(skeleton[None,None])
    owner.update_device(D,u)
    with pytest.raises(ValueError,match='stale'):
        batch.check()
    action()
    check(tensor,skeleton,1)
    owner.update_device(array((-tensor)[None,None]),u)
    batch.apply_device(state,masses)
    assert np.isnan(batch.force.numpy()).all()
    owner.update_device(D,u)
    action()
    check(tensor,skeleton,1)

    if solid == 'inside':
        # Tile the same ring with four closed rectangles and match the domain
        # totals, including the distributed torque about an off-centre point.
        rectangles = ((0,0,2,.5),(0,1.5,2,2),(0,.5,.5,1.5),(1.5,.5,2,1.5))
        squares = np.array([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]] for x0,y0,x1,y1 in rectangles])
        triangles = squares[:,[[0,1,2],[0,2,3]],:].reshape(-1,3,2)
        mesh = Geometry(array(triangles),2)
        triangle_search,_ = search_for(mesh,q,h)
        triangle_owner = ResistanceMaterial(mesh,array(np.repeat(tensor[None,None],len(triangles),axis=0)),
                                           array(np.repeat(skeleton[None,None],len(triangles),axis=0)),
                                           velocity_degree=0).compile(
                                               precision=precision,device=device,kernel=kernel,search=triangle_search)
        triangle_batch = triangle_owner.prepare_device(array(np.pad(q,((0,0),(0,1))),vec),array(h),pair_capacity=64)
        triangle_body = triangle_batch.prepare_body_loads(array(np.ones(len(triangles)),wp.int32),2)
        triangle_body.apply_device(center_array,velocity=state,masses=masses)
        triangle_body.check()
        for polygon,area in ((batch.force,triangle_batch.force),(batch.power,triangle_batch.power),
                             (bodies.force,triangle_body.force),(bodies.torque,triangle_body.torque)):
            np.testing.assert_allclose(polygon.numpy(),area.numpy(),rtol=budget,atol=budget)


@pytest.mark.parametrize('device', DEVICES)
def test_polygon_material_empty_queries_and_bad_body_owner(device):
    def array(values,dtype=wp.float32):
        return wp.array(np.asarray(values),dtype=dtype,device=device)
    mesh = Geometry.polygon(array(edges([[0,0],[1,0],[1,1],[0,1]])))
    search,_ = search_for(mesh,np.empty((0,2)),np.empty(0))
    owner = ResistanceMaterial(mesh,array(np.eye(2)[None,None]),array([[[0.,0.]]]),
                               velocity_degree=0).compile(precision='float32',device=device,search=search)
    queries,values = wp.empty(0,dtype=wp.vec3,device=device),wp.empty(0,device=device)
    velocity = wp.empty((0,2),device=device)
    batch = owner.prepare_device(queries,values,pair_capacity=0)
    integrals = batch.prepare_integrals_device()
    assert all(output.size == 0 for output in integrals.launch())
    integrals.check()
    centers = array([[.25,-.125]])
    bodies = batch.prepare_body_loads(array([0],wp.int32),1)
    forces,torques = bodies.apply_device(centers,velocity=velocity,masses=values)
    bodies.check()
    np.testing.assert_array_equal(forces.numpy(),0.)
    np.testing.assert_array_equal(torques.numpy(),0.)
    np.testing.assert_array_equal(batch.dissipation.numpy(),0.)
    bodies.update_device(array([1],wp.int32))
    bodies.apply_device(centers,velocity=velocity,masses=values)
    assert np.isnan(forces.numpy()).all() and np.isnan(torques.numpy()).all()
    with pytest.raises(ValueError,match='invalid'):
        bodies.check()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_polygon_point_material_body_loads_follow_nonperiodic_frame(device,precision,budget,monkeypatch):
    from types import SimpleNamespace
    from warpSPHBoundaries.fluxbridge import DeviceSearch
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots

    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(data,dtype=real):
        return wp.array(np.asarray(data),dtype=dtype,device=device)
    geometry = Geometry.polygon(array(edges([[0,0],[2,0],[2,2],[0,2]])))
    q = np.array([[.25,.75],[1,1],[.125,.125],[2.125,1],[3,3]])
    world = array(q)
    supports = wp.full(len(q),.375,dtype=real,device=device)
    domain = SimpleNamespace(dim=2,min=array([-4,-4]),max=array([4,4]),periodic=array([False,False],wp.bool))
    slots = makeHashMapSlots(len(q),domain,array([.375]),device=device)
    grid = slots.update_device(world,supports)
    frame_center,rotation = array([0,0]),array(np.eye(2))
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                          cell_capacity=512,device=device,frame=(frame_center,rotation))
    status = wp.zeros(1,dtype=int,device=device)
    queries = wp.empty(len(q),dtype=vec,device=device)
    search.local_queries_device(world,out=queries,status=status)
    D = np.array([[1.5,.375],[.375,.75]])
    us = np.array([.25,-.125])
    owner = ResistanceMaterial(geometry,array(D[None,None]),array(us[None,None]),velocity_degree=0).compile(
        precision=precision,device=device,kernel='cubic',search=search)
    batch = owner.prepare_device(queries,supports,pair_capacity=20)
    integrals = batch.prepare_integrals_device()
    loads = batch.prepare_body_loads(array([0],wp.int32),1)
    force_only = batch.prepare_body_loads(array([0],wp.int32),1,torque=False)
    stream = owner.prepare_streamed_device(queries,supports,query_capacity=2,pair_capacity=8)
    assert all(b.batch.pairs.size == b.batch.work.size == b.batch.neighbors.reverse.size == 0 for b in stream.batches)
    stream_torque = stream.prepare_body_loads(array([0],wp.int32),1)
    stream_body = stream.prepare_body_loads(array([0],wp.int32),1,torque=False)
    velocity = wp.full((len(q),2),.5,dtype=real,device=device)
    masses = wp.full(len(q),.625,dtype=real,device=device)
    origin = np.array([.375,-.25])
    centers = array(origin[None])
    def action():
        search.local_queries_device(world,out=queries,status=status)
        batch.update_device(queries,supports)
        loads.apply_device(centers,velocity=velocity,masses=masses)
        force_only.apply_device()
        integrals.launch()
        stream_torque.apply_device(centers,velocity=velocity,masses=masses)
        stream_body.apply_device()
    action()
    batch.check()
    loads.check()
    integrals.check()
    stream.check()
    stream_body.check()
    stream_torque.check()
    moments = np.array([rectangle_monomials([[0,0],[2,2]],p,.375,origin,
                                          ((0,0),(1,0),(0,1)),'cubic',96) for p in q])
    traction = .625*(D@(np.array([.5,.5])-us))
    force = moments[:,0,None]*traction
    torque = np.sum(moments[:,1]*traction[1]-moments[:,2]*traction[0])
    np.testing.assert_allclose(loads.force.numpy()[0],force.sum(0),rtol=budget,atol=budget)
    np.testing.assert_allclose(loads.torque.numpy()[0],torque,rtol=budget,atol=budget)
    C = np.array([.5,-.25])
    R = np.array([[0,-1],[1,0]])
    frame_center.assign(array(C))
    rotation.assign(array(R))
    world.assign(array(q[::-1]@R.T+C))
    centers.assign(array((R@origin+C)[None]))
    slots.update_device(world,supports)
    search.update_frame_device(frame_center,rotation)
    with pytest.raises(ValueError,match='stale'):
        loads.check()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        action()
    batch.check()
    loads.check()
    force_only.check()
    integrals.check()
    np.testing.assert_allclose(batch.force.numpy(),-force[::-1],rtol=budget,atol=budget)
    np.testing.assert_allclose(loads.force.numpy()[0],R@force.sum(0),rtol=budget,atol=budget)
    np.testing.assert_allclose(force_only.force.numpy(),loads.force.numpy(),rtol=budget,atol=budget)
    np.testing.assert_allclose(loads.torque.numpy()[0],torque,rtol=budget,atol=budget)
    np.testing.assert_allclose(integrals.resistance.numpy(),moments[::-1,0,None,None]*D,rtol=budget,atol=budget)
    stream.check()
    stream_body.check()
    stream_torque.check()
    for name in ('force','reaction','power','dissipation'):
        np.testing.assert_allclose(getattr(stream,name).numpy(),getattr(batch,name).numpy(),rtol=budget,atol=budget)
    np.testing.assert_allclose(stream_body.force.numpy(),loads.force.numpy(),rtol=budget,atol=budget)
    np.testing.assert_allclose(stream_torque.force.numpy(),loads.force.numpy(),rtol=budget,atol=budget)
    np.testing.assert_allclose(stream_torque.torque.numpy(),loads.torque.numpy(),rtol=budget,atol=budget)
    masses.assign(array([.625,.625,.625,.625,-.125]))
    stream.apply_device(velocity,masses)
    with pytest.raises(ValueError):
        stream.check()
    assert all(np.isnan(a.numpy()).all() for a in (stream.force,stream.power,stream.reaction))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('layout',('compact','compact-wide','compact-two-axis','spanning'))
@pytest.mark.parametrize('kernel', ('w2', 'w4', 'w6', 'cubic'))
def test_periodic_polygon_point_material_parity(device,precision,budget,layout,kernel,monkeypatch):
    from warpSPHBoundaries.fluxbridge import DeviceSearch, Request
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    array=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    periodic_axes = 2 if layout == 'compact-two-axis' else 1
    half_height = 1.875 if periodic_axes == 2 else .5
    if layout in ('compact-wide', 'compact-two-axis'):
        center = np.array([1.75, 1.75 if periodic_axes == 2 else 0.])
        directed = edges([[-1.875, -half_height], [1.875, -half_height],
                          [1.875, half_height], [-1.875, half_height]])
        seams = None
        images_y = (0,) if periodic_axes == 1 else range(-2, 4)
        rectangles = [(center[0]-1.875, center[0]+1.875,
                       center[1]-half_height+4*y, center[1]+half_height+4*y) for y in images_y]
        sites = np.array([[3.65625,.125],[3.8125,.4375],[3.625,-.375],[-.1875,.5625],[1.5,.25]])
        if periodic_axes == 2:
            sites[:, 1] += 3.5
        moved = directed
    else:
        directed,seams,rectangles,center,sites=fixture(layout)
        moved,*_=fixture(layout,shifted_cut=True)
    if layout=='spanning':
        sites=np.vstack((sites,[[2.,0.],[-1.8125,0.]]))
    points=sites.astype(precision)
    shifted=points[::-1].copy()
    shifted[::2, :periodic_axes] += 4
    h=np.full(len(points),.375,dtype=precision)
    changed_h=np.full_like(h,.34375)
    first=np.array([[1.5,.25],[.25,.75]],dtype=precision)
    second=np.array([[.875,-.125],[-.125,1.25]],dtype=precision)
    skeleton=np.array([.25,-.125],dtype=precision)
    next_skeleton=np.array([-.125,.375],dtype=precision)
    rank=np.arange(len(points))
    velocity=np.column_stack((.25+.125*rank,.625-.1875*rank)).astype(precision)
    mass=(.5+.0625*(rank%5)).astype(precision)
    requests=(Request((0,0)),)
    samples=[(points,h,directed,first,skeleton,velocity,mass)]
    if seams is not None:
        samples.append((points,h,moved,first,skeleton,velocity,mass))
    samples.append((shifted,changed_h,moved,second,next_skeleton,velocity[::-1].copy(),mass[::-1].copy()))
    references=[]
    for q,support,*_ in samples:
        fine=periodic_reference(rectangles,q,support,requests,kernel,96)[:,0]
        coarse=periodic_reference(rectangles,q,support,requests,kernel,72)[:,0]
        np.testing.assert_allclose(fine,coarse,rtol=2.e-11,atol=2.e-11)
        references.append(fine)

    for solid in ('inside','outside'):
        folded=points.copy()
        folded[:, :periodic_axes] = (folded[:, :periodic_axes] + 2) % 4 - 2
        grid=ParticleHashFixture(folded,h,precision=precision,device=device,qmin=(-2,-2),
                                 cells=(8,8),width=.5,bound=.4375)
        geometry=Geometry.polygon(array(directed),solid=solid,
                                  periodic_seams=None if seams is None else array(seams,int))
        search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                            frame=(array(center),array(np.eye(2))),periodic=array([True, periodic_axes == 2], bool),
                            domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
        D,us=array(first[None,None]),array(skeleton[None,None])
        material=ResistanceMaterial(geometry,D,us,velocity_degree=0)
        owner=material.compile(precision=precision,device=device,kernel=kernel,search=search)
        world=array(points)
        radii=array(h)
        state,masses=array(velocity),array(mass)
        queries=wp.empty(len(points),dtype=vec,device=device)
        status=wp.empty(1,dtype=int,device=device)
        search.local_queries_device(world,out=queries,status=status)
        resident=owner.prepare_device(queries,radii,pair_capacity=128)
        stream=owner.prepare_streamed_device(queries,radii,query_capacity=4,pair_capacity=64)
        integrals=resident.prepare_integrals_device()
        body_row=array([1],wp.int32)
        resident_body=resident.prepare_body_loads(body_row,2,torque=False)
        stream_body=stream.prepare_body_loads(body_row,2,torque=False)
        has_torque=layout=='spanning' or solid=='inside'
        if has_torque:
            resident_torque=resident.prepare_body_loads(body_row,2)
            stream_torque=stream.prepare_body_loads(body_row,2)
            lever_center=np.array([.1875,-.375],dtype=precision)
            center_array=array(np.vstack((center,center+lever_center)))
        else:
            with pytest.raises(NotImplementedError,match='image lever-arm'):
                resident.prepare_body_loads(body_row,2)

        def apply():
            if has_torque:
                resident_torque.apply_device(center_array,velocity=state,masses=masses)
                stream_torque.apply_device(center_array,velocity=state,masses=masses)
            else:
                resident.apply_device(state,masses)
                stream.apply_device(state,masses)
            integrals.launch()
            resident_body.apply_device()
            stream_body.apply_device()

        apply()
        for step,((q,radius,edges_,tensor,rest_speed,u,m),measure) in enumerate(zip(samples,references)):
            if step:
                mapped=q.copy()
                mapped[:, :periodic_axes] = (mapped[:, :periodic_axes] + 2) % 4 - 2
                grid.update(mapped,radius)
                world.assign(array(q))
                radii.assign(array(radius))
                state.assign(array(u))
                masses.assign(array(m))
                D.assign(array(tensor[None,None]))
                us.assign(array(rest_speed[None,None]))
                if seams is not None:
                    geometry.update_device(array(edges_))
                    search.rebuild_device()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if step:
                    search.local_queries_device(world,out=queries,status=status)
                    owner.update_device(D,us)
                    resident.update_device(queries,radii)
                apply()
            assert status.numpy()[0]==0
            for action in (resident,stream,integrals,resident_body,stream_body):
                action.check()
            if layout=='spanning' and step==0:
                # The support crosses the cut without touching a physical side.
                offsets=resident.batch.offsets.numpy()
                assert offsets[-3]==offsets[-2]
            if layout in ('compact-wide', 'compact-two-axis'):
                count=resident.batch.neighbors.check()
                active_shifts = resident.batch.shifts.numpy()[:count]
                for axis in range(periodic_axes):
                    assert np.any(active_shifts[:, axis] != 0)
            for batch in [resident.batch,integrals.batch,*[b.batch for b in stream.batches]]:
                assert batch.pairs.capacity==batch.work.capacity==0
            weight=measure if solid=='inside' else 1.-measure
            slip=u.astype(float)-rest_speed
            force=-m[:,None]*weight[:,None]*(slip@tensor.T)
            power=-np.sum(force*slip,axis=1)
            net=-force.sum(axis=0)
            assert np.linalg.norm(force)>0.
            for action,bodies in ((resident,resident_body),(stream,stream_body)):
                np.testing.assert_allclose(action.force.numpy(),force,rtol=budget,atol=budget)
                np.testing.assert_allclose(action.power.numpy(),power,rtol=budget,atol=budget)
                np.testing.assert_allclose(action.dissipation.numpy()[0],power.sum(),rtol=budget,atol=budget)
                np.testing.assert_allclose(action.reaction.numpy()[0,0],net,rtol=budget,atol=budget)
                work=np.sum(action.force.numpy().astype(float)*u)+action.reaction.numpy()[0,0]@rest_speed
                np.testing.assert_allclose(work,-power.sum(),rtol=budget,atol=budget)
                np.testing.assert_allclose(bodies.force.numpy()[1],net,rtol=budget,atol=budget)
                np.testing.assert_array_equal(bodies.force.numpy()[0],0.)
            if has_torque:
                local=q.astype(float)-center
                if layout!='spanning':
                    local[:, :periodic_axes] -= 4*np.rint(local[:, :periodic_axes]/4)
                    width = 1.875 if layout in ('compact-wide', 'compact-two-axis') else .5
                    bounds = np.array([[-width, -half_height], [width, half_height]])
                    adjacent_y = (0,) if periodic_axes == 1 else (-1, 0, 1)
                    image_offsets = [[4*x, 4*y] for x in (-1, 0, 1) for y in adjacent_y]
                    def moments(order):
                        return np.array([sum(rectangle_monomials(bounds,p-image,H,lever_center,
                                                                 ((1,0),(0,1)),kernel,order)
                                             for image in image_offsets) for p,H in zip(local,radius)])
                else:
                    lower=float(edges_[:,:,0].min())
                    upper=lower+4.
                    domains=[]
                    for image in (-1,0,1):
                        for a,b,c,d in rectangles:
                            x0,x1=max(lower,a+4*image),min(upper,b+4*image)
                            if x1>x0:
                                domains.append([[x0,c],[x1,d]])
                    def moments(order):
                        angular=[]
                        for p,H in zip(local,radius):
                            epoch=int(np.floor((p[0]-lower)/4.))
                            result=np.zeros(2)
                            for image in (epoch-1,epoch,epoch+1):
                                site=p-np.array([4*image,0])
                                if not lower-float(H)<=site[0]<=upper+float(H):
                                    continue
                                term=sum(rectangle_monomials(bounds,site,H,lever_center,((1,0),(0,1)),kernel,order)
                                         for bounds in domains)
                                if solid=='outside':
                                    band=[[lower,-3.],[upper,3.]]
                                    term=rectangle_monomials(band,site,H,lever_center,((1,0),(0,1)),kernel,order)-term
                                result+=term
                            angular.append(result)
                        return np.array(angular)
                arms=moments(96)
                np.testing.assert_allclose(moments(72),arms,rtol=2.e-11,atol=2.e-11)
                traction=m[:,None]*(slip@tensor.T)
                expected_torque=np.sum(arms[:,0]*traction[:,1]-arms[:,1]*traction[:,0])
                assert abs(expected_torque)>.01
                for reduction in (resident_torque,stream_torque):
                    reduction.check()
                    np.testing.assert_allclose(reduction.torque.numpy(),[0.,expected_torque],rtol=budget,atol=budget)
                    np.testing.assert_allclose(reduction.force.numpy()[1],net,rtol=budget,atol=budget)
            np.testing.assert_allclose(integrals.resistance.numpy(),weight[:,None,None]*tensor,
                                       rtol=budget,atol=budget)
            np.testing.assert_allclose(integrals.forcing.numpy(),weight[:,None]*(tensor@rest_speed),
                                       rtol=budget,atol=budget)
