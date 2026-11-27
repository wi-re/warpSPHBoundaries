"""Periodic directed loops with seam, notch and hole controls."""
import numpy as np
import pytest
import warp as wp

from test_polygon_domain import edges, rectangle_sector_reference
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('solid', ['inside', 'outside'])
def test_periodic_polygon_concavity_hole_and_seam(device, precision, budget, solid, monkeypatch):
    device = wp.get_device(device)
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    def array(data, dtype=real):
        return wp.array(np.asarray(data), dtype=dtype, device=device)

    outer = np.array([[-2,-1],[2,-1],[2,1],[.25,1],[.25,.25],[-.75,.25],[-.75,1],[-2,1]])
    hole = np.array([[.75,-.5],[.75,0],[1.25,0],[1.25,-.5]])
    directed = np.concatenate((edges(outer), edges(hole)))
    source = array(directed)
    seam = array([[7, 1]], int)
    mesh = Geometry.polygon(source, solid=solid, periodic_seams=seam)
    mesh.check()
    world = np.array([[-2.125,1.125],[2,1],[1.875,.875],[-1.875,.875],[-.8125,.3125],
                      [-.75,.25],[1.,-.1875],[1.1875,.125],[4.125,1.5],[2.,.75],[-6.,-1.]])
    folded = world.copy()
    folded[:,0] = (folded[:,0]+2)%4-2
    h = np.full(len(world), .375)
    grid = ParticleHashFixture(folded, h, precision=precision, device=device, qmin=(-2,-2),
                               cells=(8,8), width=.5, bound=.4375)
    x, support = array(world), array(h)
    q = wp.empty(len(world), dtype=vec, device=device)
    status = wp.empty(1, dtype=int, device=device)
    search = DeviceSearch(mesh, particle_grid=grid, cell_width=grid.width, support_bound=grid.bound,
                          frame=(array([0,0]),array(np.eye(2))), periodic=array([True,False],bool),
                          domain_max=array([2,2]), cell_capacity=1024, image_capacity=64, device=device)
    search.local_queries_device(x, out=q, status=status)
    requests = [Request((0,0)), Request((0,0), profile='support')]
    options = dict(kernel='w2', precision=precision, device=device)
    batch = Evaluator(mesh, requests, search=search, **options).prepare_device(q,support,pair_capacity=256)
    out = wp.empty_like(support)
    query_angles = np.linspace(-3,3,len(world)).astype(precision)
    half_angles = np.linspace(.25,2.75,len(world)).astype(precision)
    axes = array(np.column_stack((np.cos(query_angles),np.sin(query_angles),np.zeros(len(world)))), vec)
    halves = array(half_angles)
    d = wp.empty_like(support)
    n, hit, u = [wp.empty_like(q) for _ in range(3)]
    feature = wp.empty(len(world), dtype=int, device=device)
    linear, angular = array([.25,-.125]), array([0])

    def contact():
        batch.rigid_contact_device(d,n,feature,world_point=hit,wall_velocity=u,linear_velocity=linear,
                                   angular_velocity=angular,body_id=1,status=status,world_positions=x)

    def launch():
        batch.launch()
        batch.sector_area_device(axes,halves,out)
        contact()

    # Independent rectangle partition and explicit source images. Split the
    # right arm around the hole to form non-overlapping triangles.
    rectangles = [(-2,-.75,-1,1), (-.75,.25,-1,.25), (.25,.75,-1,1),
                  (.75,1.25,-1,-.5),(.75,1.25,0,1),(1.25,2,-1,1)]
    reference_triangles = []
    for i in range(-2,3):
        for xmin,xmax,ymin,ymax in rectangles:
            a,b = xmin+4*i, xmax+4*i
            reference_triangles.extend([[[a,ymin],[b,ymin],[b,ymax]],[[a,ymin],[b,ymax],[a,ymax]]])
    from test_resident_search import search_for
    triangles = Geometry(array(reference_triangles), 2)
    reference_search, reference_grid = search_for(triangles,world,h)
    x3 = array(np.pad(world,((0,0),(0,1))),vec)
    reference = Evaluator(triangles,requests,search=reference_search,**options).prepare_device(
        x3,support,pair_capacity=256)
    reference.launch()
    reference.check()
    def check(h_values):
        batch.check()
        assert status.numpy()[0] == 0
        assert not set(batch.pe.numpy()[:batch.neighbors.check()]).intersection({1,7})
        expected_sector = []
        expected_distances, expected_points, expected_features = [], [], []
        for xy, H, half, direction in zip(world, h_values, half_angles, axes.numpy()):
            delta = int(np.floor((xy[0]+2)/4))
            area = 0.
            for i in range(delta-1,delta+2):
                for xmin,xmax,ymin,ymax in rectangles:
                    area += rectangle_sector_reference(
                        [xmin+4*i,ymin],[xmax+4*i,ymax],xy,H,
                        np.arctan2(float(direction[1]),float(direction[0])),float(half))
            expected_sector.append(area)
            projections = []
            for row,(a,b) in enumerate(directed):
                if row in (1,7):
                    continue
                edge = b-a
                for i in range(delta-1,delta+2):
                    start = a+np.array([4*i,0])
                    t = np.clip((xy-start)@edge/(edge@edge),0,1)
                    point = start+t*edge
                    projections.append((np.linalg.norm(xy-point),row,point))
            radius, row, point = min(projections, key=lambda z: (z[0],z[1]))
            yy, xx = xy[1], xy[0]-4*delta
            interior = any(a <= xx <= b and c <= yy <= d for a,b,c,d in rectangles)
            expected_distances.append(-radius if interior else radius)
            expected_points.append(point)
            expected_features.append(row)
        expected_sector = np.array(expected_sector)
        expected_values, expected_d = reference.numpy(), np.array(expected_distances)
        if solid == 'outside':
            expected_values = np.column_stack((np.ones(len(world)), np.pi*h_values*h_values))-expected_values
            expected_sector = half_angles*h_values*h_values-expected_sector
            expected_d = -expected_d
        np.testing.assert_allclose(batch.numpy(),expected_values,rtol=budget,atol=budget)
        np.testing.assert_allclose(out.numpy(),expected_sector,rtol=budget,atol=budget)
        np.testing.assert_allclose(d.numpy(),expected_d,rtol=budget,atol=budget)
        np.testing.assert_allclose(hit.numpy()[:,:2],expected_points,rtol=budget,atol=budget)
        np.testing.assert_allclose(u.numpy(),np.tile([.25,-.125,0],(len(world),1)),atol=budget)
        finite = expected_d != 0
        np.testing.assert_allclose(n.numpy()[finite,:2],(world-np.array(expected_points))[finite]/expected_d[finite,None],atol=budget)
        np.testing.assert_array_equal(feature.numpy(),expected_features)
        assert batch.offsets.numpy()[9] == batch.offsets.numpy()[8]

    launch()
    check(h)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        launch()
    check(h)
    mesh.update_device(source)
    contact()
    assert status.numpy()[0] != 0 and np.isnan(d.numpy()).all()
    search.rebuild_device()
    search.local_queries_device(x,out=q,status=status)
    batch.update_device(q,support)
    launch()
    check(h)
    changed_h = np.full(len(world),.3125)
    support.fill_(.3125)
    grid.update(folded,changed_h)
    reference_grid.update(world,changed_h)
    reference.update_device(x3,support)
    reference.launch()
    reference.check()
    batch.update_device(q,support)
    launch()
    check(changed_h)


@pytest.mark.parametrize('device', DEVICES)
def test_periodic_polygon_rejects_open_loop_and_mismatched_seams(device):
    outer = np.array([[-2,-1],[2,-1],[2,1],[-2,1]])
    rectangle = edges(outer)
    typed = lambda a,dt: wp.array(a,dtype=dt,device=device)
    for directed,pairs in (
            (rectangle,[[0,1]]),
            (rectangle,[[3,3]]),
            (rectangle + np.array([[[0,0],[0,.25]],[[0,0],[0,0]],[[0,0],[0,0]],[[0,0],[0,0]]]),[[3,1]])):
        geometry = Geometry.polygon(typed(directed,wp.float32),periodic_seams=typed(pairs,wp.int32))
        with pytest.raises(ValueError):
            geometry.check()


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('layout,kernel,mode',[
    *((layout,kernel,mode) for layout in ('compact','spanning') for kernel in ('cubic','w6')
      for mode in ('gradient','shift','jet','mixed','p1')),
    *((layout,kernel,mode) for layout in ('compact','spanning') for kernel in ('w2','w4')
      for mode in ('mixed','p1')),
    *((layout,kernel,'weighted-xy') for layout in ('compact','spanning','compact-two-axis')
      for kernel in ('w2','w4','w6','cubic')),
    *((layout,kernel,'weighted-mixed') for layout in ('compact','spanning')
      for kernel in ('w2','w4','w6','cubic')),
    *((layout,kernel,mode) for layout in ('compact','spanning','compact-two-axis')
      for mode in ('weighted-p1','weighted-gradient','weighted-hessian')
      for kernel in ('w2','w4','w6','cubic')),
])
def test_periodic_powered_shift(device,precision,budget,layout,kernel,mode,monkeypatch):
    from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference, unit_profile, whole_support

    dtype = getattr(wp,precision)
    array = lambda value,dt=dtype: wp.array(value,dtype=dt,device=device)
    two_axis = layout=='compact-two-axis'
    fixture_layout = 'compact' if two_axis else layout
    directed,seams,rectangles,center,sites = fixture(fixture_layout)
    if two_axis:
        center[1] = 1.75
        rectangles = [(1.25,2.25,1.25+4*image,2.25+4*image) for image in range(-2,2)]
        sites = np.array([[1.875,1.9375],[-1.9375,-1.875],[-1.5625,-1.875],
                          [-1.6875,1.8125],[1.5,1.375],[2.,2.],[-2.,-2.],[-2.,1.125],[0.,0.]])
    if mode == 'weighted-xy':
        # A clipped corner supplies a nonzero Cartesian cross moment.
        near_corner = [.21875, 1.03125] if layout == 'spanning' else [2.21875, 2.28125 if two_axis else .53125]
        sites = np.vstack((sites, near_corner))
    axes = slice(None) if two_axis else slice(0,1)
    positions = sites.astype(precision)
    folded = positions.copy()
    folded[:,axes] = (folded[:,axes]+2)%4-2
    support = np.full(len(sites),.375,dtype=precision)
    physical = array(positions)
    radii = array(support)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    queries = wp.empty(len(sites),dtype=vec,device=device)
    status = wp.empty(1,dtype=int,device=device)
    grid = ParticleHashFixture(folded,support,precision=precision,device=device,qmin=(-2,-2),
                               cells=(8,8),width=.5,bound=.4375)
    z = (0,0)
    powered = tuple(Request(z,(axis,),profile='kernel_power5') for axis in (0,1))
    ordinary = tuple(Request(z,(axis,)) for axis in (0,1))
    if mode=='weighted-p1':
        powered = tuple(Request(alpha,profile='kernel_power5') for alpha in ((1,0),(0,1)))
    if mode in ('weighted-gradient','weighted-hessian'):
        derivatives = ((0,),(1,)) if mode=='weighted-gradient' else ((0,0),(0,1),(1,0),(1,1))
        powered = tuple(Request(alpha,d,profile='kernel_power5')
                        for alpha in ((1,0),(0,1)) for d in derivatives)
    if mode == 'weighted-xy':
        powered = (Request((1,1), profile='kernel_power5'),)
    requests = powered
    if mode in ('shift','mixed','p1','weighted-mixed'):
        requests = (Request(z),*ordinary,
                    *(Request(alpha,(axis,)) for alpha in ((1,0),(0,1)) for axis in range(2)),
                    *(Request(z,(axis,),profile='cone') for axis in range(2)),
                    Request(z,(0,0)),Request(z,(1,1)),*powered,Request(z,profile='support'))
    if mode in ('jet','mixed'):
        requests += tuple(Request(z,d,profile='kernel_power5') for d in ((),(0,0),(0,1),(1,1),(1,0)))
    if mode=='p1':
        requests += (Request((1,0)),Request((0,1)))
    if mode=='weighted-mixed':
        requests += (Request(z,profile='kernel_power5'),Request((1,0)),Request((0,1)))
        requests += tuple(Request(alpha,d,profile='kernel_power5') for alpha in ((1,0),(0,1))
                          for d in ((),(0,),(1,),(0,0),(0,1),(1,0),(1,1)))
    derivative_columns = [j for j,r in enumerate(requests)
                          if r.profile=='kernel_power5' and sum(r.alpha)==1 and r.derivative]
    derivative_requests = tuple(requests[j] for j in derivative_columns)
    from warpSPHBoundaries.validation.periodic_power5 import periodic_weighted_reference

    scales = np.array([r.scale for r in requests])
    full = whole_support(requests,kernel)
    powered_cols = tuple(requests.index(r) for r in powered)
    changed = positions[::-1].copy()
    changed[::2,0] += 4
    if two_axis:
        changed[1::2,1] -= 4
    shorter = np.full_like(support,.34375)
    moved,_,_,_,_ = fixture(fixture_layout,shifted_cut=True)
    cases = [(positions,support,directed), (changed,shorter,moved)]
    targets = []
    for points,lengths,_ in cases:
        fine = periodic_reference(rectangles,points,lengths,requests,kernel,96)
        coarse = periodic_reference(rectangles,points,lengths,requests,kernel,72)
        np.testing.assert_allclose(coarse,fine,atol=2.e-11,rtol=2.e-11)
        assert np.all(np.max(np.abs(fine[:,powered_cols]),axis=0)>0)
        if mode=='p1':
            assert np.all(np.max(np.abs(fine[:,-2:]),axis=0)>0)
        targets.append(fine)
    if seams is not None:
        # Move the authored cut without moving the physical wall or changing h.
        cases.insert(1,(positions,support,moved))
        targets.insert(1,targets[0])
    complement = []
    if derivative_requests:
        for points,lengths,_ in cases:
            fine = periodic_weighted_reference(rectangles,points,lengths,derivative_requests,kernel,96,outside=True)
            coarse = periodic_weighted_reference(rectangles,points,lengths,derivative_requests,kernel,72,outside=True)
            np.testing.assert_allclose(coarse,fine,atol=2.e-11,rtol=2.e-11)
            complement.append(fine)
    for solid in ('inside','outside'):
        physical.assign(array(positions))
        radii.assign(array(support))
        grid.update(folded,support)
        geometry = Geometry.polygon(array(directed),solid=solid,
                                    periodic_seams=None if seams is None else array(seams,int))
        search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              frame=(array(center),array(np.eye(2))),periodic=array([True,two_axis],bool),
                              domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
        search.local_queries_device(physical,out=queries,status=status)
        evaluator = Evaluator(geometry,requests,precision=precision,device=device,kernel=kernel,search=search)
        batch = evaluator.prepare_device(queries,radii,pair_capacity=128)
        stream = evaluator.prepare_streamed_device(queries,radii,query_capacity=4,pair_capacity=64)
        batch.launch()
        stream.launch()
        for step,((points,lengths,sides),expected) in enumerate(zip(cases,targets)):
            if step:
                wrapped = points.copy()
                wrapped[:,axes] = (wrapped[:,axes]+2)%4-2
                grid.update(wrapped,lengths)
                physical.assign(array(points))
                radii.assign(array(lengths))
                if seams is not None:
                    geometry.update_device(array(sides))
                    search.rebuild_device()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                if step:
                    search.local_queries_device(physical,out=queries,status=status)
                    batch.update_device(queries,radii)
                batch.values.fill_(wp.nan)
                batch.launch()
                stream.launch()
            assert status.numpy()[0]==0
            batch.check()
            stream.check()
            values = batch.numpy()
            np.testing.assert_array_equal(values,stream.values.numpy())
            assert batch.pairs.capacity==batch.work.capacity==0
            assert all(window.pairs.capacity==window.work.capacity==0 for window in stream.batches)
            if seams is not None:
                assert not set(batch.pe.numpy()[:batch.neighbors.check()]).intersection({1,7})
            if solid=='outside':
                expected = full-expected
                if complement:
                    expected[:,derivative_columns]=complement[step]
            normalized = values.astype(float)*lengths.astype(float)[:,None]**(-scales)
            error = np.abs(normalized-expected)/(1+np.abs(expected))
            assert error.max()<=budget,(np.unravel_index(error.argmax(),error.shape),error.max())
            if mode in ('weighted-p1', 'weighted-xy'):
                signal = np.abs(expected)>1.e-9
                assert signal.any()
                np.testing.assert_allclose(normalized[signal],expected[signal],atol=0,rtol=budget)
            if derivative_requests:
                actual_derivative = normalized[:,derivative_columns]
                exact_derivative = expected[:,derivative_columns]
                nonzero = np.abs(exact_derivative)>1.e-9
                np.testing.assert_allclose(actual_derivative[nonzero],exact_derivative[nonzero],
                                           rtol=budget,atol=0.)
                for alpha in ((1,0),(0,1)):
                    xy = Request(alpha,(0,1),profile='kernel_power5')
                    if xy not in requests:
                        continue
                    yx = Request(alpha,(1,0),profile='kernel_power5')
                    np.testing.assert_array_equal(values[:,requests.index(xy)],values[:,requests.index(yx)])
                    hessian = [requests.index(Request(alpha,d,profile='kernel_power5'))
                               for d in ((0,0),(0,1),(1,1))]
                    direction = np.array([.64,-.96,.36])
                    expected_hessian = expected[:,hessian]
                    error = (normalized[:,hessian]-expected_hessian)@direction
                    scale = np.abs(expected_hessian)@np.abs(direction)+np.sum(np.abs(direction))
                    assert np.max(np.abs(error)/scale)<=budget
            if mode in ('jet','mixed'):
                xy,yx = (requests.index(Request(z,d,profile='kernel_power5')) for d in ((0,1),(1,0)))
                np.testing.assert_array_equal(values[:,xy],values[:,yx])
                hessian = tuple(requests.index(Request(z,d,profile='kernel_power5')) for d in ((0,0),(0,1),(1,1)))
                direction = np.array([.64,-.96,.36])
                work = (normalized[:,hessian]-expected[:,hessian])@direction
                residual_scale = np.abs(expected[:,hessian])@np.abs(direction)
                assert np.max(np.abs(work)/(np.sum(np.abs(direction))+residual_scale))<=budget

            if mode in ('shift','mixed','p1','weighted-mixed'):
                base_cols = tuple(requests.index(r) for r in ordinary)
                ratio = .125/(1.897367*lengths.astype(float))
                factor = (.2/(5*unit_profile(kernel,ratio)**4))[:,None]
                shift = normalized[:,base_cols]+factor*normalized[:,powered_cols]
                work = expected[:,base_cols]+factor*expected[:,powered_cols]
                scale = 1+np.abs(expected[:,base_cols])+factor*np.abs(expected[:,powered_cols])
                assert np.max(np.abs(shift-work)/scale)<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_vertical_periodic_powered_cut_winding(device,precision,budget):
    from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference, periodic_weighted_reference

    directed,seams,rectangles,center,sites = fixture('spanning')
    moved,*_ = fixture('spanning',shifted_cut=True)
    rotation = np.array([[0,-1],[1,0]])
    physical = (sites@rotation.T).astype(precision)
    folded = physical.copy()
    folded[:,1] = (folded[:,1]+2)%4-2
    support = np.full(len(sites),.375,dtype=precision)
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    array = lambda values,dtype=real: wp.array(values,dtype=dtype,device=device)
    geometry = Geometry.polygon(array(directed@rotation.T),periodic_seams=array(seams,int))
    grid = ParticleHashFixture(folded,support,precision=precision,device=device,qmin=(-2,-2),
                               cells=(8,8),width=.5,bound=.4375)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          frame=(array(center),array(np.eye(2))),periodic=array([False,True],bool),
                          domain_max=array([2,2]),cell_capacity=1024,image_capacity=64,device=device)
    world, radii = array(physical), array(support)
    local = wp.empty(len(sites),dtype=vec,device=device)
    status = wp.empty(1,dtype=int,device=device)
    search.local_queries_device(world,out=local,status=status)
    raw=(Request((0,0),profile='kernel_power5'), Request((0,0)))
    weighted=tuple(Request(alpha,d,profile='kernel_power5') for alpha in ((1,0),(0,1))
                   for d in ((0,),(1,),(0,0),(0,1),(1,1)))
    requests=raw+weighted
    kernel = 'w2'
    owner = Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device,search=search)
    batch = owner.prepare_device(local,radii,pair_capacity=128)
    typed=sites.astype(precision)
    expected_raw=periodic_reference(rectangles,typed,support,raw,kernel,96)
    canonical=tuple(Request(r.alpha[::-1],tuple(1-d for d in r.derivative),profile=r.profile)
                    for r in weighted)
    sign=np.array([(-1)**(r.alpha[0]+r.derivative.count(0)) for r in weighted])
    expected_weighted=periodic_weighted_reference(rectangles,typed,support,canonical,kernel,96)*sign
    expected=np.column_stack((expected_raw,expected_weighted))
    scales=np.array([r.scale for r in requests])
    for chart in (directed,moved):
        geometry.update_device(array(chart@rotation.T))
        search.rebuild_device()
        search.local_queries_device(world,out=local,status=status)
        batch.update_device(local,radii)
        batch.launch()
        batch.check()
        assert status.numpy()[0] == 0
        values = batch.numpy().astype(float)
        values *= support.astype(float)[:,None]**(-scales)
        np.testing.assert_allclose(values,expected,rtol=budget,atol=budget)
        nonzero=np.abs(expected_weighted)>1.e-9
        np.testing.assert_allclose(values[:,len(raw):][nonzero],expected_weighted[nonzero],rtol=budget,atol=0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_periodic_weighted_rotated_compact_cut(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.power5 import scalar_oracle
    from warpSPHBoundaries.validation.periodic_power5 import whole_support

    angle=.418
    cs,sn=np.cos(angle),np.sin(angle)
    rotation=np.array([[cs,-sn],[sn,cs]])
    center=np.array([1.75,0.])
    points=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    clipped=np.array([[.53125,.5625],[.59375,.5625],[.65625,.5625],
                      [.53125,.25],[.4375,.4375],[.5625,.4375]])
    corners=(points@rotation.T).astype(precision)
    physical=(clipped@rotation.T+center).astype(precision)
    physical[::2,0]-=4
    folded=physical.copy()
    wide=physical[:,0].astype(float)
    folded[:,0]=wide-4*np.floor((wide+2)/4)
    local=physical.astype(float)-center
    local[:,0]-=4*np.rint(local[:,0]/4)
    dtype=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    array=lambda data,dt=dtype: wp.array(data,dtype=dt,device=device)
    requested=tuple(Request(a,d,profile='kernel_power5') for a in ((1,0),(0,1))
                    for d in ((0,),(1,),(0,0),(0,1),(1,1)))
    scales=np.array([r.scale for r in requested])
    full=whole_support(requested,kernel)
    for h in (.1875,.1796875):
        support=np.full(len(physical),h,dtype=precision)
        grid=ParticleHashFixture(folded,support,precision=precision,device=device,qmin=(-2,-2),
                                 cells=(8,8),width=.5,bound=.4375)
        def target(order):
            return np.array([[scalar_oracle((corners.astype(float)-p)/h,[0.,0.],order,
                                            kernel=kernel,alpha=r.alpha,derivative=r.derivative)
                              for r in requested] for p in local])
        reference=target(112)
        np.testing.assert_allclose(target(80),reference,atol=2.e-11,rtol=2.e-11)
        for solid in ('inside','outside'):
            geometry=Geometry.polygon(array(edges(corners)),solid=solid)
            search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
                                support_bound=grid.bound,frame=(array(center),array(np.eye(2))),
                                periodic=array([True,False],bool),domain_max=array([2,2]),
                                cell_capacity=1024,image_capacity=64,device=device)
            queries=wp.empty(len(physical),dtype=vec,device=device)
            status=wp.empty(1,dtype=int,device=device)
            search.local_queries_device(array(physical),out=queries,status=status)
            owner=Evaluator(geometry,requested,precision=precision,device=device,kernel=kernel,search=search)
            batch=owner.prepare_device(queries,array(support),pair_capacity=64)
            batch.launch()
            batch.check()
            expected=reference if solid=='inside' else full-reference
            actual=batch.numpy().astype(float)*h**(-scales)
            np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget)
            if solid=='inside':
                np.testing.assert_allclose(actual[0],expected[0],atol=0.,rtol=budget)
