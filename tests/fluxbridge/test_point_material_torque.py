"""Direct-area oracle for distributed torque from a constant material."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import Request, ResistanceMaterial
from test_direct_triangle_adoption import prepare
from test_resident_search import DEVICES, TYPES, block


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def split_distributed_load(vertices, query, support, density, center, order, kernel):
    """Area quadrature split where each integration line crosses a spline knot."""
    a,b,c=vertices.astype(float)
    u_axis,v_axis=b-a,c-a
    z,wt=np.polynomial.legendre.leggauss(order)
    z,wt=(z+1)/2,wt/2
    cuts=[0.,1.]
    radii=(support/2,support) if kernel=='cubic' else (support,)
    for radius in radii:
        for origin,axis in ((a,u_axis),(c,b-c)):
            rel=origin-query
            roots=np.roots([axis@axis,2*(axis@rel),rel@rel-radius**2])
            cuts.extend(x.real for x in roots if x.imag==0 and 0 < x.real < 1)
    length=np.linalg.norm(v_axis)
    normal=np.array([v_axis[1],-v_axis[0]])/length
    for d in (-support,-support/2,0.,support/2,support):
        where=(d-(a-query)@normal)/(u_axis@normal)
        if 0 < where < 1:cuts.append(where)
    cuts=np.unique(cuts)
    answer=np.zeros(3)
    for start,stop in zip(cuts[:-1],cuts[1:]):
        u=start+(stop-start)*z
        origin=a+u[:,None]*u_axis
        rel=origin-query
        closest=-(rel@v_axis)/length
        normal_distance=rel@normal
        top=(1-u)*length
        points=[np.zeros_like(u),top,np.clip(closest,0,top)]
        for radius in radii:
            width=np.sqrt(np.maximum(0,(radius-normal_distance)*(radius+normal_distance)))
            points.extend((np.clip(closest-width,0,top),np.clip(closest+width,0,top)))
        limits=np.sort(points,axis=0)
        for lo,hi in zip(limits[:-1],limits[1:]):
            v=lo[:,None]+(hi-lo)[:,None]*z
            point=origin[:,None,:]+v[...,None]*(v_axis/length)
            r=np.linalg.norm(point-query,axis=-1)/support
            deficit=np.maximum(1-r,0)
            if kernel=='cubic':
                weight=(80/(7*np.pi))*(deficit**3-4*np.maximum(.5-r,0)**3)
            elif kernel=='w2':
                weight=(7/np.pi)*deficit**4*(1+4*r)
            elif kernel=='w4':
                weight=(9/np.pi)*deficit**6*(1+6*r+35*r*r/3)
            else:
                weight=(78/(7*np.pi))*deficit**8*(1+8*r+25*r*r+32*r**3)
            measure=wt[:,None]*wt*weight*((stop-start)*abs(u_axis@normal)/support**2)*(hi-lo)[:,None]
            traction=density(u[:,None],v/length) if callable(density) else density
            answer[:2]+=(measure[...,None]*traction).sum(axis=(0,1))
            answer[2]+=(measure*cross(point-center,traction)).sum()
    return answer


def distributed_load(vertices, query, support, density, center, kernel, order):
    """Integrate force and torque densities over the triangle using a Duffy map."""
    if kernel == 'cubic':
        return split_distributed_load(vertices, query, support, density, center, order, kernel)
    z, wt = np.polynomial.legendre.leggauss(order)
    t, wt = (z + 1) / 2, wt / 2
    u, v = t[:, None], t[None, :]
    a, b, c = vertices.astype(float)
    point = (a + u[..., None] * (b - a) + ((1 - u) * v)[..., None] * (c - a))
    jac = abs(cross(b - a, c - a)) * (1 - u)
    r = np.linalg.norm(point - query, axis=-1) / support
    if kernel == 'w2':
        W = (7 / np.pi) * np.maximum(1 - r, 0)**4 * (1 + 4 * r)
    elif kernel == 'w4':
        W = (9 / np.pi) * np.maximum(1 - r, 0)**6 * (1 + 6 * r + 35 / 3 * r*r)
    else:
        W = (78 / (7*np.pi)) * np.maximum(1 - r, 0)**8 * (1 + 8*r + 25*r*r + 32*r**3)
    measure = wt[:, None] * wt[None, :] * jac * W / support**2
    return np.r_[measure.sum() * density, (measure * cross(point - center, density)).sum()]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ['cubic', 'w2', 'w4', 'w6'])
def test_distributed_constant_point_material_torque(device, precision, budget, kernel, monkeypatch):
    real = getattr(wp, precision)
    vertices = np.array([[[0, 0], [.9, -.15], [.15, .85]]], dtype=precision)
    sites = np.array([[-.14, .18]], dtype=precision)
    radii = np.array([.78], dtype=precision)
    raw, grid, q, h = prepare(vertices, sites, radii, (Request((0,0)),), precision, device, kernel)
    ev = raw.evaluator
    D = np.array([[[[1.25, .375], [.375, .75]]]], dtype=precision)
    U = np.array([[[.25, -.5]]], dtype=precision)
    tensor = wp.array(D, dtype=real, device=device)
    skeleton = wp.array(U, dtype=real, device=device)
    owner = ResistanceMaterial(ev.geometry, tensor, skeleton, resistance_degree=0, velocity_degree=0).compile(
        kernel=kernel, precision=precision, device=device, search=ev.device_search)
    batch = owner.prepare_device(q, h, pair_capacity=7)
    ids = wp.array([1], dtype=int, device=device)
    loads = batch.prepare_body_loads(ids, 2)
    assert loads.workspace_bytes == 0 and loads.bary.size == 0
    velocity = wp.array([[.75, .375]], dtype=real, device=device)
    masses = wp.array([1.75], dtype=real, device=device)
    centers = wp.array([[-.5, .25], sites[0]], dtype=real, device=device)

    def verify(body):
        loads.check()
        density = masses.numpy()[0] * (D[0, 0].astype(float) @ (velocity.numpy()[0].astype(float) - U[0, 0]))
        args = (vertices[0], sites[0], float(radii[0]), density, centers.numpy()[body], kernel)
        oracle = distributed_load(*args, 128)
        np.testing.assert_allclose(oracle, distributed_load(*args, 96), atol=budget / 10, rtol=budget / 10)
        measured = np.r_[loads.force.numpy()[body], loads.torque.numpy()[body]]
        np.testing.assert_allclose(measured, oracle, atol=budget, rtol=budget)
        np.testing.assert_array_equal(loads.force.numpy()[1-body], 0.)
        np.testing.assert_array_equal(loads.torque.numpy()[1-body], 0.)
        np.testing.assert_allclose(batch.force.numpy()[0], -oracle[:2], atol=budget, rtol=budget)
        return measured

    with pytest.raises(ValueError, match='current velocity and masses'):
        loads.apply_device(centers)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    original = verify(1)
    # With center == query, a query-point lever approximation would give zero.
    assert abs(original[2]) > 1e-3
    loads.apply_device(centers, velocity=velocity, masses=masses)
    np.testing.assert_array_equal(verify(1), original)

    velocity.fill_(.25)
    masses.fill_(.5)
    ids.zero_()
    U[0, 0] = [-.125, .25]
    skeleton.assign(U)
    owner.update_device(tensor, skeleton)
    batch.apply_device(velocity, masses)
    with pytest.raises(ValueError, match='body loads'):
        loads.check()
    with monkeypatch.context() as patch:
        block(patch, wp.get_device(device), True)
        loads.update_device(ids)
        loads.apply_device(centers, velocity=velocity, masses=masses)
    changed = verify(0)
    assert abs(original[2] - changed[2]) > 1e-3
    with pytest.raises(ValueError, match='overlap'):
        loads.apply_device(centers, velocity=batch.force, masses=masses)
    centers.fill_(wp.nan)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    with pytest.raises(ValueError, match='body loads'):
        loads.check()
    assert np.isnan(loads.torque.numpy()).all() and np.isnan(loads.force.numpy()).all()
    centers.zero_()
    masses.fill_(-1.)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    with pytest.raises(ValueError, match='material'):
        loads.check()
    assert np.isnan(loads.torque.numpy()).all() and np.isnan(loads.force.numpy()).all()
    masses.fill_(.5)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    verify(0)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_equal_opposite_point_forces_leave_a_couple(device, precision, budget):
    vertices = np.array([[[0, 0], [1, 0], [0, 1]]], dtype=precision)
    sites = np.array([[-.1, .4], [.4, -.1]], dtype=precision)
    radii = np.ones(2, dtype=precision)
    raw, grid, q, h = prepare(vertices, sites, radii, (Request((0,0)),), precision, device)
    ev = raw.evaluator
    real = getattr(wp, precision)
    D = wp.array(np.eye(2).reshape(1, 1, 2, 2), dtype=real, device=device)
    U = wp.zeros((1, 1, 2), dtype=real, device=device)
    owner = ResistanceMaterial(ev.geometry, D, U, resistance_degree=0, velocity_degree=0).compile(
        precision=precision, device=device, search=ev.device_search)
    batch = owner.prepare_device(q, h, pair_capacity=2)
    loads = batch.prepare_body_loads(wp.zeros(1, dtype=int, device=device), 1)
    centers = wp.zeros((1, 2), dtype=real, device=device)
    densities = np.array([[0, 1], [0, -1]], dtype=precision)
    velocity = wp.array(densities, dtype=real, device=device)
    masses = wp.ones(2, dtype=real, device=device)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    loads.check()
    refs = [distributed_load(vertices[0], x, 1., rho, np.zeros(2), 'w2', 128)
            for x, rho in zip(sites, densities)]
    expected = sum(refs)
    assert abs(expected[2]) > .01
    np.testing.assert_allclose(loads.force.numpy(), 0., atol=budget)
    np.testing.assert_allclose(loads.torque.numpy(), expected[2], atol=budget, rtol=budget)
    sites[:] = 4.
    q.fill_(ev.api.vec(4., 4., 0.))
    grid.update(sites, radii)
    batch.update_device(q, h)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    loads.check()
    np.testing.assert_array_equal(loads.torque.numpy(), 0.)
    np.testing.assert_array_equal(loads.force.numpy(), 0.)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_long_row_torque_borrows_only_consumed_energy_partials(device, precision, budget, monkeypatch):
    real = getattr(wp, precision)
    vertices = np.array([[[0, 0], [1, 0], [0, 1]], [[3, 0], [4, 0], [3, 1]]], dtype=precision)
    sites = np.array([[.13, -.18], [.63, -.12], [3.22, -.21]], dtype=precision)
    index = np.arange(4099) % len(sites)
    positions = sites[index]
    raw, _, q, h = prepare(vertices, positions, np.ones(len(index)), (Request((0,0)),), precision, device)
    ev = raw.evaluator
    D = wp.array(np.tile(np.eye(2), (2, 1, 1, 1)), dtype=real, device=device)
    U = wp.zeros((2, 1, 2), dtype=real, device=device)
    owner = ResistanceMaterial(ev.geometry, D, U, resistance_degree=0, velocity_degree=0).compile(
        precision=precision, device=device, search=ev.device_search)
    batch = owner.prepare_device(q, h, pair_capacity=len(index))
    loads = batch.prepare_body_loads(wp.array([0,1],dtype=int,device=device), 2)
    center_array = np.array([[-.25, .375], [2.75,.375]], dtype=precision)
    centers = wp.array(center_array, dtype=real, device=device)
    densities = np.array([[.25,.75], [-.625,.375], [.5,.125]], dtype=precision)
    velocity = wp.array(densities[index], dtype=real, device=device)
    masses = wp.ones(len(index), dtype=real, device=device)
    batch.apply_device(velocity, masses)
    power = batch.power.numpy()
    dissipation = batch.dissipation.numpy()
    if wp.get_device(device).is_cuda:
        assert loads.workers > 1
        assert loads.torque_partials.ptr == batch.energy_reduction.levels[0].ptr
        assert loads.torque_partials.ptr != batch.dissipation.ptr
    with pytest.raises(ValueError, match='overlap'):
        energy_view = batch.energy_reduction.levels[0][:4].reshape((2,2))
        loads.apply_device(energy_view, velocity=velocity, masses=masses)
    loads.apply_device(centers, velocity=velocity, masses=masses)
    loads.check()
    expected = np.zeros((2,3))
    for i,(x,rho) in enumerate(zip(sites,densities)):
        body = int(i == 2)
        ref = distributed_load(vertices[body], x, 1., rho, center_array[body], 'w2', 128)
        expected[body] += ref*np.count_nonzero(index==i)
    np.testing.assert_allclose(loads.force.numpy(),expected[:,:2],atol=budget,rtol=budget)
    np.testing.assert_allclose(loads.torque.numpy(),expected[:,2],atol=budget,rtol=budget)
    before = loads.torque.numpy()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        loads.apply_device(centers, velocity=velocity, masses=masses)
    loads.check()
    np.testing.assert_array_equal(loads.torque.numpy(),before)
    np.testing.assert_array_equal(batch.power.numpy(),power)
    np.testing.assert_array_equal(batch.dissipation.numpy(),dissipation)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_cubic_material_knot_support_and_winding(device, precision, budget):
    """Check both torque components, the compact tensor and its forcing."""
    real=getattr(wp,precision)
    # Disjoint, almost tangent, spline knot on the wall, query on an edge
    # and inside, disk enclosed by triangle, triangle enclosed by inner disk.
    scenarios=[((0.,-.9),.75),((0.,-.749),.75),((0.,-.375),.75),
               ((0.,0.),.75),((0.,.15),.5),((0.,1.),.2),((0.,.5),10.),
               ((-.6*.98,-.8*.98),1.)]
    triangle=np.array([[-2.,0.],[2.,0.],[0.,3.]],dtype=precision)
    origins=np.zeros((len(scenarios),2),dtype=precision)
    origins[:,0]=np.arange(len(scenarios))*32
    triangles=np.array([triangle[::(-1 if idx%2 else 1)]+o for idx,o in enumerate(origins)])
    triangles[-1]=origins[-1]+np.array([[0.,0.],[2.,0.],[0.,2.]])
    sites=origins+np.array([x for x,_ in scenarios],dtype=precision)
    radii=np.array([h for _,h in scenarios],dtype=precision)
    raw,_,q,h=prepare(triangles,sites,radii,(),precision,device,'cubic')
    ev=raw.evaluator
    n=len(sites)
    D=np.array([[1.,.25],[.25,1.5]],dtype=precision)
    U=np.array([.25,-.125],dtype=precision)
    owner=ResistanceMaterial(ev.geometry,wp.array(np.tile(D,(n,1,1,1)),dtype=real,device=device),
                             wp.array(np.tile(U,(n,1,1)),dtype=real,device=device),
                             resistance_degree=0,velocity_degree=0).compile(
                                 kernel='cubic',precision=precision,device=device,search=ev.device_search)
    batch=owner.prepare_device(q,h,pair_capacity=n)
    compact=owner.prepare_integrals_device(q,h,pair_capacity=n)
    loads=batch.prepare_body_loads(wp.array(np.arange(n),dtype=int,device=device),n)
    assert compact.batch.work.size==compact.batch.pairs.size==batch.batch.work.size==0
    id_centers=wp.array(sites,dtype=real,device=device)
    mass=wp.ones(n,dtype=real,device=device)
    compact.launch()
    compact.check()
    for direction in np.eye(2):
        vel=(U+direction).astype(precision)
        density=D.astype(float)@direction
        velocity=wp.array(np.tile(vel,(n,1)),dtype=real,device=device)
        loads.apply_device(id_centers,velocity=velocity,masses=mass)
        loads.check()
        reference=np.stack([distributed_load(v,x,float(radius),density,x,'cubic',72)
                            for v,x,radius in zip(triangles,sites,radii)])
        coarse=np.stack([distributed_load(v,x,float(radius),density,x,'cubic',48)
                         for v,x,radius in zip(triangles,sites,radii)])
        np.testing.assert_allclose(coarse,reference,rtol=budget/10,atol=budget/10)
        np.testing.assert_allclose(np.column_stack((loads.force.numpy(),loads.torque.numpy())),
                                   reference,rtol=budget,atol=budget)
        weights=reference[:,0]/density[0]
        # A shallow cap has a positive, tiny mass. Absolute accuracy alone
        # would accept an unphysical force or negative dissipation here.
        assert 0 < weights[1] < budget*1e-2
        cap_mass=compact.resistance.numpy()[[1,-1],0,0]/D[0,0]
        assert np.all(cap_mass>0) and np.all(batch.power.numpy()[[1,-1]]>0)
        np.testing.assert_allclose(cap_mass,weights[[1,-1]],rtol=5e-4 if precision=='float32' else 1e-9,atol=0.)
        np.testing.assert_allclose(compact.resistance.numpy(),weights[:,None,None]*D,rtol=budget,atol=budget)
        np.testing.assert_allclose(compact.forcing.numpy(),weights[:,None]*(D@U),rtol=budget,atol=budget)
