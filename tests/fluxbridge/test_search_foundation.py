"""F2: independent candidate/image oracle, moving data and retained device work."""
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency,Evaluator,Request,ResistanceMaterial,AffineResistanceMaterial,PolynomialField,monomials
from test_resident_search import DEVICES,TYPES,block


def setup_case(device,precision,dimension,periodic,*,surface=False,n=127,e=7,bound=.37):
    rng=np.random.default_rng(1281);real=wp.float32 if precision=='float32' else wp.float64
    anchors=rng.uniform(-.15,1.65,(e,dimension));offset=np.vstack((np.zeros(dimension),np.eye(dimension)*.17))
    if surface:offset=offset[:3]
    vertices=(anchors[:,None,:]+offset).astype(precision)
    q=rng.uniform(-1.5,3.1,(n,dimension)).astype(precision);h=rng.uniform(.15,bound,n).astype(precision)
    low=np.zeros(dimension,dtype=precision);high=np.asarray([1.5,1.7,2.1][:dimension],dtype=precision)
    flags=np.asarray(periodic,dtype=bool)
    domain=SimpleNamespace(dim=dimension,min=wp.array(low,dtype=real,device=device),max=wp.array(high,dtype=real,device=device),periodic=wp.array(flags,dtype=bool,device=device))
    radius=wp.array([bound],dtype=real,device=device);x=wp.array(q,dtype=real,device=device);r=wp.array(h,dtype=real,device=device)
    slots=makeHashMapSlots(n,domain,radius,device=device);grid=slots.update_device(x,r)
    geo=Geometry(wp.array(vertices,dtype=real,device=device),dimension,measure='surface' if surface else 'volume')
    options=dict(periodic=slots.periodicT,image_capacity=e*512) if flags.any() else {}
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=e*4096,device=device,**options)
    adj=DeviceAdjacency(search,n,max(1,n*e*128))
    packed=wp.array(np.pad(q,((0,0),(0,3-dimension))),dtype=search.api.vec,device=device)
    return SimpleNamespace(**locals())


def oracle(c):
    # Host-only, independent enumeration of all relevant physical images.
    q=c.q.astype(np.float64);low=c.low.astype(np.float64);high=c.high.astype(np.float64);length=high-low
    q[:,c.flags]=low[c.flags]+np.mod(q[:,c.flags]-low[c.flags],length[c.flags])
    lo=c.vertices.astype(np.float64).min(1);hi=c.vertices.astype(np.float64).max(1)
    rows=[];margin=64*np.finfo(c.precision).eps
    axes=[range(-4,5) if f else (0,) for f in c.flags]
    for i,x in enumerate(q):
        for e in range(len(lo)):
            for image in product(*axes):
                shift=np.array(image)*length
                delta=np.maximum(0,np.maximum(lo[e]+shift-x,x-hi[e]-shift))/float(c.h[i])
                if delta@delta<=1+margin:rows.append((i,e,*shift,*([0.]*(3-c.dimension))))
    return np.asarray(sorted(rows),dtype=np.float64).reshape(-1,5)


def assert_pairs(c):
    c.slots.check();c.geo.check();count=c.adj.check();expected=oracle(c)
    actual=np.column_stack((c.adj.query.numpy()[:count],c.adj.element.numpy()[:count],c.adj.shift.numpy()[:count]))
    assert count==len(expected)
    np.testing.assert_allclose(actual,expected,atol=2e-6 if c.precision=='float32' else 1e-14,rtol=0)
    ei=expected[:,1].astype(int)
    np.testing.assert_array_equal(c.adj.reverse.numpy()[:count],np.argsort(ei,kind='stable'))
    np.testing.assert_array_equal(c.adj.reverse_offsets.numpy(),np.r_[0,np.cumsum(np.bincount(ei,minlength=len(c.vertices)))])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension,surface,periodic',[(2,False,(False,False)),(2,False,(True,False)),(2,False,(True,True)),(3,False,(False,False,False)),(3,False,(True,False,True)),(3,True,(True,True,True))])
def test_candidates_images_and_changed_geometry(device,precision,budget,dimension,surface,periodic,monkeypatch):
    c=setup_case(device,precision,dimension,periodic,surface=surface)
    c.adj.update(c.packed,c.r);assert_pairs(c)
    pointers={k:a.ptr for k,a in vars(c.search).items() if isinstance(a,wp.array)}
    before=c.adj.generation.numpy()[0]
    c.vertices+=np.asarray([.31,-.17,.11][:dimension],dtype=precision)
    source=wp.array(c.vertices,dtype=c.real,device=device)
    c.q=c.q[::-1].copy()+np.asarray(.03,dtype=precision)
    wp.copy(c.x,wp.array(c.q,dtype=c.real,device=device));wp.copy(c.packed,wp.array(np.pad(c.q,((0,0),(0,3-dimension))),dtype=c.search.api.vec,device=device))
    c.geo.update_device(source);c.slots.update_device(c.x,c.r)
    c.adj.update(c.packed,c.r)
    with pytest.raises(ValueError):c.adj.check()  # stale search cannot serve moved geometry
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.rebuild_device();c.adj.update(c.packed,c.r)
    assert_pairs(c)
    assert pointers=={k:a.ptr for k,a in vars(c.search).items() if isinstance(a,wp.array)}
    assert c.adj.generation.numpy()[0]>before


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension',[2,3])
def test_large_support_multiple_images_and_capacity_recovery(device,precision,budget,dimension):
    c=setup_case(device,precision,dimension,[True]*dimension,n=3,e=1,bound=2.4)
    c.adj.update(c.packed,c.r);assert_pairs(c)
    assert c.adj.check()>3  # distinct images of one element are real interactions
    for options in (dict(cell_capacity=1,image_capacity=512),dict(cell_capacity=4096,image_capacity=1)):
        s=DeviceSearch(c.geo,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,periodic=c.slots.periodicT,device=device,**options)
        a=DeviceAdjacency(s,3,512);a.update(c.packed,c.r)
        with pytest.raises(OverflowError):a.check()
        assert a.live_count.numpy()[0]==0
    small=DeviceAdjacency(c.search,3,1);small.update(c.packed,c.r)
    with pytest.raises(OverflowError):small.check()
    assert small.live_count.numpy()[0]==0
    # A failed update can recover in the same buffers when the workload fits.
    c.r.fill_(.01);c.h[:]=.01;c.slots.update_device(c.x,c.r);small.update(c.packed,c.r);small.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_geometry_pose_and_material_dependency_recovery(device,precision,budget,monkeypatch):
    c=setup_case(device,precision,2,[False,False],n=3,e=1)
    opts=dict(precision=precision,device=device,search=c.search)
    ev=Evaluator(c.geo,[Request((0,0))],**opts);b=ev.prepare_device(c.packed,c.r,pair_capacity=3);b.launch()
    D=wp.array([[[[2.,0.],[0.,3.]]]],dtype=c.real,device=device);u=wp.zeros((1,3,2),dtype=c.real,device=device)
    material=ResistanceMaterial(c.geo,D,u).compile(**opts);mb=material.prepare_device(c.packed,c.r,pair_capacity=3)
    velocity=wp.ones((3,2),dtype=c.real,device=device);mass=wp.ones(3,dtype=c.real,device=device);mb.apply_device(velocity,mass)
    rotation=wp.array([[[0.,-1.],[1.,0.]]],dtype=c.real,device=device);translation=wp.array([[1.,.2]],dtype=c.real,device=device)
    reference=wp.array(c.vertices,dtype=c.real,device=device)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.geo.update_pose_device(reference,rotation,translation)
        b.launch();mb.apply_device(velocity,mass)
    assert np.isnan(b.numpy()).all() and np.isnan(mb.force.numpy()).all()
    c.vertices=c.vertices@np.array([[0.,1.],[-1.,0.]],dtype=precision)+np.array([1.,.2],dtype=precision)
    np.testing.assert_allclose(c.geo.elements.numpy(),c.vertices,atol=budget,rtol=0)
    c.search.rebuild_device();mb.update_device(c.packed,c.r);mb.apply_device(velocity,mass)
    assert np.isnan(mb.force.numpy()).all()  # search is current; coefficients are still old
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        material.update_device(D,u);mb.apply_device(velocity,mass)
    mb.check();assert np.isfinite(mb.force.numpy()).all()
    # A malformed rigid pose cannot quietly become an affine deformation.
    rotation.fill_(0.);c.geo.update_pose_device(reference,rotation,translation)
    with pytest.raises(ValueError):c.geo.check()
    rotation=wp.array([[[1.,0.],[0.,1.]]],dtype=c.real,device=device)
    c.geo.update_pose_device(reference,rotation,translation);c.geo.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension',[2,3])
def test_domain_rebuild_and_graph_replay(device,precision,budget,dimension,monkeypatch):
    c=setup_case(device,precision,dimension,[True]*dimension,n=19,e=2)
    c.adj.update(c.packed,c.r);assert_pairs(c)
    low=wp.full(dimension,-.2,dtype=c.real,device=device);high=wp.full(dimension,2.3,dtype=c.real,device=device)
    radius=wp.full(1,.45,dtype=c.real,device=device)
    def rebuild():
        c.slots.update_domain_device(low,high,c.slots.periodicT,radius)
        c.search.rebuild_device();c.adj.update(c.packed,c.r)
    rebuild()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True);rebuild()
    c.low[:]=-.2;c.high[:]=2.3;assert_pairs(c)
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:rebuild()
        low.fill_(-.4);high.fill_(2.7);wp.capture_launch(capture.graph)
        c.low[:]=-.4;c.high[:]=2.7;assert_pairs(c)
    # 3D preparation is not a backdoor to missing integration terms.
    if dimension==3:
        with monkeypatch.context() as patch:
            patch.setattr(wp.get_device(device).get_allocator(),'allocate',lambda *a,**k:pytest.fail('allocation before unsupported rejection'))
            with pytest.raises(NotImplementedError):Evaluator(c.geo,[Request((0,0,0))],precision=precision,device=device,search=c.search)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('n,e',[(0,2),(3,0),(0,0)])
def test_empty_periodic_preparation(device,precision,budget,dimension,n,e):
    c=setup_case(device,precision,dimension,[True]*dimension,n=n,e=e)
    c.adj.update(c.packed,c.r);assert_pairs(c)
    c.search.rebuild_device();c.adj.update(c.packed,c.r);assert_pairs(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension',[2,3])
def test_invalid_domain_geometry_and_missing_periodic_opt_in(device,precision,budget,dimension):
    c=setup_case(device,precision,dimension,[True]*dimension,n=3,e=1)
    # Omitting periodic search cannot silently drop images from a periodic grid.
    s=DeviceSearch(c.geo,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,cell_capacity=4096,device=device)
    with pytest.raises(ValueError):s.check()
    low=wp.zeros(dimension,dtype=c.real,device=device);high=wp.zeros(dimension,dtype=c.real,device=device)
    c.slots.update_domain_device(low,high,c.slots.periodicT,c.slots.radius)
    c.search.rebuild_device();c.adj.update(c.packed,c.r)
    with pytest.raises(ValueError):c.adj.check()
    wp.copy(high,wp.array(c.high,dtype=c.real,device=device));c.slots.update_domain_device(low,high,c.slots.periodicT,c.slots.radius)
    bad=wp.zeros(c.geo.elements.shape,dtype=c.real,device=device);c.geo.update_device(bad)
    c.search.rebuild_device();c.adj.update(c.packed,c.r)
    with pytest.raises(ValueError):c.adj.check()
    c.geo.update_device(wp.array(c.vertices,dtype=c.real,device=device));c.search.rebuild_device();c.adj.update(c.packed,c.r);assert_pairs(c)


@pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('dimension',[2,3])
def test_moving_pose_graph_invalidates_independent_consumer(precision,budget,dimension):
    c=setup_case('cuda:0',precision,dimension,[True]*dimension,n=19,e=2)
    c.adj.update(c.packed,c.r)
    reference=wp.array(c.vertices,dtype=c.real,device='cuda:0')
    rotation=wp.array(np.tile(np.eye(dimension),(2,1,1)),dtype=c.real,device='cuda:0')
    translation=wp.zeros((2,dimension),dtype=c.real,device='cuda:0')
    def move():c.geo.update_pose_device(reference,rotation,translation)
    def rebuild():c.search.rebuild_device();c.adj.update(c.packed,c.r)
    move();rebuild()
    with wp.ScopedCapture(device='cuda:0') as capture:move()
    with wp.ScopedCapture(device='cuda:0') as update:rebuild()
    translation.fill_(.27);wp.capture_launch(capture.graph)
    with pytest.raises(ValueError):c.adj.check()
    wp.capture_launch(update.graph);c.vertices+=np.asarray(.27,dtype=precision);assert_pairs(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_rotated_3d_surface_and_volume_bounds(device,precision,budget):
    for surface in (False,True):
        c=setup_case(device,precision,3,[True,False,True],surface=surface,n=19,e=2)
        rotation=np.tile(np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=precision),(2,1,1))
        translation=np.full((2,3),.21,dtype=precision)
        c.geo.update_pose_device(wp.array(c.vertices,dtype=c.real,device=device),wp.array(rotation,dtype=c.real,device=device),wp.array(translation,dtype=c.real,device=device))
        c.vertices=np.einsum('eij,evj->evi',rotation,c.vertices)+translation[:,None,:]
        c.search.rebuild_device();c.adj.update(c.packed,c.r);assert_pairs(c)
        np.testing.assert_allclose(c.geo.lower.numpy(),c.vertices.min(1),atol=budget,rtol=0)
        np.testing.assert_allclose(c.geo.upper.numpy(),c.vertices.max(1),atol=budget,rtol=0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_periodic_translation_reaches_analytic_density_and_gradient(device,precision,budget,monkeypatch):
    real=wp.float32 if precision=='float32' else wp.float64;vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=np.asarray([[[.02,.1],[.19,.1],[.02,.27]]],dtype=precision)
    q=np.asarray([[.96,.12]],dtype=precision);radius=np.asarray([.4],dtype=precision)
    domain=SimpleNamespace(dim=2,min=wp.zeros(2,dtype=real,device=device),max=wp.ones(2,dtype=real,device=device),periodic=wp.array([True,False],dtype=bool,device=device))
    slots=makeHashMapSlots(1,domain,wp.array(radius,dtype=real,device=device),device=device)
    grid=slots.update_device(wp.array(q,dtype=real,device=device),wp.array(radius,dtype=real,device=device))
    geo=Geometry(wp.array(vertices,dtype=real,device=device),2)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,periodic=slots.periodicT,image_capacity=8,cell_capacity=128,device=device)
    options=dict(precision=precision,device=device,search=search)
    owner=Evaluator(geo,[Request((0,0)),Request((0,0),(0,))],**options)
    x=wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device);h=wp.array(radius,dtype=real,device=device)
    b=owner.prepare_device(x,h,pair_capacity=8);b.launch();b.check()
    def integral(order):
        t,w=np.polynomial.legendre.leggauss(order);a,z=np.meshgrid((t+1)/2,(t+1)/2,indexing='ij');wa,wz=np.meshgrid(w/2,w/2,indexing='ij')
        tri=vertices[0].astype(np.float64)+[1.,0.];u=tri[1]-tri[0];v=tri[2]-tri[0]
        y=tri[0]+a[...,None]*u+((1-a)*z)[...,None]*v;delta=q.astype(np.float64)[0]-y
        r=np.linalg.norm(delta,axis=-1)/float(radius[0]);weight=abs(np.linalg.det(np.stack((u,v))))*(1-a)*wa*wz
        density=np.sum(weight*7/np.pi/float(radius[0])**2*(1-r)**4*(1+4*r))
        gradient=np.sum(weight*(-140/np.pi/float(radius[0])**4)*delta[...,0]*(1-r)**3)
        return np.asarray([density,gradient])
    expected=integral(64);np.testing.assert_allclose(expected,integral(40),atol=1e-12,rtol=1e-12)
    assert np.max(abs(b.numpy()[0]-expected)/(1+abs(expected)))<=budget
    D=wp.array([[[[2.,0.],[0.,3.]]]],dtype=real,device=device);u=wp.zeros((1,3,2),dtype=real,device=device)
    mb=ResistanceMaterial(geo,D,u).compile(**options).prepare_device(x,h,pair_capacity=8)
    ownership=wp.zeros(1,dtype=int,device=device)
    with monkeypatch.context() as patch:
        patch.setattr(wp.get_device(device).get_allocator(),'allocate',lambda *a,**k:pytest.fail('unsupported body loads allocated'))
        with pytest.raises(NotImplementedError,match='periodic body'):mb.prepare_body_loads(ownership,1)


@pytest.mark.parametrize('device',DEVICES)
def test_tensor_sizes_reject_without_readback(device,monkeypatch):
    torch=pytest.importorskip('torch');c=setup_case(device,'float32',3,[True]*3,n=3,e=1)
    size=torch.tensor(3,device=device)
    def reject(*a,**k):raise AssertionError('scalar extraction')
    with monkeypatch.context() as patch:
        for name in ('item','cpu','numpy','__index__','__int__','__bool__'):patch.setattr(torch.Tensor,name,reject)
        with pytest.raises(ValueError):c.search.workspace(size,10)
        with pytest.raises(ValueError):DeviceAdjacency(c.search,3,size)
        with pytest.raises(ValueError):makeHashMapSlots(size,c.domain,c.radius,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_affine_created_with_invalid_geometry_recovers(device,precision,budget):
    c=setup_case(device,precision,2,[False,False],n=3,e=1)
    c.geo.update_device(wp.zeros(c.geo.elements.shape,dtype=c.real,device=device));c.search.rebuild_device()
    D=wp.array([[[[2.,0.],[0.,3.]]]],dtype=c.real,device=device);u=wp.zeros((1,3,2),dtype=c.real,device=device)
    owner=AffineResistanceMaterial(c.geo,D,u).compile(precision=precision,device=device,search=c.search)
    b=owner.prepare_device(c.packed,c.r,pair_capacity=3)
    velocity=wp.ones((3,2),dtype=c.real,device=device);mass=wp.ones(3,dtype=c.real,device=device);gradient=wp.zeros((3,2,2),dtype=c.real,device=device)
    b.apply_device(velocity,mass,gradient);assert np.isnan(b.force.numpy()).all()
    c.geo.update_device(wp.array(c.vertices,dtype=c.real,device=device));c.search.rebuild_device();b.update_device(c.packed,c.r)
    owner.update_device(D,u);b.apply_device(velocity,mass,gradient);b.check()
    assert np.isfinite(b.force.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_control_only_updates_reuse_basis_and_geometry_updates_refresh_it(device,precision,budget):
    real=wp.float32 if precision=='float32' else wp.float64
    reference=wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device);geo=Geometry(reference,2)
    values=np.asarray([[[1.],[2.],[4.]]],dtype=precision);controls=wp.array(values,dtype=real,device=device)
    field=PolynomialField.from_controls(geo,controls,1,'bernstein');basis=field._device_plan.basis._device_plan
    initial=basis.gradients.numpy().copy();coefficients=basis.out.coefficients.numpy().copy()
    controls.fill_(2.);field.update_controls_device(controls)
    np.testing.assert_array_equal(basis.gradients.numpy(),initial);np.testing.assert_array_equal(basis.out.coefficients.numpy(),coefficients)
    rotation=wp.array([[[0.,-1.],[1.,0.]]],dtype=real,device=device);translation=wp.array([[.5,.25]],dtype=real,device=device)
    geo.update_pose_device(reference,rotation,translation);wp.copy(controls,wp.array(values,dtype=real,device=device));field.update_controls_device(controls)
    assert not np.array_equal(basis.gradients.numpy(),initial)
    y=np.asarray([-.6,.4])+[.5,.25];origin=geo.origins.numpy()[0,:2];delta=y-origin
    value=sum(field.coefficients.numpy()[0,k,0]*np.prod(delta**a) for k,a in enumerate(monomials(2,1)))
    assert abs(value-(.5*1+.2*2+.3*4))/(1+abs(value))<=budget
