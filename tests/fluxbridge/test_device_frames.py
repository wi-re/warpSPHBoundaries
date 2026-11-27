"""F2 body-local queries against a shared world particle hash; independent oracles."""
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.scene.scene import Pose
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,DeviceAdjacency,Evaluator,Request,PolynomialField,FieldEvaluator,ResistanceMaterial,AffineResistanceMaterial
from test_resident_search import DEVICES,TYPES,block


def setup(device,precision,d,periodic,n=97,e=3):
    rng=np.random.default_rng(407);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v=(rng.uniform(-.8,.8,(e,1,d))+np.vstack((np.zeros(d),np.eye(d)*.25))).astype(precision)
    local=rng.uniform(-1.2,1.2,(n,d))
    C=np.asarray([3.8,-3.8,.2][:d] if periodic else [.3,-.4,.2][:d],dtype=precision)
    R=np.eye(d,dtype=precision);R[:2,:2]=[[.8,-.6],[.6,.8]]
    if d==3:R=R@np.asarray([[.6,0.,.8],[0.,1.,0.],[-.8,0.,.6]],dtype=precision)
    world=(local@R.T+C).astype(precision)
    if periodic:world[::3]+=np.asarray(8.,dtype=precision)
    h=np.full(n,.35,dtype=precision);x=wp.array(world,dtype=real,device=device);hw=wp.array(h,dtype=real,device=device)
    domain=SimpleNamespace(dim=d,min=wp.full(d,-4.,dtype=real,device=device),max=wp.full(d,4.,dtype=real,device=device),periodic=wp.full(d,periodic,dtype=bool,device=device))
    slots=makeHashMapSlots(n,domain,wp.full(1,.35,dtype=real,device=device),device=device);grid=slots.update_device(x,hw)
    geo=Geometry(wp.array(v,dtype=real,device=device),d)
    center=wp.array(C,dtype=real,device=device);rotation=wp.array(R,dtype=real,device=device)
    if d==2:
        pose=Pose(wp.array(C,dtype=real,device=device),cs=(wp.full(1,.8,dtype=real,device=device),wp.full(1,.6,dtype=real,device=device)))
        pose_status=wp.zeros(1,dtype=int,device=device);pose.copy_frame_device(center,rotation,pose_status)
    options=dict(periodic=slots.periodicT,image_capacity=e*8) if periodic else {}
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=e*512,device=device,frame=(center,rotation),**options)
    queries=wp.empty(n,dtype=vec,device=device);status=wp.zeros(1,dtype=int,device=device)
    adj=DeviceAdjacency(search,n,max(1,n*e))
    return SimpleNamespace(**locals())


def expected_local(c):
    p=c.world.astype(float);center=c.C.astype(float)
    if c.periodic:
        p=-4+np.mod(p+4,8)
        delta=np.mod(p-center+4,8)-4
    else:delta=p-center
    return delta@c.R.astype(float)


def check(c):
    q=expected_local(c);lo=c.v.astype(float).min(1);hi=c.v.astype(float).max(1)
    delta=np.maximum(0,np.maximum(lo[None]-q[:,None],q[:,None]-hi[None]))/c.h[:,None,None]
    qi,ei=np.where(np.sum(delta**2,axis=2)<=1+64*np.finfo(c.precision).eps)
    count=c.adj.check();assert count==len(qi)
    np.testing.assert_array_equal(c.adj.query.numpy()[:count],qi)
    np.testing.assert_array_equal(c.adj.element.numpy()[:count],ei)
    np.testing.assert_array_equal(c.adj.shift.numpy()[:count],0)
    np.testing.assert_array_equal(c.adj.reverse.numpy()[:count],np.argsort(ei,kind='stable'))
    np.testing.assert_array_equal(c.adj.reverse_offsets.numpy(),np.r_[0,np.cumsum(np.bincount(ei,minlength=c.e))])
    np.testing.assert_allclose(c.queries.numpy()[:,:c.d],q,atol=2e-6 if c.precision=='float32' else 1e-14,rtol=0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('periodic',[False,True])
def test_body_frame_candidates_updates_and_static_geometry(device,precision,budget,d,periodic,monkeypatch):
    c=setup(device,precision,d,periodic)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw);check(c)
    arrays={k:(a.ptr,a.numpy().copy()) for k,a in vars(c.geo).items() if isinstance(a,wp.array)}
    basis=PolynomialField.basis(c.geo,1) if d==2 else None
    coeff=basis.coefficients.numpy().copy() if basis is not None else None
    # A body pose changes the query frame and world search tasks, not local geometry.
    c.C+=np.asarray(.17,dtype=precision);c.center.assign(c.C)
    c.R[:2,:2]=np.asarray([[0.,-1.],[1.,0.]],dtype=precision)
    if d==3:c.R=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=precision)
    c.rotation.assign(c.R)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.update_frame_device(c.center,c.rotation)
        c.adj.update(c.queries,c.hw) # Queries from the old pose cannot be consumed.
    with pytest.raises(ValueError):c.adj.check()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    check(c)
    for k,(ptr,value) in arrays.items():
        assert getattr(c.geo,k).ptr==ptr;np.testing.assert_array_equal(getattr(c.geo,k).numpy(),value)
    if basis is not None:np.testing.assert_array_equal(basis.coefficients.numpy(),coeff)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_pose_device_packing_and_vector_roundtrip(device,precision,budget,monkeypatch):
    c=setup(device,precision,2,False)
    values=wp.array([[.3,-.2],[.1,.4]],dtype=c.real,device=device);out=wp.empty_like(values);back=wp.empty_like(values)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.pose.copy_frame_device(c.center,c.rotation,c.pose_status)
        c.search.update_frame_device(c.center,c.rotation)
        c.search.vectors_to_local_device(values,out=out,status=c.status)
        c.search.vectors_to_world_device(out,out=back,status=c.status)
    assert c.status.numpy()[0]==0
    np.testing.assert_allclose(out.numpy(),values.numpy()@c.R,atol=budget,rtol=budget)
    np.testing.assert_allclose(back.numpy(),values.numpy(),atol=budget,rtol=budget)
    bad=wp.zeros((2,2),dtype=c.real,device=device);c.search.update_frame_device(c.center,bad)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status)
    assert c.status.numpy()[0]==4 and np.isnan(c.queries.numpy()).all()
    c.search.update_frame_device(c.center,c.rotation);c.search.local_queries_device(c.x,out=c.queries,status=c.status)
    assert c.status.numpy()[0]==0
    wrong=wp.empty((2,2),dtype=wp.float64 if precision=='float32' else wp.float32,device=device)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        with pytest.raises(ValueError):c.search.update_frame_device(c.center,wrong)
        with pytest.raises(ValueError):c.search.vectors_to_world_device(values,out=values,status=c.status)


@pytest.mark.skipif(not wp.is_cuda_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('d',[2,3])
def test_independent_frame_and_query_graphs(precision,budget,d):
    c=setup('cuda:0',precision,d,True)
    def motion():c.search.update_frame_device(c.center,c.rotation)
    def query():c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    motion();query();check(c)
    with wp.ScopedCapture(device='cuda:0') as pose_graph:motion()
    with wp.ScopedCapture(device='cuda:0') as query_graph:query()
    c.C+=np.asarray(.11,dtype=precision);c.center.assign(c.C)
    wp.capture_launch(pose_graph.graph)
    with pytest.raises(ValueError):c.adj.check()
    wp.capture_launch(query_graph.graph);check(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('periodic',[False,True])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_frame_density_fields_material_work_and_lifetimes(device,precision,budget,periodic,monkeypatch,precompute):
    c=setup(device,precision,2,periodic,n=1,e=1)
    c.v[:]=[[[0.,0.],[.25,0.],[0.,.25]]]
    c.geo.update_device(wp.array(c.v,dtype=c.real,device=device));c.search.rebuild_device()
    c.world[:]=np.asarray([[.08,.08]])@c.R.T+c.C
    c.x.assign(c.world);c.slots.update_device(c.x,c.hw)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status)
    options=dict(precision=precision,device=device,search=c.search)
    controls=np.asarray([[.1,-.2],[.3,.1],[-.1,.2]],dtype=precision)
    D=np.asarray([[2.,.25],[.25,1.]],dtype=precision)
    us=wp.array(controls[None],dtype=c.real,device=device);Dw=wp.array(D[None,None],dtype=c.real,device=device)
    field=PolynomialField.from_controls(c.geo,us,1,'lagrange')
    fb=FieldEvaluator(field,**options).prepare_device(c.queries,c.hw,pair_capacity=1)
    density=Evaluator(c.geo,[Request((0,0)),Request((0,0),(0,)),Request((0,0),(1,))],**options).prepare_device(c.queries,c.hw,pair_capacity=1)
    uworld=wp.array([[.3,-.2]],dtype=c.real,device=device);u=wp.empty_like(uworld);fw=wp.empty_like(u)
    L=np.asarray([[.1,.2],[-.1,.3]],dtype=precision);Lw=wp.array(L[None],dtype=c.real,device=device);mass=wp.full(1,.7,dtype=c.real,device=device)
    owners=[model(c.geo,Dw,us,precompute=precompute).compile(**options) for model in (ResistanceMaterial,AffineResistanceMaterial)]
    batches=[m.prepare_device(c.queries,c.hw,pair_capacity=1) for m in owners]
    ownership=wp.zeros(1,dtype=int,device=device)
    body_loads=[mb.prepare_body_loads(ownership,1) for mb in batches]
    centers=wp.array(c.C[None],dtype=c.real,device=device)
    saved_controls=[m.material.controls.numpy().copy() for m in owners]
    basis_generation=c.geo.generation.numpy().copy()

    def reference(order,affine):
        nodes,w=np.polynomial.legendre.leggauss(order)
        a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij');wa,wb=np.meshgrid(w/2,w/2,indexing='ij')
        # Split at the query so each radial integrand is smooth on a sector.
        # This quadrature is an independent test oracle, never runtime code.
        q=expected_local(c)[0];v=c.v[0].astype(float)
        sectors=np.asarray([[q,v[i],v[(i+1)%3]] for i in range(3)])
        bary=np.stack((1-a,a*(1-b),a*b),-1).reshape(-1,3)
        y=np.einsum('na,sad->snd',bary,sectors).reshape(-1,2);r=y-q
        uv=np.linalg.solve((v[1:]-v[0]).T,(y-v[0]).T).T
        N=np.column_stack((1-uv.sum(1),uv))
        h=float(c.h[0]);distance=np.linalg.norm(r,axis=1)/h
        determinants=abs(np.linalg.det(sectors[:,1:]-sectors[:,0,None]))
        weight=(determinants[:,None]*(wa*wb*a).ravel()[None]).ravel()
        W=7/np.pi/h**2*(1-distance)**4*(1+4*distance)
        local_u=uworld.numpy()[0].astype(float)@c.R.astype(float)
        slip=local_u+r@(L.astype(float) if affine else np.zeros((2,2))).T-N@controls.astype(float)
        drag=slip@D.astype(float).T;m=float(np.asarray(.7,dtype=precision))
        force=-m*np.einsum('n,ni->i',weight*W,drag)
        gradient=-m*np.einsum('n,ni,nj->ij',weight*W,drag,r)
        reaction=m*np.einsum('n,na,ni->ai',weight*W,N,drag)
        power=m*np.einsum('n,ni,ni->',weight*W,slip,drag)
        density=np.sum(weight*W)
        G=np.einsum('n,ni->i',weight*140/np.pi/h**4*(1-distance)**3,r)
        return [force,gradient,reaction,power,np.r_[density,G],(weight*W)@(N@controls.astype(float))]

    for step in range(2):
        if step:
            c.C+=np.asarray(.015,dtype=precision);c.center.assign(c.C)
            c.search.update_frame_device(c.center,c.rotation)
            centers.assign(c.C[None])
            batches[0].apply_device(u,mass)
            assert np.isnan(batches[0].force.numpy()).all()
            c.search.local_queries_device(c.x,out=c.queries,status=c.status)
            for batch in [density,fb,*batches]:batch.update_device(c.queries,c.hw)
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),allocations=True)
            c.search.vectors_to_local_device(uworld,out=u,status=c.status)
            density.launch();fb.launch()
            batches[0].apply_device(u,mass);batches[1].apply_device(u,mass,Lw)
            for loads in body_loads:loads.apply_device(centers)
        density.check();fb.check()
        for affine,mb in enumerate(batches):
            mb.check();target=reference(48,affine);coarse=reference(32,affine)
            for a,z in zip(target,coarse):np.testing.assert_allclose(a,z,atol=1e-12,rtol=1e-12)
            actual=[mb.force.numpy()[0],mb.gradient_load.numpy()[0] if affine else target[1],mb.reaction.numpy()[0],mb.dissipation.numpy()[0],density.numpy()[0],fb.numpy()[0]]
            for a,z in zip(actual,target):assert np.max(abs(a-z)/(1+abs(z)))<=budget
            np.testing.assert_allclose(actual[0]+actual[2].sum(0),0,atol=budget)
            work=actual[0]@u.numpy()[0]+np.sum(actual[2]*controls)+(np.sum(actual[1]*L) if affine else 0)
            np.testing.assert_allclose(work,-actual[3],atol=budget,rtol=budget)
            c.search.vectors_to_world_device(mb.force,out=fw,status=c.status)
            np.testing.assert_allclose(fw.numpy()[0],target[0]@c.R.astype(float).T,atol=budget,rtol=budget)
            loads=body_loads[affine];loads.check()
            reaction_world=target[2]@c.R.astype(float).T
            expected_force=reaction_world.sum(0)
            node_offsets=c.v[0].astype(float)@c.R.astype(float).T
            expected_torque=np.sum(node_offsets[:,0]*reaction_world[:,1]-node_offsets[:,1]*reaction_world[:,0])
            np.testing.assert_allclose(loads.force.numpy()[0],expected_force,atol=budget,rtol=budget)
            np.testing.assert_allclose(loads.torque.numpy()[0],expected_torque,atol=budget,rtol=budget)
        np.testing.assert_array_equal(c.geo.generation.numpy(),basis_generation)
        for m,values in zip(owners,saved_controls):np.testing.assert_array_equal(m.material.controls.numpy(),values)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('n,e',[(0,2),(3,0),(0,0)])
def test_empty_frames_guards_and_recovery(device,precision,budget,n,e):
    c=setup(device,precision,2,True,n=n,e=e)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw);check(c)
    bad=wp.full(2,float('nan'),dtype=c.real,device=device)
    c.search.update_frame_device(bad,c.rotation)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    assert c.status.numpy()[0]==4 and c.adj.live_count.numpy()[0]==0
    with pytest.raises(ValueError):c.adj.check()
    c.search.update_frame_device(c.center,c.rotation)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw);check(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_shared_world_hash_independent_body_frames(device,precision,budget,monkeypatch):
    c=setup(device,precision,2,True)
    center=wp.array(c.C+np.asarray(.4,dtype=precision),dtype=c.real,device=device)
    second=DeviceSearch(c.geo,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,cell_capacity=c.e*512,
                        device=device,frame=(center,c.rotation),periodic=c.slots.periodicT,image_capacity=c.e*8)
    queries=wp.empty_like(c.queries);status=wp.zeros(1,dtype=int,device=device);adj=DeviceAdjacency(second,c.n,c.n*c.e)
    c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    second.local_queries_device(c.x,out=queries,status=status);adj.update(queries,c.hw)
    other=SimpleNamespace(**vars(c));other.C=center.numpy();other.search=second;other.queries=queries;other.adj=adj
    check(c);check(other)
    saved=(adj.query.numpy().copy(),adj.element.numpy().copy(),adj.live_count.numpy().copy())
    c.center.assign(c.C+np.asarray(.1,dtype=precision))
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.update_frame_device(c.center,c.rotation)
    with pytest.raises(ValueError):c.adj.check()
    check(other)
    for a,value in zip((adj.query,adj.element,adj.live_count),saved):np.testing.assert_array_equal(a.numpy(),value)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_existing_torch_pose_zero_copy_metadata_only(device,precision,budget,monkeypatch):
    torch=pytest.importorskip('torch');c=setup(device,precision,2,False)
    dtype=getattr(torch,precision)
    pose=Pose(torch.tensor(c.C,dtype=dtype,device=device),cs=(torch.tensor(.8,dtype=dtype,device=device),torch.tensor(.6,dtype=dtype,device=device)))
    # Warm the zero-copy view and kernel before blocking all numerical helpers.
    pose.copy_frame_device(c.center,c.rotation,c.pose_status)
    def reject(*a,**kw):raise AssertionError('Torch numerical operation/readback/conversion')
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        for name in ('item','cpu','numpy','to','double','float','__float__','__bool__'):
            patch.setattr(torch.Tensor,name,reject)
        for name in ('sin','cos','stack','cat','matmul','promote_types'):patch.setattr(torch,name,reject)
        pose.copy_frame_device(c.center,c.rotation,c.pose_status)
        c.search.update_frame_device(c.center,c.rotation)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    check(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_frame_metadata_and_retained_aliases_reject_before_work(device,precision,budget,monkeypatch):
    c=setup(device,precision,2,False,n=3,e=3)
    wrong=wp.empty((2,2),dtype=wp.float64 if precision=='float32' else wp.float32,device=device)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        with pytest.raises(ValueError):
            DeviceSearch(c.geo,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,
                         cell_capacity=4096,device=device,frame=(c.center,wrong))
        # Neither local geometry bounds nor borrowed producer storage is output.
        with pytest.raises(ValueError):c.search.local_queries_device(c.x,out=c.geo.lower,status=c.status)
        with pytest.raises(ValueError):c.search.vectors_to_local_device(c.x,out=c.search.sorted_positions,status=c.status)
        with pytest.raises(ValueError):c.search.local_queries_device(c.x,out=c.queries,status=c.search.status)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('d',[2,3])
def test_framed_construction_and_preparation_block_host_execution(device,precision,budget,d,monkeypatch):
    c=setup(device,precision,d,True,n=19,e=2)
    # Geometry/hash inputs and compilation are warm; all actual framed search
    # construction/preparation runs with host numerics/readback/sync blocked.
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device))
        c.search=DeviceSearch(c.geo,particle_grid=c.grid,cell_width=c.slots.hCell,support_bound=c.slots.radius,
                             cell_capacity=c.e*512,device=device,frame=(c.center,c.rotation),
                             periodic=c.slots.periodicT,image_capacity=c.e*8)
        c.adj=DeviceAdjacency(c.search,c.n,c.n*c.e)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status);c.adj.update(c.queries,c.hw)
    check(c)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('d',[2,3])
def test_tensor_frame_conversion_and_conjugate_work(device,precision,budget,d,monkeypatch):
    c=setup(device,precision,d,False)
    rng=np.random.default_rng(104);values=rng.normal(size=(19,d,d)).astype(precision)
    gradients=rng.normal(size=(19,d,d)).astype(precision)
    source=wp.array(values,dtype=c.real,device=device);gradient=wp.array(gradients,dtype=c.real,device=device)
    local=wp.empty_like(source);world=wp.empty_like(source);local_gradient=wp.empty_like(gradient)
    c.search.tensors_to_local_device(source,out=local,status=c.status)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.tensors_to_local_device(source,out=local,status=c.status)
        c.search.tensors_to_world_device(local,out=world,status=c.status)
        c.search.tensors_to_local_device(gradient,out=local_gradient,status=c.status)
        with pytest.raises(ValueError):c.search.tensors_to_world_device(source,out=source,status=c.status)
    assert c.status.numpy()[0]==0
    expected=np.einsum('ai,nab,bj->nij',c.R.astype(float),values.astype(float),c.R.astype(float))
    np.testing.assert_allclose(local.numpy(),expected,atol=budget,rtol=budget)
    np.testing.assert_allclose(world.numpy(),values,atol=budget,rtol=budget)
    np.testing.assert_allclose(np.sum(local.numpy()*local_gradient.numpy(),axis=(1,2)),np.sum(values*gradients,axis=(1,2)),atol=budget,rtol=budget)
    # Packed material integrals expose strided matrix views. Read directly from
    # that layout rather than manufacturing a contiguous device input copy.
    packed=wp.array(np.pad(values.reshape(19,-1),((0,0),(0,3))),dtype=c.real,device=device)
    size=wp.types.type_size_in_bytes(c.real)
    view=wp.array(ptr=packed.ptr,shape=values.shape,strides=(packed.strides[0],d*size,size),dtype=c.real,device=device,copy=False)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),allocations=True)
        c.search.tensors_to_local_device(view,out=local,status=c.status)
    np.testing.assert_allclose(local.numpy(),expected,atol=budget,rtol=budget)
    # A changed pose changes tensor components, with the same caller-owned output.
    c.R=np.eye(d,dtype=precision);c.rotation.assign(c.R);c.search.update_frame_device(c.center,c.rotation)
    c.search.tensors_to_local_device(source,out=local,status=c.status)
    np.testing.assert_array_equal(local.numpy(),values)
    source.fill_(wp.nan);c.search.tensors_to_local_device(source,out=local,status=c.status)
    assert c.status.numpy()[0]==4 and np.isnan(local.numpy()).all()
    source.assign(values);c.search.tensors_to_local_device(source,out=local,status=c.status)
    assert c.status.numpy()[0]==0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_spanning_3d_frames_keep_individual_periodic_images(device,precision,budget,monkeypatch):
    from itertools import product
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    anchors=np.asarray([[x,0.,z] for x,z in product([-3.9,3.65],repeat=2)],dtype=precision)
    vertices=(anchors[:,None]+np.vstack((np.zeros(3),np.eye(3)*.25))).astype(precision)
    C=np.asarray([.2,-.1,.3],dtype=precision)
    R=np.asarray([[.8,0.,-.6],[0.,1.,0.],[.6,0.,.8]],dtype=precision)
    q=np.vstack(((anchors+.05)@R.T+C,[[x,.05,z] for x,z in product([-3.95,3.95],repeat=2)])).astype(precision)
    h=np.full(len(q),.35,dtype=precision);x=wp.array(q,dtype=real,device=device);hw=wp.array(h,dtype=real,device=device)
    flags=np.asarray([True,False,True]);domain=SimpleNamespace(dim=3,min=wp.full(3,-4.,dtype=real,device=device),
        max=wp.full(3,4.,dtype=real,device=device),periodic=wp.array(flags,dtype=bool,device=device))
    slots=makeHashMapSlots(len(q),domain,wp.full(1,.35,dtype=real,device=device),device=device);grid=slots.update_device(x,hw)
    geo=Geometry(wp.array(vertices,dtype=real,device=device),3)
    search=DeviceSearch(geo,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=len(vertices)*1024,
        device=device,frame=(wp.array(C,dtype=real,device=device),wp.array(R,dtype=real,device=device)),
        periodic=slots.periodicT,image_capacity=len(vertices)*9)
    local=wp.empty(len(q),dtype=vec,device=device);status=wp.empty(1,dtype=int,device=device)
    adj=DeviceAdjacency(search,len(q),len(q)*len(vertices)*9)
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        search.local_queries_device(x,out=local,status=status);adj.update(local,hw)
    count=adj.check()
    world=q.astype(float).copy();world[:,flags]=-4+np.mod(world[:,flags]+4,8)
    delta=world-C.astype(float);folded=delta.copy();folded[:,flags]=np.mod(delta[:,flags]+4,8)-4
    winding=delta-folded;points=folded@R.astype(float)
    lo=vertices.astype(float).min(1);hi=vertices.astype(float).max(1);expected=[]
    for qi,e,(sx,sz) in product(range(len(q)),range(len(vertices)),product([-8.,0.,8.],repeat=2)):
        shift=(np.asarray([sx,0.,sz])-winding[qi])@R.astype(float)
        r=points[qi]-shift;d=np.maximum(0,np.maximum(lo[e]-r,r-hi[e]))/h[qi]
        if d@d<=1+64*np.finfo(precision).eps:expected.append((qi,e,*shift))
    expected=np.asarray(sorted(expected)).reshape(-1,5)
    actual=np.column_stack((adj.query.numpy()[:count],adj.element.numpy()[:count],adj.shift.numpy()[:count]))
    np.testing.assert_allclose(actual,expected,atol=2e-6 if precision=='float32' else 1e-14,rtol=0)
    assert np.any(abs(actual[:,2:])>0)
