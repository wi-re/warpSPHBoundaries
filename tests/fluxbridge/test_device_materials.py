"""F3 independent barycentric/area oracles and blocked whole-path execution."""
from importlib import import_module
from math import factorial
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,ResistanceMaterial,AffineResistanceMaterial,monomials
from test_resident_search import DEVICES,TYPES,search_for,block,BlockNumerics


def lattice(p):
    return [(i,j,p-i-j) for i in range(p,-1,-1) for j in range(p-i,-1,-1)]


def basis_values(bary,p,kind):
    values=[]
    for b in lattice(p):
        value=np.ones(bary.shape[:-1])*(factorial(p) if kind=='bernstein' else 1)
        for j,bi in enumerate(b):
            for k in range(bi):value*=((bary[...,j] if kind=='bernstein' else p*bary[...,j]-k)/(k+1))
        values.append(value)
    return np.stack(values,axis=-1)


def evaluate(field,points,vertices):
    coordinates=getattr(field,'coordinates','physical')
    if coordinates in ('barycentric','bernstein'):
        # Independent geometric map; never use the production inverse/basis.
        matrix=np.swapaxes(vertices[:,1:].astype(float)-vertices[:,:1].astype(float),1,2)
        local=np.linalg.solve(matrix[:,None],(points-vertices[:,:1].astype(float))[...,None])[...,0]
        bary=np.concatenate((1-local.sum(-1,keepdims=True),local),axis=-1)
        powers=np.stack([np.prod(bary**np.array(alpha),axis=-1) for alpha in lattice(field.degree)],axis=-1)
        if coordinates=='bernstein':powers*=np.array([factorial(field.degree)/np.prod([factorial(i) for i in alpha]) for alpha in lattice(field.degree)])
        return np.einsum('ena,eac->enc',powers,field.coefficients.numpy()).reshape(points.shape[:-1]+field.shape)
    else:local=points-field.origins.numpy()[:,None,:2]
    powers=np.stack([local[...,0]**a*local[...,1]**b for a,b in monomials(2,field.degree)],axis=-1)
    return np.einsum('ena,eac->enc',powers,field.coefficients.numpy()).reshape(points.shape[:-1]+field.shape)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kind',['lagrange','bernstein'])
@pytest.mark.parametrize('degree',range(4))
def test_basis_and_controls_against_barycentric_oracle(device,precision,budget,kind,degree):
    rng=np.random.default_rng(119);real=getattr(wp,precision)
    v=np.array([[[.25,-.5],[2.25,.25],[.5,1.5]],[[3.,1.],[2.5,2.5],[4.5,1.5]]],dtype=precision)
    controls=rng.normal(size=(2,len(lattice(degree)),2,2)).astype(precision)
    bary=rng.dirichlet([1,1,1],80);points=np.einsum('nj,ejd->end',bary,v)
    g=Geometry(wp.array(v,dtype=real,device=device),2)
    basis=PolynomialField.basis(g,degree,kind)
    field=PolynomialField.from_controls(g,wp.array(controls,dtype=real,device=device),degree,kind)
    expected=basis_values(bary,degree,kind)
    np.testing.assert_allclose(evaluate(basis,points,v),np.broadcast_to(expected,(2,)+expected.shape),atol=budget,rtol=budget)
    np.testing.assert_allclose(evaluate(field,points,v),np.einsum('nb,ebij->enij',expected,controls),atol=budget,rtol=budget)
    assert field.status.numpy()[0]==0


def inputs(device,precision,degree,rd=3,elements=2):
    rng=np.random.default_rng(22);real=getattr(wp,precision)
    v=np.array([[[0.,0.],[2.,0.],[0.,2.]],[[4.,0.],[4.,2.],[6.,0.]]],dtype=precision)[:elements]
    A=rng.normal(size=(elements,len(lattice(rd)),2,2))*.2
    D=(A@A.swapaxes(-1,-2)+np.eye(2)*.5).astype(precision)
    u=(rng.normal(size=(elements,len(lattice(degree)),2))*.2).astype(precision)
    return v,D,u,wp.array(v,dtype=real,device=device),wp.array(D,dtype=real,device=device),wp.array(u,dtype=real,device=device)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',range(4))
@pytest.mark.parametrize('rd',range(4))
@pytest.mark.parametrize('shape',['axis','rotated','small'])
def test_all_material_products_to_degree_nine(device,precision,budget,degree,rd,shape):
    v,D,u,vw,Dw,uw=inputs(device,precision,degree,rd=rd)
    if shape=='rotated':v=(v@np.array([[.8,-.6],[.6,.8]],dtype=precision)).astype(precision)
    if shape=='small':v=(v*np.array(.03/2,dtype=precision)).astype(precision)
    vw=wp.array(v,dtype=getattr(wp,precision),device=device)
    g=Geometry(vw,2);model=ResistanceMaterial if degree==0 else AffineResistanceMaterial
    m=model(g,Dw,uw,resistance_degree=rd,velocity_degree=degree,precompute=True)
    m.prepare_fields_device()
    rng=np.random.default_rng(40);bary=np.vstack((rng.dirichlet([1,1,1],80),np.array(lattice(3))/3));points=np.einsum('nj,ejd->end',bary,v)
    Dp=np.einsum('nb,ebij->enij',basis_values(bary,rd,'bernstein'),D)
    N=basis_values(bary,degree,'lagrange');us=np.einsum('nb,ebj->enj',N,u);Du=np.einsum('enij,enj->eni',Dp,us)
    ND=N[None,:,:,None,None]*Dp[:,:,None,:,:];NDu=N[None,:,:,None]*Du[:,:,None,:]
    energy=np.einsum('eni,eni->en',us,Du)[...,None]
    pieces=[Dp,Du,ND,NDu,energy]
    if degree:
        z=points-m.field.origins.numpy()[:,None,:2];ZD=Dp[...,None]*z[:,:,None,None,:]
        pieces.extend([ZD,ZD[...,None]*z[:,:,None,None,None,:],Du[...,None]*z[:,:,None,:],N[None,:,:,None,None,None]*ZD[:,:,None]])
    expected=np.concatenate([p.reshape(2,len(bary),-1) for p in pieces],axis=-1)
    actual=evaluate(m.field,points,v)
    errors=abs(actual-expected)/(1+abs(expected))
    assert np.max(errors)<=budget,(shape,rd,degree,np.unravel_index(errors.argmax(),errors.shape),errors.max())
    assert m.field.degree==max(rd+2*degree,rd+2 if degree else rd)
    assert m.field.status.numpy()[0]==0


def area_reference(v,D,controls,degree,q,u,L,mass,order):
    """Direct Bernstein/Lagrange values, independent of physical coefficients."""
    nodes,w=np.polynomial.legendre.leggauss(order);a,b=np.meshgrid((nodes+1)/2,(nodes+1)/2,indexing='ij')
    wa,wb=np.meshgrid(w/2,w/2,indexing='ij');bary=np.stack(((1-a)*(1-b),a,(1-a)*b),axis=-1).reshape(-1,3)
    x=bary@v;r=x-q;radius=np.linalg.norm(r,axis=-1)
    W=7/np.pi*np.maximum(1-radius,0)**4*(1+4*radius)
    weights=(wa*wb*(1-a)*abs(np.linalg.det((v[1:]-v[0]).T))).ravel()*W
    Dp=np.einsum('nb,bij->nij',basis_values(bary,3,'bernstein'),D)
    N=basis_values(bary,degree,'lagrange');us=N@controls;relative=u+r@L.T-us;f=np.einsum('nij,nj->ni',Dp,relative)
    return [-mass*np.einsum('n,ni->i',weights,f),mass*np.einsum('n,na,ni->ai',weights,N,f),
            np.array(mass*np.einsum('n,ni,ni->',weights,relative,f)),-mass*np.einsum('n,ni,nj->ij',weights,f,r)]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree,affine',[(p,False) for p in range(4)]+[(p,True) for p in range(1,4)])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_whole_material_action_update_guards_and_work(device,precision,budget,degree,affine,monkeypatch,precompute):
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,vw,Dw,sw=inputs(device,precision,degree,elements=1)
    q=np.array([.2,.2],dtype=precision);u=np.array([.3,-.2],dtype=precision);L=np.array([[.1,.2],[-.1,.3]],dtype=precision) if affine else np.zeros((2,2),dtype=precision)
    qw=wp.array([[*q,0.]],dtype=vec,device=device);h=wp.ones(1,dtype=real,device=device)
    uw=wp.array([u],dtype=real,device=device);lw=wp.array([L],dtype=real,device=device);mw=wp.full(1,.7,dtype=real,device=device)
    model=AffineResistanceMaterial if affine else ResistanceMaterial
    def construct(grid=None):
        g=Geometry(vw,2);search,grid=search_for(g,[q],[1.],grid=grid)
        material=model(g,Dw,sw,resistance_degree=3,velocity_degree=degree,precompute=precompute)
        owner=material.compile(precision=precision,device=device,search=search)
        batch=owner.prepare_device(qw,h,pair_capacity=1)
        return material,owner,batch,grid
    m,o,b,grid=construct()
    def apply(batch):return batch.apply_device(uw,mw,lw) if affine else batch.apply_device(uw,mw)
    apply(b)
    # Construct and execute with every runtime NumPy alias/readback blocked.
    with monkeypatch.context() as patch:
        block(patch,device)
        m,o,b,_=construct(grid);apply(b)
    expected=area_reference(v[0],D[0],us[0],degree,q,u,L,.7,360)
    refined=area_reference(v[0],D[0],us[0],degree,q,u,L,.7,512)
    for a,z in zip(expected,refined):np.testing.assert_allclose(a,z,atol=1e-11,rtol=1e-11)
    observed=[b.force.numpy()[0],b.reaction.numpy()[0],b.power.numpy()[0]]
    if affine:observed.append(b.gradient_load.numpy()[0])
    for a,z in zip(observed,expected):assert np.max(abs(a-z)/(1+abs(z)))<=budget
    np.testing.assert_allclose(b.dissipation.numpy()[0],expected[2],atol=budget,rtol=budget)
    np.testing.assert_allclose(observed[0]+observed[1].sum(0),0,atol=budget)
    work=observed[0]@u+np.sum(observed[1]*us[0])+(np.sum(observed[3]*L) if affine else 0)
    np.testing.assert_allclose(work,-observed[2],atol=budget,rtol=budget)
    pointers=[x.ptr for x in (o.material.resistance_controls,o.material.controls,b.force,b.reaction,b.power,b.dissipation,b.batch.work)]
    changed=wp.array(us*.5,dtype=real,device=device)
    def update():o.update_device(Dw,changed);apply(b)
    with monkeypatch.context() as patch:block(patch,device,True);update()
    assert pointers==[x.ptr for x in (o.material.resistance_controls,o.material.controls,b.force,b.reaction,b.power,b.dissipation,b.batch.work)]
    # Updates affect the compiled snapshot, not the source material or inputs.
    np.testing.assert_array_equal(m.controls.numpy(),us);np.testing.assert_array_equal(sw.numpy(),us)
    updated=area_reference(v[0],D[0],us[0]*.5,degree,q,u,L,.7,360)
    for a,z in zip([b.force.numpy()[0],b.reaction.numpy()[0],b.power.numpy()[0]]+([b.gradient_load.numpy()[0]] if affine else []),updated):
        assert np.max(abs(a-z)/(1+abs(z)))<=budget
    np.testing.assert_allclose(b.dissipation.numpy()[0],updated[2],atol=budget,rtol=budget)
    # Rejected PSD/finite controls gate every output, including empty query rows.
    for bad in (np.array([[-1.,0.],[0.,1.]]),np.array([[1.,.2],[0.,1.]]),np.array([[1.,0.],[0.,np.nan]])):
        invalid=wp.array(np.broadcast_to(bad,D.shape).copy(),dtype=real,device=device)
        o.update_device(invalid,changed);apply(b)
        with pytest.raises(ValueError):b.check()
        for output in (b.force,b.reaction,b.power,b.dissipation):assert np.isnan(output.numpy()).all()
        o.update_device(Dw,changed);apply(b);b.check()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:update()
        changed.zero_();wp.capture_launch(capture.graph);b.check()
        reference=area_reference(v[0],D[0],us[0]*0,degree,q,u,L,.7,360)
        np.testing.assert_allclose(b.force.numpy()[0],reference[0],atol=budget,rtol=budget)
        np.testing.assert_allclose(b.dissipation.numpy()[0],reference[2],atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_product_channels_and_wrong_type_before_mutation(device,precision,budget):
    real=getattr(wp,precision);v,D,us,vw,Dw,sw=inputs(device,precision,1,rd=0)
    g=Geometry(vw,2);m=ResistanceMaterial(g,Dw,sw)
    a=PolynomialField.constant(g,wp.array([[2.,3.],[4.,5.]],dtype=real,device=device))
    scalar=PolynomialField.constant(g,wp.array([2.,3.],dtype=real,device=device))
    np.testing.assert_array_equal(a.product(scalar).coefficients.numpy()[:,0],[[4.,6.],[12.,15.]])
    np.testing.assert_array_equal(a.product(a,'dot').coefficients.numpy()[:,0,0],[13.,41.])
    before=m.controls.numpy().copy();wrong=wp.zeros(sw.shape,dtype=wp.float64 if real==wp.float32 else wp.float32,device=device)
    with pytest.raises(ValueError):m.update_device(Dw,wrong)
    np.testing.assert_array_equal(m.controls.numpy(),before)
    with pytest.raises(ValueError):a.product(a,lambda x,y:x*y)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_psd_dynamic_range_and_empty_rows(device,precision,budget):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    search,_=search_for(g,[[9.,9.]],[1.])
    # Scaled determinant products would both underflow to zero in FP32.
    D=wp.array([[[[1.e30,2.],[2.,1.e-30]]]],dtype=real,device=device)
    controls=wp.zeros((1,3,2),dtype=real,device=device)
    o=AffineResistanceMaterial(g,D,controls).compile(precision=precision,device=device,search=search)
    b=o.prepare_device(wp.array([[9.,9.,0.]],dtype=vec,device=device),wp.ones(1,dtype=real,device=device),pair_capacity=1)
    u=wp.zeros((1,2),dtype=real,device=device);mass=wp.ones(1,dtype=real,device=device);L=wp.zeros((1,2,2),dtype=real,device=device)
    b.apply_device(u,mass,L)
    with pytest.raises(ValueError):b.check()
    for out in (b.force,b.reaction,b.power,b.gradient_load,b.rhs):assert np.isnan(out.numpy()).all()
    valid=wp.array([[[[1.e30,.5],[.5,1.e-30]]]],dtype=real,device=device)
    o.update_device(valid,controls);b.apply_device(u,mass,L);b.check()
    for out in (b.force,b.reaction,b.power,b.gradient_load,b.rhs):np.testing.assert_array_equal(out.numpy(),0.)
    # Square-root multiplication rounded this exact rank-one control below
    # its off-diagonal in FP32; semidefinite resistance must remain admissible.
    for matrix in ([[2.,4.],[4.,8.]],[[1.,1.],[1.,1.]],[[0.,0.],[0.,1.]]):
        rank_one=wp.array([[matrix]],dtype=real,device=device)
        o.update_device(rank_one,controls);b.apply_device(u,mass,L);b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_core_producer_and_material_complete_path(device,precision,budget,monkeypatch):
    core=pytest.importorskip('warpSPHCore.radiusSearch.compactHash.slots')
    from types import SimpleNamespace
    from warpSPHBoundaries.fluxbridge import DeviceSearch
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    v,D,us,vw,Dw,sw=inputs(device,precision,3,elements=1)
    domain=SimpleNamespace(dim=2,min=wp.array([-2.,-2.],dtype=real,device=device),max=wp.array([10.,10.],dtype=real,device=device),periodic=wp.zeros(2,dtype=bool,device=device))
    q2=wp.array([[.2,.2]],dtype=real,device=device);q3=wp.array([[.2,.2,0.]],dtype=vec,device=device);h=wp.ones(1,dtype=real,device=device)
    u=wp.zeros((1,2),dtype=real,device=device);L=wp.zeros((1,2,2),dtype=real,device=device);mass=wp.ones(1,dtype=real,device=device)
    def construct():
        slots=core.makeHashMapSlots(1,domain,h,device=device);grid=slots.update_device(q2,h)
        g=Geometry(vw,2);search=DeviceSearch(g,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,cell_capacity=100,device=device)
        o=AffineResistanceMaterial(g,Dw,sw,resistance_degree=3,velocity_degree=3).compile(precision=precision,device=device,search=search)
        return slots,o,o.prepare_device(q3,h,pair_capacity=1)
    s,o,b=construct();b.apply_device(u,mass,L)
    with monkeypatch.context() as patch:
        block(patch,device);patch.setattr(core,'np',BlockNumerics());s,o,b=construct();b.apply_device(u,mass,L)
    expected=b.force.numpy().copy();changed=wp.zeros_like(sw)
    def complete():s.update_device(q2,h);o.update_device(Dw,changed);b.update_device(q3,h);b.apply_device(u,mass,L)
    with monkeypatch.context() as patch:block(patch,device,True);patch.setattr(core,'np',BlockNumerics());complete()
    b.check();s.check();np.testing.assert_array_equal(b.force.numpy(),0.)
    assert np.max(abs(expected))>0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_affine_material_length_units(device,precision,budget,precompute):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    D=wp.array([[[[1.,.1],[.1,2.]]]],dtype=real,device=device)
    controls=wp.array([[[.1,.2],[.3,-.1],[-.2,.1]]],dtype=real,device=device)
    u=wp.array([[.3,-.2]],dtype=real,device=device);mass=wp.full(1,.7,dtype=real,device=device)
    observed=[]
    for scale in (1.,.25,4.):
        v=np.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=precision)*scale
        q=np.array([[.25,.25]],dtype=precision)*scale
        g=Geometry(wp.array(v,dtype=real,device=device),2);search,_=search_for(g,q,[scale])
        o=AffineResistanceMaterial(g,D,controls,precompute=precompute).compile(precision=precision,device=device,search=search)
        b=o.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),wp.full(1,scale,dtype=real,device=device),pair_capacity=1)
        L=wp.array(np.array([[[.1,.2],[-.1,.3]]],dtype=precision)/scale,dtype=real,device=device)
        b.apply_device(u,mass,L);b.check()
        values=[b.force.numpy(),b.reaction.numpy(),b.power.numpy(),b.gradient_load.numpy()/scale]
        observed.append(values)
    for values in observed[1:]:
        for a,b in zip(values,observed[0]):np.testing.assert_allclose(a,b,atol=budget,rtol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_centred_basis_refresh_after_geometry_and_control_updates(device,precision,budget,monkeypatch):
    """Nodal data retain their physical meaning under a changed element map."""
    device=wp.get_device(device);real=getattr(wp,precision)
    v,D,u,vw,Dw,uw=inputs(device,precision,3)
    geo=Geometry(vw,2);model=AffineResistanceMaterial(geo,Dw,uw,resistance_degree=3,velocity_degree=3,precompute=True)
    model.prepare_fields_device()
    bary=np.vstack((np.array(lattice(3))/3,np.random.default_rng(51).dirichlet([1,1,1],80)))
    # One final pack consumes the nine live products; no retained point prefix.
    from warpSPHBoundaries.fluxbridge._device_fields import Pack
    assert sum(isinstance(f._device_plan,Pack) for f in model._update_fields)==1
    assert len(model.field._device_plan.fields)==9
    pointers=[geo.origins.ptr,model.field.coefficients.ptr,model.resistance_controls.ptr,model.controls.ptr]
    moved=(v@np.array([[.8,-.6],[.6,.8]],dtype=precision)*np.array(.5,dtype=precision)+np.array([.25,-.5],dtype=precision)).astype(precision)
    changed=(u*.5).astype(precision);vertices=wp.array(moved,dtype=real,device=device);controls=wp.array(changed,dtype=real,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True);geo.update_device(vertices);model.update_device(Dw,controls)
    assert pointers==[geo.origins.ptr,model.field.coefficients.ptr,model.resistance_controls.ptr,model.controls.ptr]
    # Same-type edge-offset centroid, independent of production preparation.
    expected_origin=(moved[:,0]+(moved[:,1]-moved[:,0])/np.array(3,dtype=precision)+(moved[:,2]-moved[:,0])/np.array(3,dtype=precision))
    np.testing.assert_array_equal(geo.origins.numpy()[:,:2],expected_origin)
    points=np.einsum('nj,ejd->end',bary,moved)
    matrix=np.einsum('nb,ebij->enij',basis_values(bary,3,'bernstein'),D)
    velocity=np.einsum('nb,ebj->enj',basis_values(bary,3,'lagrange'),changed)
    observed=evaluate(model.resistance,points,moved)
    assert np.max(abs(observed-matrix)/(1+abs(matrix)))<=budget
    observed=evaluate(model.skeleton,points,moved)
    assert np.max(abs(observed-velocity)/(1+abs(velocity)))<=budget
    # Energy is the degree-nine product that also failed in the old corner frame.
    actual=evaluate(model.field,points,moved)[...,model.offsets[4]]
    energy=np.einsum('eni,enij,enj->en',velocity,matrix,velocity)
    assert np.max(abs(actual-energy)/(1+abs(energy)))<=budget
    np.testing.assert_array_equal(model.field.status.numpy(),0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_field_degree_and_basis_kind_are_static_metadata(device,precision,budget,monkeypatch):
    from test_resident_search import reject
    device=wp.get_device(device);real=getattr(wp,precision)
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    coefficients=wp.ones((1,1),dtype=real,device=device)
    scalar=wp.zeros(1,dtype=int,device=device)
    calls=[lambda:PolynomialField(geo,coefficients,degree=scalar),
           lambda:PolynomialField.basis(geo,scalar),lambda:PolynomialField.basis(geo,1,scalar)]
    with monkeypatch.context() as patch:
        block(patch,device,True);patch.setattr(wp,'launch',reject);patch.setattr(wp,'copy',reject);patch.setattr(wp,'clone',reject)
        for call in calls:
            with pytest.raises(ValueError):call()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_empty_p3_material_preparation(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    vertices=wp.empty((0,3,2),dtype=real,device=device);D=wp.empty((0,10,2,2),dtype=real,device=device);u=wp.empty((0,10,2),dtype=real,device=device)
    geo=Geometry(vertices,2);material=AffineResistanceMaterial(geo,D,u,resistance_degree=3,velocity_degree=3,precompute=True)
    material.prepare_fields_device()
    with monkeypatch.context() as patch:
        block(patch,device);replica=AffineResistanceMaterial(geo,D,u,resistance_degree=3,velocity_degree=3,precompute=True);replica.prepare_fields_device()
    with monkeypatch.context() as patch:
        block(patch,device,True);material.update_device(D,u);replica.update_device(D,u)
    assert material.field.coefficients.size==replica.field.coefficients.size==0
    np.testing.assert_array_equal(material.field.status.numpy(),0)
    np.testing.assert_array_equal(replica.field.status.numpy(),0)
