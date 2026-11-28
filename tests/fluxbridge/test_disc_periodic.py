"""The compact circular Stokes-array wall and a seam-crossing rigid pose."""

from itertools import product

import numpy as np
import pytest
import warp as wp

from test_disc_contact import rigid_outputs
from test_disc_frontend import oracle
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient, disc_hessian
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('flags',((True,False),(True,True)))
def test_periodic_compact_circle_public_actions(device,precision,budget,flags,oracle,monkeypatch):
    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    # Stokes-array uses one R=.2 cylinder in a unit cell. The second pose
    # exercises image discovery when the same compact body crosses a seam.
    radius=np.dtype(precision).type(.2)
    width=.125
    local=np.array([.03125,-.046875],dtype=precision)
    rotation=np.array([[.6,-.8],[.8,.6]],dtype=precision)
    flags=np.asarray(flags,dtype=bool)
    x=np.array([[.5125,.71875],[.67625,.575],[.4875,.55],[1.02,.85],
                [-.015625,.890625],[.0625,.0625],[.495,.501],[.5,.98]],dtype=precision)
    if not flags[1]:
        x[5,1]=.84375
    h=np.array([.0625,.078125,.0615234375,.125,.09375,.125,.40625,.125],dtype=precision)
    wrapped=x.copy()
    wrapped[:,flags]%=1
    grid=ParticleHashFixture(wrapped,h,precision=precision,device=device,
                             qmin=(0.,0.),cells=(8,8),width=width,bound=float(h.max()))
    grid.periodicT=arr(flags,wp.bool)
    grid.qMax=arr([1.,1.])
    centers=arr([[0.,0.]])
    radii=arr([radius])
    geometry=Geometry.discs(centers,radii)
    origin=arr([.5,.5])
    rot=arr(np.eye(2))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
                        support_bound=grid.bound,cell_capacity=512,image_capacity=16,
                        periodic=grid.periodicT,domain_max=grid.qMax,device=device,frame=(origin,rot))
    q=wp.empty(len(x),dtype=vec,device=device)
    supports,world,status=arr(h),arr(x),wp.empty(1,dtype=int,device=device)
    requests=(Request((0,0)),*(Request((0,0),derivative=z) for z in ((0,),(1,),(0,0),(0,1),(1,1))),
              Request((0,0),profile='support'))
    search.local_queries_device(world,out=q,status=status)
    evaluator=Evaluator(geometry,requests,precision=precision,device=device,search=search)
    batch=evaluator.prepare_device(q,supports,pair_capacity=32)
    bound=evaluator.bind_device(batch.neighbors)
    stream=evaluator.prepare_streamed_device(q,supports,query_capacity=3,pair_capacity=9)
    out=wp.empty_like(batch.values)
    area=wp.empty_like(supports)
    sector_angle=arr(np.full(len(x),np.pi))
    axes=wp.zeros(len(x),dtype=vec,device=device)
    contact,args=rigid_outputs(len(x),real,vec,device)
    translation=wp.empty_like(q)
    linear=np.array([.31,-.19],dtype=precision)
    omega=np.dtype(precision).type(1.375)
    rigid=dict(linear_velocity=arr(linear),angular_velocity=arr([omega]),
               body_id=11,world_positions=world,source_translation=translation,**args)

    def replay(pose,rotated,offset):
        with monkeypatch.context() as patch:
            block(patch,geometry.device,True)
            batch.launch()
            bound.launch(out=out,status=status)
            stream.launch()
            batch.rigid_contact_device(*contact,**rigid,body_frame=(geometry,origin,rot))
            batch.sector_area_device(axes,sector_angle,area)
        batch.check()
        bound.check()
        stream.check()
        assert args['status'].numpy()[0]==0
        actual=batch.numpy()
        np.testing.assert_array_equal(actual,out.numpy())
        np.testing.assert_array_equal(actual,stream.values.numpy())
        assert not batch.work.capacity and not batch.pairs.capacity
        np.testing.assert_allclose(area.numpy()/h**2,actual[:,6]/h**2,rtol=budget,atol=budget)
        shifts=np.array(list(product(*[range(-2,3) if flag else (0,) for flag in flags])))
        image_centers=pose+offset@rotated.T+shifts
        residual=x.astype(float)[:,None,:]-image_centers[None,:,:]
        distance=np.linalg.norm(residual,axis=2)
        signed=distance-float(radius)
        near=np.argmin(abs(signed),axis=1)
        rows=np.arange(len(x))
        normal=residual[rows,near]/distance[rows,near,None]
        point=image_centers[near]+float(radius)*normal
        lever=point-pose-shifts[near]
        velocity=linear+float(omega)*lever[:,::-1]*[-1.,1.]
        np.testing.assert_allclose(contact[0].numpy()/h,signed[rows,near]/h,rtol=budget,atol=budget)
        np.testing.assert_allclose(contact[1].numpy()[:,:2],normal,rtol=budget,atol=budget)
        np.testing.assert_array_equal(contact[2].numpy(),0)
        np.testing.assert_array_equal(args['body_ids'].numpy(),11)
        np.testing.assert_array_equal(args['solid_support'].numpy(),signed[rows,near]<h)
        np.testing.assert_allclose((args['world_point'].numpy()[:,:2]-point)/h[:,None],0.,atol=budget)
        np.testing.assert_allclose(args['wall_velocity'].numpy()[:,:2],velocity,rtol=budget,atol=budget)
        np.testing.assert_array_equal(translation.numpy()[:,:2],shifts[near])
        np.testing.assert_array_equal(translation.numpy()[:,2],0)
        expected=np.zeros((len(x),6))
        for i,e in zip(*np.nonzero(distance < h[:,None]+float(radius))):
            # Gradients and Hessians are returned in the authored body frame.
            relative=residual[i,e]@rotated
            expected[i,0]+=oracle(float(radius)/float(h[i]),distance[i,e]/float(h[i]),192)
            expected[i,1:3]+=disc_gradient([0.,0.],float(radius),relative,float(h[i]),192)
            second=disc_hessian([0.,0.],float(radius),relative,float(h[i]),192)
            expected[i,3:]+=second[(0,0,1),(0,1,1)]
        scales=np.column_stack((np.ones(len(x)),h,h,h*h,h*h,h*h))
        np.testing.assert_allclose(actual[:,:6]*scales,expected*scales,rtol=budget,atol=budget)
        np.testing.assert_array_equal(np.diff(batch.offsets.numpy()),(distance<h[:,None]+float(radius)).sum(axis=1))
        with pytest.raises(NotImplementedError,match='rigid_contact_device'):
            batch.contact_device(*contact)

    # Warm the original frame, then exercise the same prepared launches on
    # changed geometry and frame inputs.
    batch.launch()
    bound.launch(out=out,status=status)
    stream.launch()
    batch.rigid_contact_device(*contact,**rigid)
    batch.rigid_contact_device(*contact,**rigid,body_frame=(geometry,origin,rot))
    batch.sector_area_device(axes,sector_angle,area)
    replay(np.array([.5,.5]),np.eye(2),np.zeros(2))
    pose=np.array([.9375,.90625],dtype=precision)
    geometry.update_device(arr([local]),radii)
    wp.copy(origin,arr(pose))
    wp.copy(rot,arr(rotation))
    search.update_frame_device(origin,rot)
    search.local_queries_device(world,out=q,status=status)
    batch.neighbors.update(q,supports)
    replay(pose.astype(float),rotation.astype(float),local.astype(float))
    geometry.update_device(arr([local]),arr([.5]))
    search.rebuild_device()
    with pytest.raises(ValueError,match='half-period of the frame origin'):
        search.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_periodic_c2_disc_field_and_load(device,precision,budget,oracle):
    from warpSPHBoundaries.fluxbridge import FieldEvaluator, PolynomialField
    from warpSPHBoundaries.validation.disc_weighted import first_weights

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    x=np.array([[.03,.42],[.14,.545],[.91,.53],[.5,.25],[.5,.5]],dtype=precision)
    supports=np.array([.09375,.125,.078125,.03125,.40625],dtype=precision)
    origin=np.array([.984375,.5],dtype=precision)
    angle=np.array([[.8,-.6],[.6,.8]],dtype=precision)
    center=np.array([.03125,-.046875],dtype=precision)
    radius=float(np.dtype(precision).type(.2))
    grid=ParticleHashFixture(x,supports,precision=precision,device=device,
                             qmin=(0.,0.),cells=(8,8),width=.125,bound=float(supports.max()))
    grid.periodicT=arr([True,True],wp.bool)
    grid.qMax=arr([1.,1.])
    geometry=Geometry.discs(arr([center]),arr([radius]))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
                        support_bound=grid.bound,cell_capacity=768,image_capacity=16,
                        periodic=grid.periodicT,domain_max=grid.qMax,device=device,frame=(arr(origin),arr(angle)))
    q=wp.empty(len(x),dtype=vec,device=device)
    h,status=arr(supports),wp.empty(1,dtype=int,device=device)
    search.local_queries_device(arr(x),out=q,status=status)
    coeff=np.array([.3125,2.75,-1.625],dtype=precision)
    field=PolynomialField(geometry,arr(coeff.reshape(1,3,1)),degree=1)
    ev=FieldEvaluator(field,differential=True,precision=precision,device=device,search=search)
    batch=ev.prepare_device(q,h,pair_capacity=24,transpose=True)
    stream=ev.prepare_streamed_device(q,h,query_capacity=2,pair_capacity=8,transpose=True)
    loads=np.array([[.25,-.375,.125],[-.625,.375,.75],[.18,.32,-.63],[.04,.37,.2],[.335,.44,-.125]],
                   dtype=precision)
    volumes=np.array([.125,.1875,.225,.375,.31],dtype=precision)
    target,other=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
    products={'interpolation':arr(loads[:,:1]),'gradient':arr(loads[:,None,1:])}
    volume=arr(volumes)
    batch.launch(loads=products,volumes=volume,coefficient_loads=target)
    stream.transpose_device(products,volume,other)
    batch.check()
    stream.check()

    offsets=np.array(list(product((-1,0,1),repeat=2)))
    images=origin.astype(float)+center.astype(float)@angle.astype(float).T+offsets
    weights=np.zeros((len(x),3,3))
    active=0
    for i,point in enumerate(x):
        for source in images:
            delta=(point.astype(float)-source)@angle.astype(float)
            length=np.linalg.norm(delta)
            support=float(supports[i])
            if length>=radius+support:
                continue
            active+=1
            mass=oracle(radius/support,length/support,192)
            grad=disc_gradient([0.,0.],radius,delta,support,192)
            m,C=first_weights([0.,0.],radius,delta,support,224)
            weights[i,0]+=np.r_[mass,grad]
            weights[i,1:,0]+=m+delta*mass
            weights[i,1:,1:]+=C+np.outer(delta,grad)
    assert active>3 and weights[0,0,0]>.9 and weights[-1,0,0]>0.
    expected=np.einsum('iaj,a->ij',weights,coeff)
    result=np.column_stack((batch.values.numpy()[:,0],batch.results['gradient'].numpy()[:,0]))
    np.testing.assert_allclose(result,expected,rtol=budget,atol=budget)
    expected_load=np.einsum('iaj,ij,i->a',weights,loads,volumes)
    np.testing.assert_allclose(target.numpy().ravel(),expected_load,rtol=budget,atol=budget)
    np.testing.assert_allclose(other.numpy().ravel(),expected_load,rtol=budget,atol=budget)
    assert not batch.work.capacity and not batch.pairs.capacity
    mass=weights[:,0,0]
    density=Evaluator(geometry,(Request((0,0)),),precision=precision,device=device,search=search)
    bound=density.bind_device(batch.neighbors)
    out=wp.empty((len(x),1,1),dtype=real,device=device)
    base=arr([[1.75]])
    bound.interpolate_device(base,out=out,status=status)
    bound.check()
    np.testing.assert_allclose(out.numpy().ravel(),1.75*mass,rtol=budget,atol=budget)
    reduced=wp.empty_like(base)
    bound.transpose_device(out,volume,reduced,status=status)
    bound.check()
    np.testing.assert_allclose(reduced.numpy()[0,0],1.75*np.dot(volumes,mass*mass),rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_periodic_disc_point_material(device,precision,budget,kernel,oracle,monkeypatch):
    from warpSPHBoundaries.fluxbridge import ResistanceMaterial
    from warpSPHBoundaries.validation.disc_gradient import disc_mass
    from warpSPHBoundaries.validation.disc_weighted import higher_first_weights

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    # The Stokes-array radius and period, with a large support to test one
    # query seeing two images of the same authored circle.
    world=np.array([[.03,.42],[.14,.545],[.91,.53],[.5,.25],[.5,.5]],dtype=precision)
    supports=np.array([.09375,.125,.078125,.03125,.40625],dtype=precision)
    origin=np.array([.984375,.5],dtype=precision)
    rotation=np.array([[.8,-.6],[.6,.8]],dtype=precision)
    center=np.array([.03125,-.046875],dtype=precision)
    radius=float(np.dtype(precision).type(.2))
    grid=ParticleHashFixture(world,supports,precision=precision,device=device,
                             qmin=(0.,0.),cells=(8,8),width=.125,bound=float(supports.max()))
    periodic=arr([True,True],wp.bool)
    geometry=Geometry.discs(arr([center]),arr([radius]))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
                        support_bound=grid.bound,cell_capacity=768,image_capacity=16,
                        periodic=periodic,domain_max=arr([1.,1.]),device=device,
                        frame=(arr(origin),arr(rotation)))
    q=wp.empty(len(world),dtype=vec,device=device)
    x,h,status=arr(world),arr(supports),wp.empty(1,dtype=int,device=device)
    search.local_queries_device(x,out=q,status=status)

    resistance=np.array([[1.5,.25],[.25,.75]],dtype=precision)
    skeleton=np.array([.25,-.125],dtype=precision)
    velocity=np.array([[.875,.125],[.75,1.],[.5,.625],[1.25,.375],[.35,-.5]],dtype=precision)
    masses=np.array([.125,.1875,.225,.375,.31],dtype=precision)
    fluid,volume=arr(velocity),arr(masses)

    def controls(D,us):
        return arr(D[None,None]),arr(us[None,None])

    model=ResistanceMaterial(geometry,*controls(resistance,skeleton),velocity_degree=0)
    ev=model.compile(kernel=kernel,precision=precision,device=device,search=search)
    resident=ev.prepare_device(q,h,pair_capacity=24)
    stream=ev.prepare_streamed_device(q,h,query_capacity=2,pair_capacity=8)
    compact=(resident.prepare_integrals_device(),ev.prepare_integrals_device(q,h,pair_capacity=24))
    ownership=arr([0],wp.int32)
    bodies=[action.prepare_body_loads(ownership,1) for action in (resident,stream)]

    def launch(pivot):
        for body in bodies:
            body.apply_device(pivot,velocity=fluid,masses=volume)
        for action in compact:
            action.launch()

    assert not resident.batch.work.capacity and not resident.batch.pairs.capacity
    for action in compact:
        assert not action.batch.work.capacity and not action.batch.pairs.capacity
    for action in stream.batches:
        assert not action.batch.work.capacity and not action.batch.pairs.capacity

    offsets=np.array(list(product((-1,0,1),repeat=2)))
    R=rotation.astype(float)
    for index,pose in enumerate((origin,np.array([.015625,.53125],dtype=precision))):
        if index:
            resistance=np.array([[.875,-.1875],[-.1875,1.25]],dtype=precision)
            skeleton=np.array([-.125,.3125],dtype=precision)
            ev.update_device(*controls(resistance,skeleton))
            search.update_frame_device(arr(pose),arr(rotation))
            search.local_queries_device(x,out=q,status=status)
            resident.update_device(q,h)
            compact[1].update_device(q,h)
        pivot=pose+np.array([.1875,-.1875],dtype=precision)
        body_origin=arr(pivot[None])
        if index==0:
            launch(body_origin)
        with monkeypatch.context() as patch:
            block(patch,geometry.device,True)
            launch(body_origin)

        mass=np.zeros(len(world))
        lever=np.zeros((len(world),2))
        image_lever=np.zeros_like(lever)
        live=np.zeros(len(world),dtype=int)
        shifted=0
        # Integrate each image using the typed Cartesian inputs and return
        # its lever to the authored tile before reducing torque.
        source=pose.astype(float)+center.astype(float)@R.T
        for i,(point,support) in enumerate(zip(world.astype(float),supports.astype(float))):
            for offset in offsets:
                delta=(point-source-offset)@R
                length=np.linalg.norm(delta)
                if length>=radius+support:
                    continue
                live[i]+=1
                shifted+=bool(np.any(offset))
                if kernel=='w2':
                    weight=oracle(radius/support,length/support,224)
                else:
                    weight=disc_mass([0.,0.],radius,delta,support,224,kernel=kernel)
                first=higher_first_weights([0.,0.],radius,delta,support,224,kernel=kernel)
                mass[i]+=weight
                lever[i]+=first+weight*((point-offset-pivot)@R)
                image_lever[i]+=weight*(offset@R)
        assert shifted and live[-1]==2 and live[3]==0
        assert resident.batch.neighbors.check()==int(live.sum())
        assert mass[0]>.9 and np.count_nonzero(mass)>=3

        slip=velocity.astype(float)-skeleton
        traction=masses[:,None]*(slip@resistance.T)
        reaction=mass[:,None]*traction
        power=np.sum(slip*reaction,axis=1)
        torque=np.sum(lever[:,0]*traction[:,1]-lever[:,1]*traction[:,0])
        image_torque=np.sum(image_lever[:,0]*traction[:,1]-image_lever[:,1]*traction[:,0])
        assert np.all(power[live>0]>0.) and abs(torque)>.01
        assert abs(image_torque)>.01
        for action,body in zip((resident,stream),bodies):
            action.check()
            body.check()
            np.testing.assert_allclose(action.force.numpy(),-reaction,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.reaction.numpy()[0,0],reaction.sum(axis=0),rtol=budget,atol=budget)
            np.testing.assert_allclose(action.power.numpy(),power,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.dissipation.numpy(),[power.sum()],rtol=budget,atol=budget)
            np.testing.assert_allclose(body.force.numpy()[0],reaction.sum(axis=0)@R.T,rtol=budget,atol=budget)
            np.testing.assert_allclose(body.torque.numpy(),[torque],rtol=budget,atol=budget)
        for action in compact:
            action.check()
            np.testing.assert_allclose(action.resistance.numpy(),mass[:,None,None]*resistance,rtol=budget,atol=budget)
            np.testing.assert_allclose(action.forcing.numpy(),mass[:,None]*(resistance@skeleton),rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_periodic_higher_kernel_disc_jet(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.disc_directional import disc_cone_gradient
    from warpSPHBoundaries.validation.disc_gradient import disc_mass

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    arr=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    x=np.array([[.140625,.015625],[.15625,.125],[.90625,.765625],[.046875,.875],
                [.453125,.921875],[.5,.99]],dtype=precision)
    h=np.array([.0625,.078125,.0625,.125,.40625,.0625],dtype=precision)
    origin=np.array([.96875,.90625],dtype=precision)
    rotation=np.array([[0.,-1.],[1.,0.]],dtype=precision)
    radius=float(np.dtype(precision).type(.2))
    grid=ParticleHashFixture(x,h,precision=precision,device=device,qmin=(0.,0.),cells=(8,8),
                             width=.125,bound=float(h.max()))
    grid.periodicT=arr([True,True],wp.bool)
    grid.qMax=arr([1.,1.])
    geometry=Geometry.discs(arr([[0.,0.]]),arr([radius]))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,
                        support_bound=grid.bound,cell_capacity=512,image_capacity=16,
                        periodic=grid.periodicT,domain_max=grid.qMax,device=device,
                        frame=(arr(origin),arr(rotation)))
    q=wp.empty(len(x),dtype=vec,device=device)
    status=wp.empty(1,dtype=int,device=device)
    search.local_queries_device(arr(x),out=q,status=status)
    derivatives=((),(0,),(1,),(0,0),(0,1),(1,1))
    requests=(*(Request((0,0),d) for d in derivatives),
              *(Request((0,0),(i,),profile='cone') for i in range(2)))
    action=Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device,search=search)
    b=action.prepare_device(q,arr(h),pair_capacity=12)
    b.launch()
    b.check()
    expected=np.zeros((len(x),8))
    images=origin.astype(float)+np.array(list(product((-1,0,1),repeat=2)))
    for i,point in enumerate(x):
        support=float(h[i])
        for center in images:
            delta=(point.astype(float)-center)@rotation.astype(float)
            if np.linalg.norm(delta)>=radius+support:
                continue
            m=disc_mass([0.,0.],radius,delta,support,224,kernel=kernel)
            g=disc_gradient([0.,0.],radius,delta,support,224,kernel=kernel)
            H=disc_hessian([0.,0.],radius,delta,support,224,kernel=kernel)
            cone=disc_cone_gradient([0.,0.],radius,delta,support,224)
            expected[i]+=np.r_[m,g,H[(0,0,1),(0,1,1)],cone]
    assert b.neighbors.check()>=5 and np.count_nonzero(expected[:,0])>=4
    scale=h[:,None]**np.array([0,1,1,2,2,2,1,1])
    np.testing.assert_allclose(b.numpy()*scale,expected*scale,atol=budget,rtol=budget)


def _disc_polynomial_jet(point,radius,h,alphas,kernel):
    """Independent shell integration for the disc-centred physical field jet."""
    from warpSPHBoundaries.validation.disc_directional import _radial_segments
    from warpSPHBoundaries.validation.disc_gradient import nodes,shell_radii
    from warpSPHBoundaries.validation.disc_tensile import _kernel_slope
    from warpSPHBoundaries.validation.disc_weighted import higher_profile

    distance=np.linalg.norm(point)/h
    radius=radius/h
    axis=-point/(distance*h) if distance else np.array([1.,0.])
    tangent=np.array([-axis[1],axis[0]])
    angle_node,angle_weight=nodes(24)
    weight=np.zeros((len(alphas),6))
    full=min(1.,max(0.,radius-distance))
    bands=[]
    if full>0.:
        r,dr=shell_radii(0.,full,192,split=kernel=='cubic')
        bands.append((r,dr,np.full(len(r),np.pi),None))
    if distance:
        bands.extend(_radial_segments(distance,radius,(.5,) if kernel=='cubic' else (),192))
    scale={'w2':140/np.pi,'w4':168/np.pi,'w6':1716/(7*np.pi),'cubic':240/(7*np.pi)}[kernel]
    for r,dr,half,_ in bands:
        phi=half[:,None]*angle_node
        directions=np.cos(phi)[:,:,None]*axis+np.sin(phi)[:,:,None]*tangent
        location=point+h*r[:,None,None]*directions
        basis=np.stack([location[:,:,0]**a*location[:,:,1]**b for a,b in alphas],axis=-1)
        density=_kernel_slope(r,kernel)
        w=higher_profile(r,kernel)
        d1=density[:,None,None]*directions/h
        if kernel=='w2':
            amplitude=3*r*(1-r)**2
        elif kernel=='w4':
            amplitude=30*r**2*(1-r)**4
        elif kernel=='w6':
            amplitude=24*r**2*(1-r)**6*(1+6*r)
        else:
            amplitude=np.where(r<.5,3*r,(1-r*r)/r)
        dyadic=directions[:,:,:,None]*directions[:,:,None,:]
        H=(scale*amplitude[:,None,None,None]*dyadic-(density/r)[:,None,None,None]*np.eye(2))/(h*h)
        jets=np.concatenate((np.broadcast_to(w[:,None,None],(*phi.shape,1)),d1,H[:,:,(0,0,1),(0,1,1)]),axis=-1)
        measure=(dr*r*half)[:,None]*angle_weight
        weight+=np.einsum('ra,rad,rai->di',measure,basis,jets)
    return weight


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_periodic_resolved_cubic_field_jet_and_loads(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.fluxbridge import FieldEvaluator,PolynomialField
    from warpSPHBoundaries.fluxbridge.contract import monomials

    real=getattr(wp,precision)
    arr=lambda x,dtype=real:wp.array(x,dtype=dtype,device=device)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    mat=wp.mat22 if precision=='float32' else wp.mat22d
    world=np.array([[.021,.431],[.14,.55],[.91,.53],[.79,.65],[.5,.5]],dtype=precision)
    h=np.array([.09375,.125,.078125,.109375,.125],dtype=precision)
    center=np.array([.03125,-.046875],dtype=precision)
    radius=float(np.asarray(.2,dtype=precision))
    rotation=np.array([[.8,-.6],[.6,.8]],dtype=precision)
    origin=np.array([.984375,.5],dtype=precision)
    grid=ParticleHashFixture(world,h,precision=precision,device=device,qmin=(0.,0.),cells=(8,8),width=.125,bound=float(h.max()))
    periodic=arr([True,True],wp.bool)
    domain=arr([1.,1.])
    g=Geometry.discs(arr([center]),arr([radius]))
    search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                        cell_capacity=768,image_capacity=16,periodic=periodic,domain_max=domain,
                        device=device,frame=(arr(origin),arr(rotation)))
    q=wp.empty(len(world),dtype=vec,device=device)
    supports=arr(h)
    world_positions=arr(world)
    status=wp.empty(1,dtype=int,device=device)
    search.local_queries_device(world_positions,out=q,status=status)
    coefficients=np.array([.3125,2.75,-1.625,2.5,-4.,1.75,10.,-5.,3.,-6.],dtype=precision)
    field=PolynomialField(g,arr(coefficients[None,:,None]),degree=3)
    evaluator=FieldEvaluator(field,differential=True,hessian=True,kernel=kernel,
                             precision=precision,device=device,search=search)
    batch=evaluator.prepare_device(q,supports,pair_capacity=16,transpose=True)
    stream=evaluator.prepare_streamed_device(q,supports,query_capacity=2,pair_capacity=8,transpose=True)
    load=np.linspace(-.25,.625,len(world)*6).reshape(len(world),6).astype(precision)
    hessian=np.zeros((len(world),1,2,2),dtype=precision)
    hessian[:,0,0,0],hessian[:,0,0,1],hessian[:,0,1,1]=load[:,3],load[:,4],load[:,5]
    sources={'interpolation':arr(load[:,0:1]),'gradient':arr(load[:,None,1:3]),'hessian':arr(hessian,mat)}
    volume=np.linspace(.125,.375,len(world)).astype(precision)
    volumes=arr(volume)
    out,other=wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)
    alphas=monomials(2,3)
    images=np.array(list(product((-1,0,1),repeat=2)))
    for offset in (origin,np.array([.015625,.53125],dtype=precision)):
        if not np.array_equal(origin,offset):
            search.update_frame_device(arr(offset),arr(rotation))
            search.local_queries_device(world_positions,out=q,status=status)
            batch.update_device(q,supports)
        batch.launch(loads=sources,volumes=volumes,coefficient_loads=out)
        stream.transpose_device(sources,volumes,other)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch(loads=sources,volumes=volumes,coefficient_loads=out)
            stream.transpose_device(sources,volumes,other)
        weights=np.zeros((len(world),len(alphas),6))
        centers=offset.astype(float)+center.astype(float)@rotation.astype(float).T+images
        for i,site in enumerate(world):
            for image in centers:
                delta=(site.astype(float)-image)@rotation.astype(float)
                if np.linalg.norm(delta)<radius+h[i]:
                    weights[i]+=_disc_polynomial_jet(delta,radius,float(h[i]),alphas,kernel)
        expected=np.einsum('nai,a->ni',weights,coefficients)
        coefficient_load=np.einsum('nai,ni,n->a',weights,load,volume)
        assert np.count_nonzero(expected[:,0])>=3
        scale=np.column_stack((np.ones(len(h)),h,h,h*h,h*h,h*h))
        for action,output in ((batch,out),(stream,other)):
            action.check()
            H=action.results['hessian'].numpy()[:,0]
            columns=np.column_stack((action.results['interpolation'].numpy(),action.results['gradient'].numpy()[:,0],H[:,(0,0,1),(0,1,1)]))
            np.testing.assert_allclose(columns*scale,expected*scale,rtol=budget,atol=budget)
            np.testing.assert_allclose(output.numpy()[0,:,0],coefficient_load,rtol=budget,atol=budget)
        assert not batch.work.capacity and not batch.pairs.capacity
