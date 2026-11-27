"""Public disc C2 fifth-power tensile gradient on resolved obstacles."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import GRADIENT,MASS,OBLIQUE_LATTICE,RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import DeviceSearch,Evaluator,Request
from warpSPHBoundaries.validation.disc_gradient import polygon_gradient
from warpSPHBoundaries.validation.disc_tensile import tensile_gradient


TENSILE=(Request((0,0),(0,),profile='kernel_power5'),Request((0,0),(1,),profile='kernel_power5'))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_disc_tensile_physical_shift_and_bundle(device,precision,budget,kernel,monkeypatch):
    origin=np.array([.125,-.25],dtype=precision)
    positions=np.array([OBLIQUE_LATTICE,[16,7],[16,0],[14,0],[12,0],[20,0],[0,0]],dtype=precision)*SPACING
    x=origin+positions
    h=np.full(len(x),SUPPORT,dtype=precision)
    g,s,grid,c,r,q,support=inputs([origin],[RADIUS],x,h,precision,device)
    requests=(MASS,*GRADIENT,*TENSILE)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
    b=ev.prepare_device(q,support,pair_capacity=len(x))
    bound=ev.bind_device(b.neighbors)
    stream=ev.prepare_streamed_device(q,support,query_capacity=3,pair_capacity=3)
    values=wp.empty_like(b.values)
    status=wp.empty(1,dtype=int,device=device)

    def compare(radius,x,h):
        expected=np.array([tensile_gradient(origin,radius,p,float(z),160,kernel=kernel) for p,z in zip(x,h)])
        scaled=h.astype(float)[:,None]**9
        actual=b.numpy()[:,3:].astype(float)
        np.testing.assert_allclose(actual*scaled,expected*scaled,rtol=budget,atol=budget)
        # The Sun/Michel consumer divides the W^5 gradient by five.
        np.testing.assert_allclose(actual[0]/5,expected[0]/5,rtol=budget,atol=0.)
        assert actual[0]@(origin-x[0])>0.
        np.testing.assert_array_equal(actual[[2,3],1],0.)
        np.testing.assert_array_equal(actual[4:],0.)

    b.launch()
    bound.launch(out=values,status=status)
    stream.launch()
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        b.launch()
        bound.launch(out=values,status=status)
        stream.launch()
    b.check()
    bound.check()
    stream.check()
    np.testing.assert_array_equal(b.numpy(),values.numpy())
    np.testing.assert_allclose(b.numpy(),stream.values.numpy(),rtol=budget,atol=0.)
    assert not b.pairs.capacity and not b.work.capacity
    compare(RADIUS,x,h)

    x=origin+positions/2
    h=h/2
    r.fill_(RADIUS/2)
    q.assign(np.pad(x,((0,0),(0,1))))
    support.assign(h)
    grid.update(x,h)
    g.update_device(c,r)
    s.rebuild_device()
    b.update_device(q,support)
    b.launch()
    b.check()
    compare(RADIUS/2,x,h)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_tensile_resolved_sweep(device,precision,budget):
    origin=np.array([.125,-.25],dtype=precision)
    gaps=np.r_[np.linspace(-1.,1.,81),[-.114,-.103,-.086,-.072,-.056,.003,.052,.075,.105,.143]]
    for ratio in (1.,1.125,1.5,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        x=(origin+(ratio+gaps[:,None])*SUPPORT*np.array([15/17,8/17])).astype(precision)
        h=np.full(len(x),SUPPORT,dtype=precision)
        g,s,_,_,_,q,d=inputs([origin],[radius],x,h,precision,device)
        b=Evaluator(g,TENSILE,precision=precision,device=device,search=s).prepare_device(q,d,pair_capacity=len(x))
        b.launch()
        b.check()
        actual=b.numpy().astype(float)*SUPPORT**9
        expected=np.array([tensile_gradient(origin,radius,p,SUPPORT,160) for p in x])*SUPPORT**9
        error=np.max(abs(actual-expected)/(1.+abs(expected)),axis=1)
        assert error.max()<=budget,(ratio,error.max(),gaps[error.argmax()])
    g,s,_,_,_,q,d=inputs([origin],[.5*SUPPORT],[origin+[.5*SUPPORT,0]],[SUPPORT],precision,device)
    b=Evaluator(g,TENSILE,precision=precision,device=device,search=s).prepare_device(q,d,pair_capacity=1)
    b.launch()
    b.check()
    np.testing.assert_allclose(b.numpy()[0]*SUPPORT**9,
                               tensile_gradient(origin,.5*SUPPORT,origin+[.5*SUPPORT,0],SUPPORT)*SUPPORT**9,
                               rtol=budget,atol=budget)

    for ratio in (.125,.25,.375,.625,.875):
        radial=np.linspace(1.-ratio+2e-5,1.+ratio,75)
        x=(origin+radial[:,None]*SUPPORT*np.array([15/17,8/17])).astype(precision)
        h=np.full(len(x),SUPPORT,dtype=precision)
        radius=ratio*SUPPORT
        g,s,_,_,_,q,d=inputs([origin],[radius],x,h,precision,device)
        b=Evaluator(g,TENSILE,precision=precision,device=device,search=s).prepare_device(q,d,pair_capacity=len(x))
        b.launch()
        b.check()
        actual=b.numpy().astype(float)*SUPPORT**9
        expected=np.array([tensile_gradient(origin,radius,p,SUPPORT,160) for p in x])*SUPPORT**9
        error=np.max(abs(actual-expected)/(1.+abs(expected)),axis=1)
        assert error.max()<=budget,(ratio,error.max(),radial[error.argmax()])

    for ratio in (.125,.25,.375,.5,.625,.75,.875,.9375,.999):
        radial=np.linspace(0.,1.-ratio,107)
        if ratio<.5:
            radial=np.r_[radial,ratio*np.array([.95,.998,1.,1.002,1.05])]
        x=(origin+radial[:,None]*SUPPORT*np.array([15/17,8/17])).astype(precision)
        h=np.full(len(x),SUPPORT,dtype=precision)
        radius=np.asarray(ratio*SUPPORT,dtype=precision)
        g,s,_,_,_,q,d=inputs([origin],[radius],x,h,precision,device)
        b=Evaluator(g,(MASS,*TENSILE),precision=precision,device=device,search=s).prepare_device(q,d,pair_capacity=len(x))
        b.launch()
        b.check()
        actual=b.numpy()[:,1:].astype(float)*SUPPORT**9
        expected=np.array([tensile_gradient(origin,radius,p,SUPPORT,160) for p in x])*SUPPORT**9
        error=np.max(abs(actual-expected)/(1.+abs(expected)),axis=1)
        assert error.max()<=budget,(ratio,error.max(),radial[error.argmax()])
        np.testing.assert_array_equal(actual[0],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_contained_oblique_disc_tensile_mesh(device,precision,budget):
    center=np.array([.125,-.25],dtype=precision)
    spacing=SUPPORT/16
    radius=6*spacing
    q=(center+spacing*np.array([7.,3.])).astype(precision)
    assert radius<np.linalg.norm(q.astype(float)-center)<SUPPORT-radius
    g,s,_,_,_,x,h=inputs([center],[radius],[q],[SUPPORT],precision,device)
    b=Evaluator(g,TENSILE,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
    b.launch()
    b.check()
    expected=tensile_gradient(center,radius,q,SUPPORT,160)
    np.testing.assert_allclose(b.numpy()[0]/5,expected/5,rtol=budget,atol=0.)
    assert expected@(center-q)>0.
    errors=[]
    for count in (64,256,1024,4096):
        angle=2*np.pi*np.arange(count)/count
        vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
        edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
        approximate=polygon_gradient(edges,q.astype(float),SUPPORT,24,power=5)
        errors.append(np.linalg.norm(approximate-expected)/np.linalg.norm(expected))
    assert np.all(np.array(errors[1:])<.16*np.array(errors[:-1]))
    assert not b.work.capacity and not b.pairs.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_composite_actions_preserve_profile_error(device,precision,budget,monkeypatch):
    center=np.array([0.,0.],dtype=precision)
    positions=np.array([[.125*SUPPORT,0]],dtype=precision)
    supports=np.array([SUPPORT],dtype=precision)
    g,_,grid,centers,radii,q,h=inputs([center],[.5*SUPPORT],positions,supports,precision,device)
    dtype=getattr(wp,precision)
    frame=(wp.zeros(2,dtype=dtype,device=device),wp.array(np.eye(2,dtype=precision),dtype=dtype,device=device))
    s=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                   cell_capacity=1024,device=device,frame=frame)
    ev=Evaluator(g,(Request((2,0)),),kernel='w2',precision=precision,device=device,search=s)
    b=ev.prepare_device(q,h,pair_capacity=1)
    real,vec=ev.api.real,ev.api.vec
    distance=wp.empty(1,dtype=real,device=device)
    normal=wp.empty(1,dtype=vec,device=device)
    feature=wp.empty(1,dtype=int,device=device)
    axis=wp.array([[1.,0.,0.]],dtype=vec,device=device)
    angle=wp.full(1,.5,dtype=real,device=device)
    area=wp.empty_like(distance)
    b.launch()
    with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
        b.check()
    b.contact_device(distance,normal,feature)
    with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
        b.check()
    b.sector_area_device(axis,angle,area)
    with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
        b.check()
    assert np.isfinite(distance.numpy()[0]) and np.isfinite(area.numpy()[0])
    rigid_status=wp.empty(1,dtype=int,device=device)
    hit,velocity=wp.empty_like(normal),wp.empty_like(normal)
    linear=wp.zeros(2,dtype=real,device=device)
    angular=wp.zeros(1,dtype=real,device=device)
    b.rigid_contact_device(distance,normal,feature,world_point=hit,wall_velocity=velocity,
                           linear_velocity=linear,angular_velocity=angular,body_id=1,status=rigid_status)
    assert not rigid_status.numpy()[0]
    with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
        b.check()
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        b.launch()
        b.contact_device(distance,normal,feature)
        b.sector_area_device(axis,angle,area)
    with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
        b.check()

    radii.fill_(RADIUS)
    g.update_device(centers,radii)
    s.rebuild_device()
    grid.update(positions,supports)
    b.update_device(q,h)
    b.launch()
    b.contact_device(distance,normal,feature)
    b.sector_area_device(axis,angle,area)
    b.check()
    axis.zero_()
    b.sector_area_device(axis,angle,area)
    b.contact_device(distance,normal,feature)
    with pytest.raises(ValueError,match='invalid disc action'):
        b.check()
    axis.assign(np.array([[1.,0.,0.]],dtype=precision))
    b.sector_area_device(axis,angle,area)
    b.check()

    bound=ev.bind_device(b.neighbors)
    axis.zero_()
    bound.sector_area_device(axis,angle,area)
    with pytest.raises(ValueError,match='invalid disc action'):
        bound.check()
    b.update_device(q,h)  # The bound action borrows this refreshed adjacency.
    bound.contact_device(distance,normal,feature)
    bound.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_higher_disc_tensile_signed_coverage_and_mesh(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    gaps=np.r_[np.linspace(-.999,.998,144),.03125,-.0234375,.1875,
               -.5001,-.5,-.4999,.4999,.5,.5001]
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        sites=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        if ratio==4.:
            sites=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,sites))
        g,s,_,_,_,q,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),precision,device)
        ev=Evaluator(g,TENSILE,precision=precision,device=device,search=s,kernel=kernel)
        b=ev.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        truth=np.array([tensile_gradient(center,radius,p,SUPPORT,176,kernel=kernel) for p in sites])
        actual=b.numpy()
        scale=SUPPORT**9
        np.testing.assert_allclose(actual*scale,truth*scale,rtol=budget,atol=budget)
        if ratio==4.:
            np.testing.assert_allclose(actual[0]/5,truth[0]/5,rtol=budget,atol=0.)
            errors=[]
            for count in (64,256,1024,4096):
                phi=2*np.pi*np.arange(count)/count
                vertices=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
                edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
                estimate=polygon_gradient(edges,sites[0].astype(float),SUPPORT,24,power=5,kernel=kernel)
                errors.append(np.linalg.norm(estimate-truth[0])/np.linalg.norm(truth[0]))
            assert np.all(np.array(errors[1:])<.18*np.array(errors[:-1]))

    q0=center+np.array([.5*SUPPORT,0.],dtype=precision)
    g,s,_,_,_,q,h=inputs([center],[.625*SUPPORT],[q0],[SUPPORT],precision,device)
    ev=Evaluator(g,TENSILE,precision=precision,device=device,search=s,kernel=kernel)
    b=ev.prepare_device(q,h,pair_capacity=1)
    b.launch()
    with pytest.raises(ValueError,match='fifth-power gradients require radius/support >= 1'):
        b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_fifth_power_hessian(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_tensile import tensile_hessian,tensile_polygon_hessian

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    axes=((0,0),(0,1),(1,1))
    requests=(*TENSILE,*(Request((0,0),d,profile='kernel_power5') for d in axes))
    gaps=np.r_[np.linspace(-.998,.998,103),0.,-.501,-.5,-.499,.499,.5,.501]
    for ratio in (1.,4.,16.):
        radius=ratio*SUPPORT
        positions=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        positions=np.vstack((center,positions,center+np.array([radius+1.125*SUPPORT,0.],dtype=precision)))
        if ratio==4.:
            oblique=center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision)
            positions=np.vstack((oblique,oblique,positions))
        supports=np.full(len(positions),SUPPORT,dtype=precision)
        if ratio==4.:
            supports[1]*=.875
        g,s,_,_,_,q,h=inputs([center],[radius],positions,supports,precision,device)
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        b=ev.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        expected=np.array([tensile_hessian(center,radius,x,z,192,kernel=kernel)
                           for x,z in zip(positions,supports)])
        reference=np.column_stack([expected[:,j,k] for j,k in axes])*supports[:,None].astype(float)**10
        actual=b.numpy()[:,2:].astype(float)*supports[:,None].astype(float)**10
        error=abs(actual-reference)/(1+abs(reference))
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,positions[worst[0]],worst[1],error[worst],actual[worst],reference[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        if kernel=='cubic':
            occupancy=Request((0,0),profile='kernel_power5')
            for bundle,offset in ((requests[2:],0),((occupancy,*requests),3)):
                check=Evaluator(g,bundle,kernel=kernel,precision=precision,device=device,search=s)
                extra=check.prepare_device(q,h,pair_capacity=len(q))
                extra.launch()
                extra.check()
                numerics=extra.numpy()[:,offset:].astype(float)*supports[:,None].astype(float)**10
                np.testing.assert_allclose(numerics,reference,rtol=budget,atol=budget)
        if ratio!=4.:
            continue
        mesh_error=[]
        for sides in (64,256,1024,4096):
            phi=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=tensile_polygon_hessian(edges,positions[0],SUPPORT,40,kernel=kernel)
            mesh_error.append(np.max(abs(estimate-expected[0]))*SUPPORT**10)
        assert np.all(np.array(mesh_error[1:])<.2*np.array(mesh_error[:-1]))
        stream=ev.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17)
        out,status=wp.empty_like(b.values),wp.zeros(1,dtype=int,device=device)
        bound=ev.bind_device(b.neighbors)
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            bound.launch(out=out,status=status)
            stream.launch()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(b.numpy(),out.numpy())
        np.testing.assert_array_equal(b.numpy(),stream.values.numpy())
        assert not b.pairs.capacity and not b.work.capacity

    radius=.375*SUPPORT
    g,s,_,_,_,q,h=inputs([center],[radius],[center],[SUPPORT],precision,device)
    ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
    b=ev.prepare_device(q,h,pair_capacity=1)
    b.launch()
    b.check()
    expected=tensile_hessian(center,radius,center,SUPPORT,160,kernel=kernel)
    truth=np.array([expected[j,k] for j,k in axes])*SUPPORT**10
    np.testing.assert_allclose(b.numpy()[0,2:].astype(float)*SUPPORT**10,truth,rtol=budget,atol=budget)

    if kernel=='w2':
        x=center+SUPPORT*.4*direction
        g,s,_,_,_,q,h=inputs([center],[radius],[x],[SUPPORT],precision,device)
        b=Evaluator(g,requests,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
        b.launch()
        with pytest.raises(ValueError,match='fifth-power Hessians require'):
            b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_fifth_power_scalar(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_gradient import nodes
    from warpSPHBoundaries.validation.disc_tensile import tensile_mass
    from warpSPHBoundaries.validation.disc_weighted import higher_profile

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    request=Request((0,0),profile='kernel_power5')
    gaps=np.r_[np.linspace(-.999,.999,121),-.5,.5,-.0234375,.0234375,0.,1.125]
    def reference(radius,point,h):
        return tensile_mass(center,radius,point,h,224,kernel=kernel)*h**8

    for ratio,h in ((1.,SUPPORT),(1.25,SUPPORT),(4.,SUPPORT),(16.,SUPPORT),(4.,.09375),(.375,SUPPORT)):
        radius=ratio*h
        sites=(center+h*(ratio+gaps[:,None])*direction).astype(precision)
        sites=np.vstack((center,sites)) if ratio>=1. else center[None]
        g,s,_,_,_,x,z=inputs([center],[radius],sites,np.full(len(sites),h,dtype=precision),precision,device)
        ev=Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=s)
        b=ev.prepare_device(x,z,pair_capacity=len(sites))
        b.launch()
        b.check()
        actual=b.numpy().ravel()*h**8
        expected=np.array([reference(radius,point,h) for point in sites])
        error=abs(actual-expected)/(1.+abs(expected))
        worst=int(np.argmax(error))
        assert error[worst]<=budget,(ratio,sites[worst],actual[worst],expected[worst],error[worst])
        if ratio>=1.:
            assert np.all(actual[:-1]>=0.) and actual[-1]==0.
            assert actual[1]>1.
        if ratio!=4. or h!=SUPPORT:
            continue

        # Inscribed meshes exercise the geometry error separately, using an
        # independent origin-anchored Green flux on each straight segment.
        fixed=(center+h*np.array([3.75,2.])).astype(precision)
        field=reference(radius,fixed,h)
        assert field>.05
        edge_node,edge_weight=nodes(24)
        radial_node,radial_weight=nodes(32)
        errors=[]
        for count in (64,256,1024,4096):
            angles=2*np.pi*np.arange(count)/count
            vertices=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edge=(vertices.astype(float)-fixed)/h
            side=np.roll(edge,-1,axis=0)-edge
            flux=0.
            for start in range(0,count,256):
                cap=slice(start,start+256)
                point=edge[cap,None,:]+.5*(1+edge_node)[None,:,None]*side[cap,None,:]
                norm=np.linalg.norm(point,axis=2)
                cap_radius=np.minimum(norm,1.)
                split=np.minimum(cap_radius,.5) if kernel=='cubic' else cap_radius
                half=.5*split
                radial=half[:,:,None]*(1+radial_node)
                w=higher_profile(radial,kernel)
                primitive=half*((radial*w**5)@radial_weight)
                if kernel=='cubic':
                    half=.5*(cap_radius-split)
                    radial=split[:,:,None]+half[:,:,None]*(1+radial_node)
                    w=higher_profile(radial,kernel)
                    primitive+=half*((radial*w**5)@radial_weight)
                normal=side[cap,::-1]*[1.,-1.]
                flux+=.5*np.sum(np.sum(edge[cap]*normal,axis=1)*((primitive/norm**2)@edge_weight))
            errors.append(abs(flux-field))
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))

        # The degree-zero value can share the resolved powered derivative action.
        mixed=Evaluator(g,(*TENSILE,request),kernel=kernel,precision=precision,device=device,search=s).bind_device(b.neighbors)
        out=wp.empty((len(sites),3),dtype=g.radii.dtype,device=device)
        status=wp.empty(1,dtype=int,device=device)
        mixed.launch(out=out,status=status)
        stream=ev.prepare_streamed_device(x,z,query_capacity=17,pair_capacity=17)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            mixed.launch(out=out,status=status)
            stream.launch()
        mixed.check()
        stream.check()
        np.testing.assert_allclose(out.numpy()[:,2]*h**8,expected,rtol=budget,atol=budget)
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())
        assert not b.work.capacity and not b.pairs.capacity


    g,s,_,_,_,x,z=inputs([center],[.375*SUPPORT],
                         [center+SUPPORT*np.array([.4375,.125],dtype=precision)],[SUPPORT],precision,device)
    small=Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=s)
    batch=small.prepare_device(x,z,pair_capacity=1)
    batch.launch()
    with pytest.raises(ValueError,match='fifth-power occupancy requires radius/support'):
        batch.check()

    # Exact standalone area does not bypass the radius diagnostic of a
    # mixed fifth-power request.
    g,s,_,_,_,x,z=inputs([center],[.0625*SUPPORT],[center],[SUPPORT],precision,device)
    area=Request((0,0),profile='support')
    b=Evaluator(g,(area,),precision=precision,device=device,search=s).prepare_device(x,z,pair_capacity=1)
    b.launch()
    b.check()
    assert b.numpy()[0,0]>0.
    mixed=Evaluator(g,(area,request),kernel=kernel,precision=precision,device=device,search=s)
    batch=mixed.prepare_device(x,z,pair_capacity=1)
    batch.launch()
    with pytest.raises(ValueError,match='radius/support'):
        batch.check()

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_fifth_power_first_weights(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.disc_tensile import tensile_first_weights

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    first=tuple(Request(alpha,profile='kernel_power5') for alpha in ((1,0),(0,1)))
    gradients=tuple(Request(alpha,(j,),profile='kernel_power5') for alpha in ((1,0),(0,1)) for j in (0,1))
    requests=(*first,*gradients)
    gaps=np.r_[np.linspace(-.999,.999,121),-.501,-.5,-.499,0.,.499,.5,.501,1.125]
    for ratio in (1.,1.25,4.,16.,.375):
        radius=ratio*SUPPORT
        x=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        x=np.vstack((center,x)) if ratio>=1. else center[None]
        supports=np.full(len(x),SUPPORT,dtype=precision)
        geometry,search,_,_,_,q,h=inputs([center],[radius],x,supports,precision,device)
        ev=Evaluator(geometry,requests,kernel=kernel,precision=precision,device=device,search=search)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        expected=[]
        for point in x:
            moment,covariance=tensile_first_weights(center,radius,point,SUPPORT,224,kernel=kernel)
            expected.append(np.r_[moment,covariance.ravel()])
        expected=np.array(expected)
        values=batch.numpy()
        scales=np.r_[np.full(2,SUPPORT**7),np.full(4,SUPPORT**8)]
        error=abs(values-expected)*scales/(1.+abs(expected)*scales)
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,x[worst[0]],worst[1],error[worst])
        if ratio>=1.:
            np.testing.assert_array_equal(values[-1],0.)
        np.testing.assert_array_equal(values[0,[0,1,3,4]],0.)
        assert not batch.pairs.capacity and not batch.work.capacity
        if ratio==4.:
            alone=Evaluator(geometry,first,kernel=kernel,precision=precision,device=device,search=search)
            bound=alone.bind_device(batch.neighbors)
            out=wp.empty((len(x),2),dtype=geometry.radii.dtype,device=device)
            status=wp.empty(1,dtype=int,device=device)
            bound.launch(out=out,status=status)
            bound.check()
            np.testing.assert_allclose(out.numpy()*SUPPORT**7,expected[:,:2]*SUPPORT**7,atol=budget,rtol=budget)



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_fifth_power_cross_weight(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_tensile import tensile_cross_weight,tensile_polygon_cross_weight

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    request=Request((1,1),profile='kernel_power5')
    for ratio in (1.,4.,16.):
        radius=ratio*SUPPORT
        gaps=np.r_[np.linspace(-.997,.997,117),-.501,-.5,-.499,.499,.5,.501]
        sites=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        axial=center+SUPPORT*np.array([ratio,0.],dtype=precision)
        empty=center+SUPPORT*(ratio+1.125)*direction
        sites=np.vstack((center,axial,np.asarray(empty,dtype=precision),sites))
        supports=np.full(len(sites),SUPPORT,dtype=precision)
        if ratio==4.:
            supports[-1]*=.875
        g,s,_,_,_,q,h=inputs([center],[radius],sites,supports,precision,device)
        evaluator=Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=s)
        b=evaluator.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        expected=np.array([tensile_cross_weight(center,radius,x,z,192,kernel=kernel)
                           for x,z in zip(sites,supports)])
        units=supports.astype(float)**6
        np.testing.assert_allclose(b.numpy().ravel()*units,expected*units,rtol=budget,atol=budget)
        np.testing.assert_array_equal(b.numpy()[:3],0.)
        if ratio!=4.:
            continue
        fixed=(center+SUPPORT*np.array([3.75,2.])).astype(precision)
        direct=tensile_cross_weight(center,radius,fixed,SUPPORT,192,kernel=kernel)
        mesh_errors=[]
        for sides in (32,128,512,2048):
            angle=np.linspace(0.,2*np.pi,sides,endpoint=False)
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            mesh=tensile_polygon_cross_weight(edges,fixed,SUPPORT,kernel=kernel)
            mesh_errors.append(abs(mesh-direct)*SUPPORT**6)
        assert np.all(np.array(mesh_errors[1:])<.3*np.array(mesh_errors[:-1]))
        stream=evaluator.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            stream.launch()
        stream.check()
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())
        assert not b.pairs.capacity and not b.work.capacity

    radius=.625*SUPPORT
    g,s,_,_,_,q,h=inputs([center],[radius],[center],[SUPPORT],precision,device)
    b=Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    b.launch()
    b.check()
    np.testing.assert_array_equal(b.numpy(),0.)
    g,s,_,_,_,q,h=inputs([center],[radius],[center+.375*SUPPORT*direction],[SUPPORT],precision,device)
    b=Evaluator(g,(request,),kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    b.launch()
    with pytest.raises(ValueError,match='fifth-power cross moments require radius/support >= 1'):
        b.check()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_disc_fifth_power_first_hessian(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_tensile import tensile_linear_hessian,tensile_polygon_linear_hessian

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    axes=tuple((a,i,j) for a in (0,1) for i,j in ((0,0),(0,1),(1,1)))
    requests=tuple(Request((1,0) if a==0 else (0,1),(i,j),profile='kernel_power5') for a,i,j in axes)
    for ratio in (1.,4.,16.):
        radius=ratio*SUPPORT
        gaps=np.r_[np.linspace(-.995,.995,89),-.501,-.5,-.499,.499,.5,.501]
        sites=(center+SUPPORT*(ratio+gaps[:,None])*direction).astype(precision)
        sites=np.vstack((center,center+SUPPORT*np.array([ratio+1.125,0.],dtype=precision),sites))
        supports=np.full(len(sites),SUPPORT,dtype=precision)
        if ratio==4.:
            supports[-1]*=.875
        g,s,_,_,_,q,h=inputs([center],[radius],sites,supports,precision,device)
        evaluator=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        b=evaluator.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        truth=np.array([tensile_linear_hessian(center,radius,x,z,192,kernel=kernel)
                        for x,z in zip(sites,supports)])
        reference=np.column_stack([truth[:,a,i,j] for a,i,j in axes])*supports[:,None].astype(float)**9
        actual=b.numpy().astype(float)*supports[:,None].astype(float)**9
        error=abs(actual-reference)/(1.+abs(reference))
        worst=np.unravel_index(np.argmax(error),error.shape)
        assert error[worst]<=budget,(ratio,sites[worst[0]],axes[worst[1]],error[worst],actual[worst],reference[worst])
        np.testing.assert_array_equal(actual[:2],0.)
        assert not b.work.capacity and not b.pairs.capacity
        if ratio!=4.:
            continue
        physical=(center+SUPPORT*np.array([3.75,2.])).astype(precision)
        truth=tensile_linear_hessian(center,radius,physical,SUPPORT,192,kernel=kernel)
        errors=[]
        for sides in (64,256,1024,4096):
            angle=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            mesh=tensile_polygon_linear_hessian(edges,physical,SUPPORT,kernel=kernel)
            errors.append(np.max(abs(mesh-truth))*SUPPORT**9)
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))
        stream=evaluator.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17)
        out,status=wp.empty_like(b.values),wp.zeros(1,dtype=int,device=device)
        bound=evaluator.bind_device(b.neighbors)
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            bound.launch(out=out,status=status)
            stream.launch()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(out.numpy(),b.numpy())
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())

    radius=.625*SUPPORT
    g,s,_,_,_,q,h=inputs([center],[radius],[center],[SUPPORT],precision,device)
    b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    b.launch()
    b.check()
    np.testing.assert_array_equal(b.numpy(),0.)
    g,s,_,_,_,q,h=inputs([center],[radius],[center+.375*SUPPORT*direction],[SUPPORT],precision,device)
    b=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    b.launch()
    with pytest.raises(ValueError,match='fifth-power first moments require radius/support >= 1'):
        b.check()
