"""Regularized C2 Morris scalar on both sides of a resolved disc."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import MASS,OBLIQUE_LATTICE,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,Request
from warpSPHBoundaries.validation.disc_morris import morris_polygon,morris_scalar


MORRIS=Request((0,0),profile='viscosity_morris')


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_morris_resolved(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        away=np.linspace(.032,.999,173)
        gaps=np.r_[-away,away,.03125,.25,.49999,.5,.9998]
        positions=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        positions[-5]=center+np.array([(ratio+.03125)*SUPPORT,0.],dtype=precision)
        positions=np.vstack((center,positions,center+np.array([radius+SUPPORT,0.],dtype=precision)))
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,(MASS,MORRIS),precision=precision,device=device,search=s)
        b=e.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,1]
        truth=np.array([morris_scalar(center,radius,p,SUPPORT,192) for p in positions])
        scaled=abs(actual-truth)*SUPPORT**2/(1+abs(truth)*SUPPORT**2)
        worst=int(np.argmax(scaled))
        assert scaled[worst]<=budget,(ratio,positions[worst],actual[worst],truth[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        assert np.all(actual[:-1]<0.)
        np.testing.assert_allclose(actual[-2],truth[-2],rtol=budget,atol=0.)
        if ratio!=4.:
            continue
        mesh_error=[]
        for sides in (64,256,1024,4096):
            angles=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=morris_polygon(edges,positions[0].astype(float),SUPPORT,32)
            mesh_error.append(abs(estimate-truth[0])/abs(truth[0]))
        assert np.all(np.array(mesh_error[1:])<.18*np.array(mesh_error[:-1]))
        slip=np.array([.375,-.5])
        physical_scale=2*.0625*.875
        acceleration=physical_scale*actual[0]*slip
        np.testing.assert_allclose(acceleration,physical_scale*truth[0]*slip,rtol=budget,atol=0.)
        assert acceleration@slip<0.
        bound=e.bind_device(b.neighbors)
        stream=e.prepare_streamed_device(q,h,query_capacity=7,pair_capacity=7)
        target,status=wp.empty_like(b.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=target,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            bound.launch(out=target,status=status)
            stream.launch()
        b.check()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(b.numpy(),target.numpy())
        np.testing.assert_array_equal(b.numpy(),stream.values.numpy())
        assert not b.work.capacity and not b.pairs.capacity

    for ratio,d in ((.5,0.),(.5,.75),(4.,3.984375),(4.,4.015625)):
        query=center+np.array([d*SUPPORT,0.],dtype=precision)
        g,s,_,_,_,q,h=inputs([center],[ratio*SUPPORT],[query],[SUPPORT],precision,device)
        b=Evaluator(g,(MORRIS,),precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
        b.launch()
        b.check()
        expected=morris_scalar(center,ratio*SUPPORT,query,SUPPORT,192)
        np.testing.assert_allclose(b.numpy()[0,0],expected,rtol=budget,atol=0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_disc_morris_through_authored_wall(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    delta=np.geomspace(.00001,.032,24)
    gaps=np.r_[-delta,0.,delta]
    for ratio in (1.,1.25,2.,4.,5.,8.,16.):
        radius=ratio*SUPPORT
        positions=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        if ratio==4.:
            lattice=np.array([[12,10.5],[16,1],[16,0]],dtype=precision)
            positions=np.vstack((center+SPACING*lattice,positions))
        if ratio==5.:
            positions=np.vstack((center+SUPPORT*np.array([4.,3.],dtype=precision),positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,(MASS,MORRIS),precision=precision,device=device,search=s)
        b=ev.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,1]
        expected=np.array([morris_scalar(center,radius,p,SUPPORT,224) for p in positions])
        np.testing.assert_allclose(actual,expected,rtol=budget,atol=0.)
        assert np.all(actual<0.)
        if ratio!=4.:
            continue
        stream=ev.prepare_streamed_device(q,h,query_capacity=11,pair_capacity=11)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            stream.launch()
        b.check()
        stream.check()
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())
        assert not b.work.capacity and not b.pairs.capacity
        errors=[]
        for sides in (64,256,1024,4096):
            phi=2*np.pi*np.arange(sides)/sides
            x=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((x,np.roll(x,-1,axis=0)),axis=1)
            fine=morris_polygon(edges,positions[0].astype(float),SUPPORT,32)
            errors.append(abs(fine-expected[0])/abs(expected[0]))
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_small_disc_morris_complete_and_clipped(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    offset=np.r_[0.,np.geomspace(.0002,.032,17)]
    for ratio in (.125,.147,.25,.375,.5,.625,.875,.975,.999):
        radius=np.asarray(ratio*SUPPORT,dtype=precision)
        radial=np.r_[0.,np.geomspace(.0001,.1,18),np.linspace(.1,ratio+.999,150),
                     ratio-offset,ratio+offset,1.-ratio,np.sqrt(1.-ratio**2),
                     ratio+1.-np.geomspace(.0002,.01,11)]
        positions=(center+SUPPORT*radial[:,None]*direction).astype(precision)
        if ratio in (.375,.625):
            site=np.array([7,3] if ratio==.375 else [10,6],dtype=precision)
            positions=np.vstack((center+(SUPPORT/16)*site,positions))
        positions=np.vstack((positions,center+np.array([radius+SUPPORT+SPACING,0.],dtype=precision)))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,(MASS,MORRIS),precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()[:,1]
        expected=np.array([morris_scalar(center,radius,p,SUPPORT,224) for p in positions])
        scaled=abs(actual-expected)*SUPPORT**2/(1.+abs(expected)*SUPPORT**2)
        worst=int(np.argmax(scaled))
        assert scaled[worst]<=budget,(ratio,positions[worst],actual[worst],expected[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        assert np.all(actual[:-1]<0.)
        if ratio not in (.375,.625):
            continue
        np.testing.assert_allclose(actual[0],expected[0],rtol=budget,atol=0.)
        stream=ev.prepare_streamed_device(q,h,query_capacity=13,pair_capacity=13)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch()
            stream.launch()
        stream.check()
        np.testing.assert_array_equal(stream.values.numpy(),batch.numpy())
        assert not batch.work.capacity and not batch.pairs.capacity
        mesh_error=[]
        for count in (64,256,1024,4096):
            phi=2*np.pi*np.arange(count)/count
            x=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((x,np.roll(x,-1,axis=0)),axis=1)
            fine=morris_polygon(edges,positions[0].astype(float),SUPPORT,32)
            mesh_error.append(abs(fine-expected[0])/abs(expected[0]))
        assert np.all(np.array(mesh_error[1:])<.2*np.array(mesh_error[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_morris_cartesian_first_moment(device,precision,budget,monkeypatch):
    from warpSPHBoundaries.validation.disc_morris import morris_first,morris_first_polygon

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    first=tuple(Request(a,profile='viscosity_morris') for a in ((1,0),(0,1)))
    for ratio in (.125,.25,.375,.5,.625,.875,.999,1.,4.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[0.,np.geomspace(.0001,.1,11),np.linspace(.1,ratio+.999,93),
                      ratio+np.array([-.032,-.024,-.02,0.,.02,.024,.032])]
        offsets=np.r_[offsets,ratio+1.125]
        positions=(center+offsets[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        requests=(*first,MORRIS,MASS) if ratio in (.375,4.) else first
        e=Evaluator(g,requests,precision=precision,device=device,search=s)
        b=e.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,:2]
        truth=np.array([morris_first(center,radius,p,SUPPORT,192) for p in positions])
        scaled=abs(actual-truth)*SUPPORT/(1+abs(truth)*SUPPORT)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,positions[worst[0]],actual[worst],truth[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        if ratio!=4.:
            continue
        assert (actual[0]@(center-positions[0]))<0.
        # Use the rigid rotation rate from warpSPH's Taylor-Couette case.
        # The projected/Morris closure remains a downstream choice.
        angular_velocity=1.
        J=np.array([[0.,-1.],[1.,0.]])
        fluid=np.array([.03125,.125])
        wall_at_query=angular_velocity*(J@(positions[0]-center))
        scalar=morris_scalar(center,radius,positions[0],SUPPORT,224)
        traction=b.numpy()[0,2]*(fluid-wall_at_query)-angular_velocity*J@actual[0]
        expected=scalar*(fluid-wall_at_query)-angular_velocity*J@truth[0]
        assert np.linalg.norm(angular_velocity*J@truth[0])>1.
        np.testing.assert_allclose(traction*SUPPORT**2,expected*SUPPORT**2,
                                   rtol=budget,atol=budget)
        mesh_error=[]
        for sides in (64,256,1024,4096):
            angle=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=morris_first_polygon(edges,positions[0].astype(float),SUPPORT,32)
            mesh_error.append(np.max(abs(estimate-truth[0])))
        assert np.all(np.array(mesh_error[1:])<.18*np.array(mesh_error[:-1]))
        stream=e.prepare_streamed_device(q,h,query_capacity=32,pair_capacity=32)
        bound=e.bind_device(b.neighbors)
        output,status=wp.empty_like(b.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=output,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            bound.launch(out=output,status=status)
            stream.launch()
        bound.check()
        b.check()
        stream.check()
        np.testing.assert_array_equal(output.numpy(),b.numpy())
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())
        assert not b.pairs.capacity and not b.work.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_morris_cartesian_second_moment(device,precision,budget,monkeypatch):
    from warpSPHBoundaries.validation.disc_morris import morris_second,morris_second_polygon

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    axes=((0,0),(0,1),(1,1))
    requests=(MORRIS,*(Request(a,profile='viscosity_morris')
                       for a in ((1,0),(0,1),(2,0),(1,1),(0,2))))
    for ratio in (.125,.25,.375,.5,.625,.875,.999,1.,4.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[0.,np.geomspace(.0001,.1,12),np.linspace(.1,ratio+.999,93),
                      ratio+np.array([-.032,-.024,-.02,0.,.02,.024,.032]),ratio+1.125]
        positions=(center+offsets[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,requests,precision=precision,device=device,search=s)
        b=e.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,3:]
        tensors=np.array([morris_second(center,radius,p,SUPPORT,192) for p in positions])
        truth=np.column_stack([tensors[:,i,j] for i,j in axes])
        scaled=abs(actual-truth)/(1+abs(truth))
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,positions[worst[0]],actual[worst],truth[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        assert np.all(np.linalg.eigvalsh(tensors)<=0.)

        if ratio!=4.:
            continue
        errors=[]
        for sides in (64,256,1024,4096):
            angle=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=morris_second_polygon(edges,positions[0].astype(float),SUPPORT,32)
            errors.append(np.max(abs(estimate-tensors[0])))
        assert np.all(np.array(errors[1:])<.18*np.array(errors[:-1]))
        bound=e.bind_device(b.neighbors)
        stream=e.prepare_streamed_device(q,h,query_capacity=31,pair_capacity=31)
        out,status=wp.empty_like(b.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            b.launch()
            bound.launch(out=out,status=status)
            stream.launch()
        bound.check()
        b.check()
        stream.check()
        np.testing.assert_array_equal(out.numpy(),b.numpy())
        np.testing.assert_array_equal(stream.values.numpy(),b.numpy())
        assert not b.pairs.capacity and not b.work.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_resolved_higher_morris_scalar(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    gaps=np.r_[np.linspace(-.999,.999,132),0.,-.501,-.5,-.499,.499,.5,.501,-.03125,.03125]
    for ratio in (1.,1.25,4.,16.):
        radius=ratio*SUPPORT
        positions=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        positions=np.vstack((center,positions,center+np.array([radius+1.125*SUPPORT,0.],dtype=precision)))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        requests=(MORRIS,MASS) if ratio==4. else (MORRIS,)
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        b=ev.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,0]
        expected=np.array([morris_scalar(center,radius,p,SUPPORT,224,kernel=kernel) for p in positions])
        scaled=abs(actual-expected)*SUPPORT**2/(1+abs(expected)*SUPPORT**2)
        worst=int(np.argmax(scaled))
        assert scaled[worst]<=budget,(ratio,positions[worst],actual[worst],expected[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        assert np.all(actual[1:-1]<0.)
        if ratio!=4.:
            continue
        error=[]
        for sides in (64,256,1024,4096):
            angles=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            fine=morris_polygon(edges,positions[1].astype(float),SUPPORT,32,kernel=kernel)
            error.append(abs(fine-expected[1])*SUPPORT**2)
        assert np.all(np.array(error[1:])<.18*np.array(error[:-1]))

    for ratio in (.125,.25,.375,.5,.625,.875,.999):
        radius=ratio*SUPPORT
        distances=np.r_[0.,np.geomspace(.0001,.1,12),np.linspace(.1,ratio+.998,122),
                        ratio,1.-ratio,np.sqrt(1.-ratio**2),ratio+1.125]
        positions=(center+distances[:,None]*SUPPORT*direction).astype(precision)
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        b=Evaluator(g,(MORRIS,MASS),kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,0]*SUPPORT**2
        expected=np.array([morris_scalar(center,radius,p,SUPPORT,224,kernel=kernel)*SUPPORT**2 for p in positions])
        scaled=abs(actual-expected)/(1+abs(expected))
        worst=int(np.argmax(scaled))
        assert scaled[worst]<=budget,(ratio,positions[worst],actual[worst],expected[worst],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_weighted_higher_morris_cartesian(device,precision,budget,kernel):
    from warpSPHBoundaries.fluxbridge import monomials
    from warpSPHBoundaries.validation.disc_morris import (
        morris_first,morris_first_polygon,morris_second,morris_second_polygon,
    )

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    requests=tuple(Request(alpha,profile='viscosity_morris') for alpha in monomials(2,2))
    axes=((0,0),(0,1),(1,1))
    scale=np.array([SUPPORT**2,SUPPORT,SUPPORT,1.,1.,1.])
    for ratio in (.125,.25,.375,.5,.625,.875,.999,1.,1.25,4.,16.):
        radius=ratio*SUPPORT
        distances=np.r_[0.,np.geomspace(.0001,.1,12),np.linspace(.1,ratio+.998,110),
                        ratio,ratio-.03125,ratio+.03125,abs(1.-ratio),ratio+1.125]
        positions=(center+distances[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            positions=np.vstack((center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision),positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        expected=[]
        for point in positions:
            first=morris_first(center,radius,point,SUPPORT,224,kernel=kernel)
            second=morris_second(center,radius,point,SUPPORT,224,kernel=kernel)
            expected.append([morris_scalar(center,radius,point,SUPPORT,224,kernel=kernel),
                             *first,*(second[i,j] for i,j in axes)])
        expected=np.array(expected)
        scaled=abs(actual-expected)*scale/(1+abs(expected)*scale)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,positions[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        if ratio!=4.:
            continue
        for selected in (slice(1,3),slice(3,6)):
            standalone=Evaluator(g,requests[selected],kernel=kernel,precision=precision,device=device,search=s)
            single=standalone.bind_device(batch.neighbors)
            single_out=wp.empty((len(q),len(requests[selected])),dtype=g.radii.dtype,device=device)
            single_status=wp.empty(1,dtype=int,device=device)
            single.launch(out=single_out,status=single_status)
            single.check()
            np.testing.assert_allclose(single_out.numpy()*scale[selected],expected[:,selected]*scale[selected],
                                       rtol=budget,atol=budget)
        # Mesh refinement changes only the geometry at the physical oblique site.
        mesh_errors=[]
        for sides in (64,256,1024):
            angle=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            weighted=morris_first_polygon(edges,positions[0],SUPPORT,32,kernel=kernel)
            tensor=morris_second_polygon(edges,positions[0],SUPPORT,32,kernel=kernel)
            mesh=np.array([morris_polygon(edges,positions[0],SUPPORT,32,kernel=kernel),
                           *weighted,*(tensor[i,j] for i,j in axes)])
            mesh_errors.append(max(abs(mesh-expected[0])*scale))
        assert np.all(np.array(mesh_errors[1:])<.2*np.array(mesh_errors[:-1]))
        bound=ev.bind_device(batch.neighbors)
        out,status=wp.empty_like(batch.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=out,status=status)
        stream=ev.prepare_streamed_device(q,h,query_capacity=23,pair_capacity=23)
        stream.launch()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(actual,out.numpy())
        np.testing.assert_array_equal(actual,stream.values.numpy())
        assert not batch.work.capacity and not batch.pairs.capacity


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_morris_public_geometry_parity(device,precision,budget):
    from test_polygon_domain import prepare
    from test_triangle_primals import geometry,inputs as triangle_inputs
    from warpSPHBoundaries.fluxbridge import monomials
    from warpSPHBoundaries.validation.disc_morris import morris_first,morris_second

    center=np.array([.125,-.25],dtype=precision)
    radius=4.*SUPPORT
    point=(center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision)).astype(precision)
    positions=point[None]
    support=np.array([SUPPORT],dtype=precision)
    axes=((0,0),(0,1),(1,1))
    requests=tuple(Request(a,profile='viscosity_morris') for a in monomials(2,2))
    scales=np.array([SUPPORT**2,SUPPORT,SUPPORT,1.,1.,1.])
    second=morris_second(center,radius,point,SUPPORT,224)
    exact=np.array([morris_scalar(center,radius,point,SUPPORT,224),
                    *morris_first(center,radius,point,SUPPORT,224),
                    *(second[i,j] for i,j in axes)])
    g,s,_,_,_,q,h=inputs([center],[radius],positions,support,precision,device)
    circle=Evaluator(g,requests,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=1)
    circle.launch();circle.check()
    actual=circle.numpy()[0]
    np.testing.assert_allclose(actual*scales,exact*scales,rtol=budget,atol=budget)
    previous=float('inf')
    for sides in (24,96,384):
        angle=np.arange(sides)*2*np.pi/sides
        vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
        edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
        polygon,*_=prepare(edges,positions,support,requests,precision,device)
        polygon.launch();polygon.check()
        g=geometry(np.concatenate((np.broadcast_to(center,(sides,1,2)),edges),axis=1),precision,device)
        s,q,h,_=triangle_inputs(g,positions,support)
        triangles=Evaluator(g,requests,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=sides)
        triangles.launch();triangles.check()
        mesh=polygon.numpy()[0].astype(float)
        np.testing.assert_allclose(triangles.numpy()[0]*scales,mesh*scales,rtol=budget,atol=budget)
        error=np.max(abs(mesh-exact)*scales)
        assert error<.2*previous
        previous=error
