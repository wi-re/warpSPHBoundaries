"""Raw C2 projected viscosity on both sides of a resolved circle."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import MASS,OBLIQUE_LATTICE,RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,Request
from warpSPHBoundaries.validation.disc_alpha import alpha_polygon,alpha_tensor


ALPHA=tuple(Request(a,profile='viscosity_alpha') for a in ((2,0),(1,1),(0,2)))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_resolved_disc_projected_viscosity(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        gaps=np.r_[np.linspace(-.999,.999,233),-.75,-.45,-.375,.375,.45,.75,.25]
        positions=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        positions=np.vstack((center,center+np.array([radius,0],dtype=precision),positions,
                             center+np.array([radius+SUPPORT,0],dtype=precision)))
        if ratio==4.:
            positions=np.vstack((center+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING,positions))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        e=Evaluator(g,(MASS,*ALPHA),precision=precision,device=device,search=s)
        b=e.prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        actual=b.numpy()[:,1:]
        reference=np.array([alpha_tensor(center,radius,p,SUPPORT,176) for p in positions])
        truth=reference[:,(0,0,1),(0,1,1)]
        scaled=abs(actual-truth)*SUPPORT**2/(1+abs(truth)*SUPPORT**2)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget, (ratio,positions[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        if ratio!=4.:
            continue
        np.testing.assert_allclose(actual[0],truth[0],rtol=budget,atol=0.)
        mesh_errors=[]
        for sides in (64,256,1024,4096):
            angles=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            tensor=alpha_polygon(edges,positions[0].astype(float),SUPPORT,32)
            mesh_errors.append(np.linalg.norm(tensor-reference[0])/np.linalg.norm(reference[0]))
        assert np.all(np.array(mesh_errors[1:])<.18*np.array(mesh_errors[:-1]))
        n=(positions[0].astype(float)-center)/np.linalg.norm(positions[0].astype(float)-center)
        fluid=np.array([.375,-.5])
        slip=2*np.dot(fluid,n)*n
        tensor=np.array([[actual[0,0],actual[0,1]],[actual[0,1],actual[0,2]]])
        acceleration=(8*.0625*.875/1.25)*(tensor@slip)
        expected=(8*.0625*.875/1.25)*(reference[0]@slip)
        np.testing.assert_allclose(acceleration,expected,rtol=budget,atol=0.)
        assert acceleration@fluid<0.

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

    for ratio,d in ((.5,0.),(.5,.75),(.5,.125)):
        query=center+np.array([d*SUPPORT,0.],dtype=precision)
        g,s,_,_,_,q,h=inputs([center],[ratio*SUPPORT],[query],[SUPPORT],precision,device)
        ev=Evaluator(g,ALPHA,precision=precision,device=device,search=s)
        b=ev.prepare_device(q,h,pair_capacity=1)
        b.launch()
        b.check()
        expected=alpha_tensor(center,ratio*SUPPORT,query,SUPPORT,176)
        np.testing.assert_allclose(b.numpy()[0]*SUPPORT**2,expected[(0,0,1),(0,1,1)]*SUPPORT**2,
                                   rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_small_disc_projected_viscosity(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (.125,.147,.25,.375,.5,.625,.875,.975,.999):
        radius=np.asarray(ratio*SUPPORT,dtype=precision)
        radial=np.r_[0.,np.geomspace(.0001,.1,18),np.linspace(.1,ratio+.999,143),
                     ratio,ratio+.03125,ratio-.03125,1.-ratio,np.sqrt(1.-ratio**2),
                     ratio+1.-np.geomspace(.0002,.01,11)]
        positions=(center+SUPPORT*radial[:,None]*direction).astype(precision)
        if ratio in (.375,.625):
            site=np.array([7,3] if ratio==.375 else [10,6],dtype=precision)
            positions=np.vstack((center+(SUPPORT/16)*site,positions))
        positions=np.vstack((positions,center+np.array([radius+SUPPORT+SPACING,0.],dtype=precision)))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,(MASS,*ALPHA),precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()[:,1:]
        reference=np.array([alpha_tensor(center,radius,p,SUPPORT,224) for p in positions])
        truth=reference[:,(0,0,1),(0,1,1)]
        scaled=abs(actual-truth)*SUPPORT**2/(1.+abs(truth)*SUPPORT**2)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,positions[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)
        if ratio not in (.375,.625):
            continue
        np.testing.assert_allclose(actual[0],truth[0],rtol=budget,atol=0.)
        stream=ev.prepare_streamed_device(q,h,query_capacity=11,pair_capacity=11)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch()
            stream.launch()
        stream.check()
        np.testing.assert_array_equal(stream.values.numpy(),batch.numpy())
        assert not batch.work.capacity and not batch.pairs.capacity
        error=[]
        for sides in (64,256,1024,4096):
            phi=2*np.pi*np.arange(sides)/sides
            x=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((x,np.roll(x,-1,axis=0)),axis=1)
            fine=alpha_polygon(edges,positions[0].astype(float),SUPPORT,32)
            error.append(np.linalg.norm(fine-reference[0])/np.linalg.norm(reference[0]))
        assert np.all(np.array(error[1:])<.2*np.array(error[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6','cubic'))
def test_resolved_weighted_projected_tensor(device,precision,budget,kernel,monkeypatch):
    from warpSPHBoundaries.validation.disc_alpha import alpha_cartesian,alpha_cartesian_polygon,alpha_fixed_distance

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    requests=(*ALPHA,*(Request((n-i,i),profile='viscosity_alpha') for n in (3,4) for i in range(n+1)))
    gaps=np.r_[np.linspace(-.998,.998,103),0.,-.03125,.03125,.5,-.5]
    for ratio in (1.,1.25,4.,16.):
        radius=ratio*SUPPORT
        sites=(center+(ratio+gaps[:,None])*SUPPORT*direction).astype(precision)
        sites=np.vstack((center,sites,center+np.array([radius+1.125*SUPPORT,0.],dtype=precision)))
        if ratio==4.:
            sites=np.vstack((sites,center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision)))
        g,s,_,_,_,q,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        expected=np.array([np.concatenate([alpha_cartesian(center,radius,x,SUPPORT,n,192,kernel=kernel)
                                           for n in (2,3,4)]) for x in sites])
        scale=np.r_[np.full(3,SUPPORT**2),np.full(4,SUPPORT),np.ones(5)]
        scaled=abs(actual-expected)*scale/(1+abs(expected)*scale)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,sites[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[-2 if ratio==4. else -1],0.)
        np.testing.assert_allclose(actual[0],expected[0],rtol=budget,atol=budget)

        if ratio!=4.:
            continue
        # Contract the same fixed-frame wall-distance powers as the quadratic
        # projected-viscosity closure. The supplied normal is fixed at this site.
        def matrix(row):
            return np.array([[row[0],row[1]],[row[1],row[2]]])
        displacement=sites[-1].astype(float)-center
        distance=np.linalg.norm(displacement)
        nx,ny=displacement/distance
        delta=distance-radius
        row=actual[-1]
        T0=matrix(row[:3])
        Y=nx*matrix(row[3:6])+ny*matrix(row[4:7])
        YY=nx**2*matrix(row[7:10])+2*nx*ny*matrix(row[8:11])+ny**2*matrix(row[9:12])
        T1=delta*T0+Y
        T2=delta**2*T0+2*delta*Y+YY
        reference=alpha_fixed_distance(center,radius,sites[-1],SUPPORT,224,kernel=kernel)
        unit=np.array([SUPPORT**2,SUPPORT,1.])[:,None,None]
        np.testing.assert_allclose(np.array([T0,T1,T2])*unit,reference*unit,rtol=budget,atol=budget)
        assert np.max(abs(T2))>.002
        mesh_error=[]
        for sides in (64,256,1024,4096):
            angles=np.arange(sides)*2*np.pi/sides
            vertices=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=np.concatenate([alpha_cartesian_polygon(edges,sites[-1],SUPPORT,n,32,kernel=kernel)
                                     for n in (2,3,4)])
            mesh_error.append(np.max(abs(estimate-expected[-1])*scale))
        assert np.all(np.array(mesh_error[1:])<.18*np.array(mesh_error[:-1]))
        bound=ev.bind_device(batch.neighbors)
        stream=ev.prepare_streamed_device(q,h,query_capacity=17,pair_capacity=17)
        out,status=wp.empty_like(batch.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            batch.launch()
            bound.launch(out=out,status=status)
            stream.launch()
        batch.check()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(batch.numpy(),out.numpy())
        np.testing.assert_array_equal(batch.numpy(),stream.values.numpy())
        assert not batch.work.capacity and not batch.pairs.capacity

    for ratio in (.125,.25,.375,.5,.625,.875,.999):
        radius=ratio*SUPPORT
        distances=np.r_[0.,np.geomspace(.0001,.1,12),np.linspace(.1,ratio+.998,94),
                        ratio,1.-ratio,np.sqrt(1.-ratio**2),ratio+1.125]
        sites=(center+distances[:,None]*SUPPORT*direction).astype(precision)
        g,s,_,_,_,q,h=inputs([center],[radius],sites,np.full(len(sites),SUPPORT,dtype=precision),
                             precision,device)
        batch=Evaluator(g,requests,kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        expected=np.array([np.concatenate([alpha_cartesian(center,radius,x,SUPPORT,n,192,kernel=kernel)
                                           for n in (2,3,4)]) for x in sites])
        scaled=abs(actual-expected)*scale/(1+abs(expected)*scale)
        worst=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[worst]<=budget,(ratio,sites[worst[0]],worst[1],scaled[worst])
        np.testing.assert_array_equal(actual[-1],0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_higher_projected_tensor(device,precision,budget,kernel):
    from warpSPHBoundaries.validation.disc_alpha import alpha_cartesian,alpha_cartesian_polygon

    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (.125,.375,.625,.875,1.,4.,16.):
        radius=ratio*SUPPORT
        distances=np.r_[0.,np.geomspace(.0001,.1,10),np.linspace(.1,ratio+.997,91),
                        ratio,ratio+1.125]
        if ratio>=1.:
            offsets=np.r_[np.linspace(-.999,.999,115),-.501,-.5,-.499,.499,.5,.501]
            distances=np.r_[distances,ratio+offsets]
        sites=(center+distances[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            oblique=center+SPACING*np.array(OBLIQUE_LATTICE,dtype=precision)
            sites=np.vstack((oblique,oblique,sites))
        supports=np.full(len(sites),SUPPORT,dtype=precision)
        if ratio==4.:
            supports[1]*=.875
        g,s,_,_,_,q,h=inputs([center],[radius],sites,supports,precision,device)
        batch=Evaluator(g,(*ALPHA,MASS),kernel=kernel,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        truth=np.array([alpha_cartesian(center,radius,x,z,2,192,kernel=kernel)
                        for x,z in zip(sites,supports)])
        actual=batch.numpy()[:,:3]
        units=supports[:,None]**2
        scaled=abs(actual-truth)*units/(1.+abs(truth)*units)
        index=np.unravel_index(np.argmax(scaled),scaled.shape)
        assert scaled[index]<=budget,(ratio,sites[index[0]],index[1],scaled[index])
        if ratio!=4.:
            continue
        slip=np.array([.375,-.5])
        a=actual[0]
        damp=np.array([[a[0],a[1]],[a[1],a[2]]])@slip
        assert slip@damp<-1.
        errors=[]
        for sides in (64,256,1024,4096):
            phi=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            estimate=alpha_cartesian_polygon(edges,sites[0],SUPPORT,2,40,kernel=kernel)
            errors.append(np.max(abs(estimate-truth[0]))*SUPPORT**2)
        assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1]))
