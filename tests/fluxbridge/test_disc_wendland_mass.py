"""Stable split-arc C4/C6 mass on resolved discs."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import GRADIENT,MASS,OBLIQUE_LATTICE,SPACING,SUPPORT
from test_disc_hessian import HESSIAN
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,disc_hessian,disc_mass,polygon_mass


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6'))
def test_resolved_wendland_mass(device,precision,budget,kernel,monkeypatch):
    c=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[np.linspace(ratio-1,ratio+1,201,endpoint=False),ratio-.2664,
                      ratio+.34375,ratio+.5625,ratio+1.-np.geomspace(.003,.25,25),0.]
        q=(c+offsets[:,None]*SUPPORT*direction).astype(precision)
        site=c+np.array(OBLIQUE_LATTICE,dtype=precision)*SPACING
        if ratio==4.:
            q=np.vstack((site,q))
        q=np.vstack((q,c+np.array([radius+SUPPORT,0],dtype=precision)))
        h=np.full(len(q),SUPPORT,dtype=precision)
        g,s,_,_,_,x,z=inputs([c],[radius],q,h,precision,device)
        e=Evaluator(g,(MASS,),kernel=kernel,precision=precision,device=device,search=s)
        batch=e.prepare_device(x,z,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()[:,0]
        truth=np.array([disc_mass(c,radius,point,SUPPORT,176,kernel=kernel) for point in q])
        exterior=(np.linalg.norm(q.astype(float)-c,axis=1)>radius)&(truth>0.)
        np.testing.assert_allclose(actual,truth,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[exterior],truth[exterior],rtol=budget,atol=0.)
        assert actual[-2]==1. and actual[-1]==0.
        if ratio!=4.:
            continue
        errors=[]
        for sides in (64,256,1024,4096):
            theta=2*np.pi*np.arange(sides)/sides
            vertices=(c+radius*np.column_stack((np.cos(theta),np.sin(theta)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            polygon=polygon_mass(edges,site.astype(float),SUPPORT,32,kernel=kernel)
            errors.append(abs(polygon-truth[0])/truth[0])
        assert np.all(np.array(errors[1:])<.18*np.array(errors[:-1]))
        assert actual[0]>0.

        jet=Evaluator(g,(MASS,*GRADIENT,*HESSIAN),kernel=kernel,precision=precision,device=device,search=s)
        mixed=jet.prepare_device(x,z,pair_capacity=len(q))
        bound=jet.bind_device(mixed.neighbors)
        stream=jet.prepare_streamed_device(x,z,query_capacity=7,pair_capacity=7)
        out,status=wp.empty_like(mixed.values),wp.zeros(1,dtype=int,device=device)
        mixed.launch()
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            mixed.launch()
            bound.launch(out=out,status=status)
            stream.launch()
        mixed.check()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(mixed.numpy()[:,0],actual)
        np.testing.assert_array_equal(mixed.numpy(),out.numpy())
        np.testing.assert_array_equal(mixed.numpy(),stream.values.numpy())
        assert not mixed.pairs.capacity and not mixed.work.capacity

    for radius in (.125*SUPPORT,.5*SUPPORT,.875*SUPPORT):
        g,s,_,_,_,x,z=inputs([c],[radius],[c],[SUPPORT],precision,device)
        batch=Evaluator(g,(MASS,),kernel=kernel,precision=precision,device=device,search=s
                        ).prepare_device(x,z,pair_capacity=1)
        batch.launch()
        batch.check()
        np.testing.assert_allclose(batch.numpy()[0,0],disc_mass(c,radius,c,SUPPORT,176,kernel=kernel),rtol=budget,atol=0.)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6'))
def test_small_short_arc_wendland_mass_and_jet(device,precision,budget,kernel):
    c=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (.125,.375,.625,.875):
        radius=ratio*SUPPORT
        start=max(np.sqrt(1.-ratio*ratio)+.002,1.-.28*ratio)
        distances=np.linspace(start,ratio+.999,103)
        distances=distances[(1-abs(distances-ratio))<1.28*np.minimum(ratio,distances)]
        q=(c+distances[:,None]*SUPPORT*direction).astype(precision)
        site=c+SUPPORT*np.array([.875,.375],dtype=precision)
        if ratio==.625:
            q=np.vstack((site,q))
        q=np.vstack((q,c+np.array([radius+SUPPORT,0],dtype=precision)))
        g,s,_,_,_,x,z=inputs([c],[radius],q,np.full(len(q),SUPPORT,dtype=precision),precision,device)
        ev=Evaluator(g,(MASS,*GRADIENT,*HESSIAN),kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(x,z,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        mass=np.array([disc_mass(c,radius,p,SUPPORT,176,kernel=kernel) for p in q])
        grad=np.array([disc_gradient(c,radius,p,SUPPORT,176,kernel=kernel) for p in q])
        hessian=np.array([disc_hessian(c,radius,p,SUPPORT,176,kernel=kernel) for p in q])
        np.testing.assert_allclose(actual[:,0],mass,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[:-1,0],mass[:-1],rtol=budget,atol=0.)
        np.testing.assert_allclose(actual[:,1:3]*SUPPORT,grad*SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[:,3:]*SUPPORT**2,hessian[:,(0,0,1),(0,1,1)]*SUPPORT**2,
                                   rtol=budget,atol=budget)
        np.testing.assert_array_equal(actual[-1],0.)
        assert not batch.work.capacity and not batch.pairs.capacity
        if ratio!=.625:
            continue
        errors=[]
        for sides in (64,256,1024,4096):
            theta=2*np.pi*np.arange(sides)/sides
            vertices=(c+radius*np.column_stack((np.cos(theta),np.sin(theta)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            polygon=polygon_mass(edges,site.astype(float),SUPPORT,32,kernel=kernel)
            errors.append(abs(polygon-mass[0])/mass[0])
        assert np.all(np.array(errors[1:])<.20*np.array(errors[:-1]))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_long_or_whole_small_polynomial_jet(device,precision,budget,kernel,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for r in (.125,.147,.25,.375,.5,.625,.707,.8,.875,.975,.999):
        radius=np.asarray(r*SUPPORT,dtype=precision)
        sites=np.r_[np.geomspace(.0001,.1,11),np.linspace(.1,r+1.-.001,179),
                    0.,r,1.-r,np.sqrt(1-r*r),r+.359375,r+.5,
                    r+1.-np.geomspace(.0001,.01,11)]
        positions=(center+sites[:,None]*direction*SUPPORT).astype(precision)
        stencil=np.array([7,3] if r==.375 else [10,6],dtype=precision)
        if r in (.375,.625):
            # Smaller obstacles on a sixteen-samples-per-support wall stencil.
            positions=np.vstack((center+(SUPPORT/16)*stencil,positions))
        positions=np.vstack((positions,center+np.array([radius+SUPPORT+SPACING,0.],dtype=precision)))
        g,s,_,_,_,q,h=inputs([center],[radius],positions,np.full(len(positions),SUPPORT,dtype=precision),
                             precision,device)
        ev=Evaluator(g,(MASS,*GRADIENT,*HESSIAN),kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(q,h,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        m=np.array([disc_mass(center,radius,p,SUPPORT,168,kernel=kernel) for p in positions])
        G=np.array([disc_gradient(center,radius,p,SUPPORT,168,kernel=kernel) for p in positions])
        H=np.array([disc_hessian(center,radius,p,SUPPORT,168,kernel=kernel) for p in positions])
        exterior=(np.linalg.norm(positions.astype(float)-center,axis=1)>radius)&(m>0.)
        np.testing.assert_allclose(actual[:,0],m,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[exterior,0],m[exterior],rtol=budget,atol=0.)
        np.testing.assert_allclose(actual[:,1:3]*SUPPORT,G*SUPPORT,rtol=budget,atol=budget)
        np.testing.assert_allclose(actual[:,3:]*SUPPORT**2,H[:,(0,0,1),(0,1,1)]*SUPPORT**2,
                                   rtol=budget,atol=budget)
        np.testing.assert_allclose((actual[:,3]+actual[:,5])*SUPPORT**2,
                                   np.trace(H,axis1=1,axis2=2)*SUPPORT**2,rtol=budget,atol=budget)
        np.testing.assert_array_equal(actual[-1],0.)
        assert not batch.work.capacity and not batch.pairs.capacity
        if r not in (.375,.625):
            continue
        np.testing.assert_allclose(actual[0,1:3]*SUPPORT,G[0]*SUPPORT,rtol=budget,atol=0.)
        np.testing.assert_allclose((actual[0,3]+actual[0,5])*SUPPORT**2,
                                   np.trace(H[0])*SUPPORT**2,rtol=budget,atol=0.)
        stream=ev.prepare_streamed_device(q,h,query_capacity=7,pair_capacity=7)
        bound=ev.bind_device(batch.neighbors)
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
        np.testing.assert_array_equal(out.numpy(),actual)
        np.testing.assert_array_equal(stream.values.numpy(),actual)
        errors=[]
        for sides in (64,256,1024,4096):
            phi=2*np.pi*np.arange(sides)/sides
            x=(center+radius*np.column_stack((np.cos(phi),np.sin(phi)))).astype(precision)
            edges=np.stack((x,np.roll(x,-1,axis=0)),axis=1)
            errors.append(abs(polygon_mass(edges,positions[0].astype(float),SUPPORT,32,kernel=kernel)-m[0])/m[0])
        assert np.all(np.array(errors[1:])<.20*np.array(errors[:-1]))
