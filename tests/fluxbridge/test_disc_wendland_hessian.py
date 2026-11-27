"""Resolved C4/C6 and cubic disc mirror traces on the canonical frontend."""

import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import GRADIENT, OBLIQUE_LATTICE, RADIUS, SPACING, SUPPORT
from test_disc_hessian import HESSIAN, compare
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator
from warpSPHBoundaries.validation.disc_gradient import disc_gradient, disc_hessian, polygon_hessian


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6','cubic'))
def test_resolved_disc_mirror(device,precision,budget,kernel,monkeypatch):
    c=np.asarray([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[np.linspace(ratio-1,ratio+1,155),ratio-.5,ratio-.215,ratio+.215,ratio+.5,0.]
        q=(c+offsets[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            site=(c+np.asarray(OBLIQUE_LATTICE)*SPACING).astype(precision)
            q=np.vstack((site,q))
        h=np.full(len(q),SUPPORT,dtype=precision)
        geometry,search,grid,centers,radii,queries,supports=inputs([c],[radius],q,h,precision,device)
        ev=Evaluator(geometry,(*GRADIENT,*HESSIAN),kernel=kernel,precision=precision,device=device,search=search)
        batch=ev.prepare_device(queries,supports,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        expected=np.array([disc_hessian(c,radius,x,z,168,kernel=kernel) for x,z in zip(q,h)])
        reference_grad=np.array([disc_gradient(c,radius,x,z,168,kernel=kernel) for x,z in zip(q,h)])
        compare(actual[:,2:],expected,h,budget)
        np.testing.assert_allclose(actual[:,:2]*h[:,None],reference_grad*h[:,None],rtol=budget,atol=budget)
        np.testing.assert_array_equal(actual[-1],0.)
        assert not batch.pairs.capacity and not batch.work.capacity
        if ratio!=4.:
            continue
        trace=actual[0,2]+actual[0,4]
        assert trace>0.
        acceleration=(-2*.0625*.875/1.25)*trace*np.array([.375,-.5])
        exact=(-2*.0625*.875/1.25)*np.trace(expected[0])*np.array([.375,-.5])
        np.testing.assert_allclose(acceleration,exact,rtol=budget,atol=0.)
        mesh_errors=[]
        for sides in (64,256,1024,4096):
            angles=np.arange(sides)*(2*np.pi/sides)
            vertices=(c+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            polygon=polygon_hessian(edges,site.astype(float),float(h[0]),32,kernel=kernel)
            mesh_errors.append(np.linalg.norm(polygon-expected[0])/np.linalg.norm(expected[0]))
        assert np.all(np.array(mesh_errors[1:])<.16*np.array(mesh_errors[:-1]))

        bound=ev.bind_device(batch.neighbors)
        stream=ev.prepare_streamed_device(queries,supports,query_capacity=9,pair_capacity=9)
        out,status=wp.empty_like(batch.values),wp.zeros(1,dtype=int,device=device)
        bound.launch(out=out,status=status)
        stream.launch()
        with monkeypatch.context() as patch:
            block(patch,geometry.device,True)
            bound.launch(out=out,status=status)
            stream.launch()
        bound.check()
        stream.check()
        np.testing.assert_array_equal(actual,out.numpy())
        np.testing.assert_array_equal(actual,stream.values.numpy())

        radii.assign(np.array([radius/2],dtype=precision))
        queries.assign(np.pad(q/2,((0,0),(0,1))))
        centers.assign(np.array([c/2],dtype=precision))
        supports.assign(h/2)
        grid.update(q/2,h/2)
        with monkeypatch.context() as patch:
            block(patch,geometry.device,True)
            geometry.update_device(centers,radii)
            search.rebuild_device()
            batch.update_device(queries,supports)
            batch.launch()
        batch.check()
        compare(batch.numpy()[:,2:],4*expected,h/2,budget)

    for location in (c,c+.625*SUPPORT*direction):
        geometry,search,_,_,_,queries,supports=inputs([c],[RADIUS/8],[location],[SUPPORT],precision,device)
        batch=Evaluator(geometry,HESSIAN,kernel=kernel,precision=precision,device=device,search=search
                        ).prepare_device(queries,supports,pair_capacity=1)
        batch.launch()
        batch.check()
        expected=disc_hessian(c,RADIUS/8,location,SUPPORT,168,kernel=kernel)
        compare(batch.numpy(),expected[None],np.array([SUPPORT],dtype=precision),budget)



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6'))
def test_small_clipped_wendland_hessian(device,precision,budget,kernel):
    c=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    limits={'w4':.78,'w6':.83} if precision=='float32' else {'w4':.65,'w6':.70}
    for radius in (.125,.25,.375,.5,.625,.75,.875,.9375,.999):
        d=np.linspace(max(1-radius,.002),1+radius,197,endpoint=False)
        if radius==.625:
            d=np.r_[d,.875]
        zeta=(1-abs(d-radius))/(2*np.minimum(radius,d))
        d=d[(d+radius>1.00001)&(zeta<limits[kernel]-.0007)]
        q=(c+d[:,None]*SUPPORT*direction).astype(precision)
        h=np.full(len(d),SUPPORT,dtype=precision)
        typed_radius=np.array(radius*SUPPORT,dtype=precision)
        g,s,_,_,_,x,z=inputs([c],[typed_radius],q,h,precision,device)
        ev=Evaluator(g,(*GRADIENT,*HESSIAN),kernel=kernel,precision=precision,device=device,search=s)
        batch=ev.prepare_device(x,z,pair_capacity=len(q))
        batch.launch()
        batch.check()
        actual=batch.numpy()
        expected=np.array([disc_hessian(c,typed_radius,p,SUPPORT,144,kernel=kernel) for p in q])
        compare(actual[:,2:],expected,h,budget)
        grad=np.array([disc_gradient(c,typed_radius,p,SUPPORT,144,kernel=kernel) for p in q])
        np.testing.assert_allclose(actual[:,:2]*SUPPORT,grad*SUPPORT,rtol=budget,atol=budget)
        if radius==.625:
            trace=actual[-1,2]+actual[-1,4]
            target=np.trace(expected[-1])
            assert trace>0.
            np.testing.assert_allclose(trace,target,rtol=budget,atol=0)
        assert not batch.pairs.capacity and not batch.work.capacity
