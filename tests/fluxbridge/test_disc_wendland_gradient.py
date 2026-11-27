"""Support-clipped and wholly contained C4/C6 disc pressure gradients."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import AREA,GRADIENT,OBLIQUE_LATTICE,RADIUS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES
from warpSPHBoundaries.fluxbridge import Evaluator
from warpSPHBoundaries.validation.disc_gradient import disc_gradient,polygon_gradient


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6'))
def test_resolved_and_clipped_disc_wendland_gradient(device,precision,budget,kernel):
    c=np.array([.125,-.25],dtype=precision)
    for ratio in (.125,.375,.625,.875,1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        offsets=np.linspace(max(1-ratio,ratio-1,0.),ratio+1.,91)
        offsets=np.r_[offsets,ratio-.11,ratio+.075]
        if ratio<1.:
            gap=abs(offsets-ratio)
            extent=1.-gap
            valid=(offsets+ratio>=1.0001)
            if precision=='float64':
                limit=1.399 if kernel=='w4' else 1.499
                valid &= extent<=limit*np.minimum(offsets,ratio)
            offsets=offsets[valid]
        if ratio==4.:
            offsets=np.r_[offsets,4.25]
        q=(c+offsets[:,None]*SUPPORT*np.array([15./17,8./17])).astype(precision)
        h=np.full(len(q),SUPPORT,dtype=precision)
        g,s,_,_,_,x,z=inputs([c],[radius],q,h,precision,device)
        e=Evaluator(g,(*GRADIENT,AREA),kernel=kernel,precision=precision,device=device,search=s)
        batch=e.prepare_device(x,z,pair_capacity=len(q))
        batch.launch()
        batch.check()
        truth=np.array([disc_gradient(c,radius,p,SUPPORT,128,kernel=kernel) for p in q])*SUPPORT
        actual=batch.numpy()[:,:2]*SUPPORT
        np.testing.assert_allclose(actual,truth,rtol=budget,atol=budget)
        if ratio==4.:
            np.testing.assert_allclose(actual[-1],truth[-1],rtol=budget,atol=0.)
            assert actual[-1]@(q[-1]-c)<0.
            assert (q[-1]-c)[0]==OBLIQUE_LATTICE[0]*SPACING
        assert not batch.pairs.capacity and not batch.work.capacity

    if precision=='float64':
        ratio,distance=.46276596,.53733404
        q=[c+(distance*SUPPORT)*np.array([15/17,8/17])]
        g,s,_,_,_,q,h=inputs([c],[ratio*SUPPORT],q,[SUPPORT],precision,device)
        b=Evaluator(g,GRADIENT,kernel=kernel,precision=precision,device=device,search=s
                    ).prepare_device(q,h,pair_capacity=1)
        b.launch()
        b.check()
        expected=disc_gradient(c,ratio*SUPPORT,q.numpy()[0,:2],SUPPORT,176,kernel=kernel)
        np.testing.assert_allclose(b.numpy()[0]*SUPPORT,expected*SUPPORT,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w4','w6'))
def test_wholly_contained_disc_wendland_gradient(device,precision,budget,kernel):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (.125,.25,.375,.5,.625,.875):
        radius=ratio*SUPPORT
        offsets=np.linspace(.003,(1.-ratio)*.9999,111)
        points=(center+offsets[:,None]*SUPPORT*direction).astype(precision)
        points=np.vstack((center,points,center+np.array([(1.-ratio)*SUPPORT,0],dtype=precision)))
        if ratio==.375:
            points=np.vstack((center+SUPPORT*np.array([.4375,.1875],dtype=precision),points))
        g,s,_,_,_,q,h=inputs([center],[radius],points,np.full(len(points),SUPPORT,dtype=precision),precision,device)
        b=Evaluator(g,GRADIENT,kernel=kernel,precision=precision,device=device,search=s
                    ).prepare_device(q,h,pair_capacity=len(q))
        b.launch()
        b.check()
        truth=np.array([disc_gradient(center,radius,p,SUPPORT,176,kernel=kernel) for p in points])
        np.testing.assert_allclose(b.numpy()*SUPPORT,truth*SUPPORT,atol=budget,rtol=budget)
        assert not b.work.capacity and not b.pairs.capacity
        if ratio!=.375:
            continue
        np.testing.assert_allclose(b.numpy()[0],truth[0],rtol=budget,atol=0.)
        errors=[]
        for sides in (64,256,1024,4096):
            angle=2*np.pi*np.arange(sides)/sides
            vertices=(center+radius*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
            edges=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            value=polygon_gradient(edges,points[0].astype(float),SUPPORT,32,kernel=kernel)
            errors.append(np.linalg.norm(value-truth[0])/np.linalg.norm(truth[0]))
        assert np.all(np.array(errors[1:])<.20*np.array(errors[:-1]))
