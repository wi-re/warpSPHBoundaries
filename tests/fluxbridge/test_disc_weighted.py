"""Disc first weighted moments and physical hydrostatic gradients."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import GRADIENT, MASS, OBLIQUE_LATTICE, RADIUS, SPACING, SUPPORT
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator,Request
from warpSPHBoundaries.validation.disc_gradient import disc_gradient
from warpSPHBoundaries.validation.disc_weighted import first_weights


ALPHA = ((1,0),(0,1))
FIRST = tuple(Request(a) for a in ALPHA)
COVARIANCE = tuple(Request(a,(j,)) for a in ALPHA for j in range(2))


def references(c,r,x,h,order=128):
    return np.array([np.r_[m/z,C.ravel()] for p,z in zip(x,h)
                     for m,C in [first_weights(c,r,p,float(z),order)]])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_first_weighted_disc_hydrostatic_action(device,precision,budget,monkeypatch):
    sites=np.array([OBLIQUE_LATTICE,[16,7],[18,8],[14,0],[12,0],[20,0],[0,0]],dtype=precision)*SPACING
    center=np.array([.125,-.25],dtype=precision)
    x=(center+sites).astype(precision)
    supports=np.full(len(x),SUPPORT,dtype=precision)
    g,s,grid,c,r,q,h=inputs([center],[RADIUS],x,supports,precision,device)
    terms=(*GRADIENT,*COVARIANCE,*FIRST,MASS)
    b=Evaluator(g,terms,precision=precision,device=device,search=s).prepare_device(q,h,pair_capacity=len(x))
    b.launch()
    b.check()
    points=b.numpy().astype(float)

    def compare(values,centers,radius,queries,support):
        expected=references(centers,radius,queries,support)
        np.testing.assert_allclose(expected,references(centers,radius,queries,support,76),atol=1e-12,rtol=1e-12)
        actual=np.hstack((values[:,6:8]/support[:,None],values[:,2:6]))
        np.testing.assert_allclose(actual,expected,rtol=budget,atol=budget)
        np.testing.assert_array_equal(values[:,3],values[:,4])
        G=np.array([disc_gradient(centers,radius,point,float(z),128) for point,z in zip(queries,support)])
        coefficients=np.array([.375,-1.25])
        p,rho0,rho,packing=.75,1.25,1.375,.875
        actual_force=-packing/rho*(2*p*values[:,:2]+rho0*(values[:,2:6].reshape(-1,2,2)@coefficients))
        expected_force=-packing/rho*(2*p*G+rho0*(expected[:,2:].reshape(-1,2,2)@coefficients))
        np.testing.assert_allclose(actual_force[0],expected_force[0],rtol=budget,atol=0.)
        assert np.dot(actual_force[0],queries[0]-centers)>0.

    compare(points,center,RADIUS,x,supports)
    np.testing.assert_array_equal(points[[-3,-1],2:6],[[1.,0.,0.,1.],[1.,0.,0.,1.]])
    np.testing.assert_array_equal(points[-2,:8],0.)
    np.testing.assert_array_equal(points[[-3,-1],6:8],0.)
    assert not b.pairs.capacity and not b.work.capacity

    bound=b.evaluator.bind_device(b.neighbors)
    out,status=wp.empty_like(b.values),wp.empty(1,dtype=int,device=device)
    stream=b.evaluator.prepare_streamed_device(q,h,query_capacity=3,pair_capacity=3)
    stream.launch()
    bound.launch(out=out,status=status)
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        b.launch()
        bound.launch(out=out,status=status)
        stream.launch()
    bound.check()
    stream.check()
    np.testing.assert_array_equal(b.numpy(),out.numpy())
    np.testing.assert_array_equal(b.numpy(),stream.values.numpy())

    r.fill_(RADIUS/2)
    x=center+sites/2
    supports=supports/2
    q.assign(np.pad(x,((0,0),(0,1))))
    h.assign(supports)
    grid.update(x,supports)
    g.update_device(c,r)
    s.rebuild_device()
    b.update_device(q,h)
    b.launch()
    b.check()
    compare(b.numpy(),center,RADIUS/2,x,supports)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_linear_weight_sweep_and_center(device,precision,budget):
    center=np.array([.125,-.25],dtype=precision)
    for ratio in (.125,.25,.375,.5,.625,.75,.875,.999,1.,1.5,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        radial=np.linspace(max(0.,ratio-1.),ratio+1.,101)
        x=(center+SUPPORT*radial[:,None]*[15./17,8./17]).astype(precision)
        h=np.full(len(x),SUPPORT,dtype=precision)
        g,s,_,_,_,q,z=inputs([center],[radius],x,h,precision,device)
        b=Evaluator(g,(*FIRST,*COVARIANCE),precision=precision,device=device,search=s
                    ).prepare_device(q,z,pair_capacity=len(x))
        b.launch()
        b.check()
        actual=b.numpy().astype(float)
        actual[:,:2]/=SUPPORT
        expected=references(center,float(np.asarray(radius,dtype=precision)),x,h)
        errors=abs(actual-expected)/(1.+abs(expected))
        assert errors.max()<=budget,(ratio,errors.max(),x[np.argmax(errors.max(axis=1))])
    g,s,_,_,_,q,h=inputs([center],[.5*SUPPORT],[center],[SUPPORT],precision,device)
    b=Evaluator(g,(*FIRST,*COVARIANCE),precision=precision,device=device,search=s
                ).prepare_device(q,h,pair_capacity=1)
    b.launch()
    b.check()
    np.testing.assert_allclose(b.numpy(),references(center,.5*SUPPORT,[center],[SUPPORT]),rtol=budget,atol=budget)
