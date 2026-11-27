"""Public cubic disc occupancy, grazing precision and mixed derivative bundles."""

import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import GRADIENT, MASS, RADIUS, SUPPORT
from test_disc_hessian import HESSIAN
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import Evaluator
from warpSPHBoundaries.validation.disc_gradient import disc_cubic_mass


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_cubic_disc_mass_and_derivative_bundle(device,precision,budget,monkeypatch):
    c=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[np.linspace(ratio-1,ratio+1,149,endpoint=False),ratio-.5,ratio+.5,ratio+.496,
                      ratio+1-np.geomspace(.00004,.25,31),0.]
        q=(c+offsets[:,None]*SUPPORT*direction).astype(precision)
        q=np.vstack((q,(c+np.array([radius+SUPPORT,0],dtype=precision))))
        h=np.full(len(q),SUPPORT,dtype=precision)
        g,s,_,_,_,x,z=inputs([c],[radius],q,h,precision,device)
        ev=Evaluator(g,(MASS,),kernel='cubic',precision=precision,device=device,search=s)
        direct=ev.prepare_device(x,z,pair_capacity=len(q))
        direct.launch()
        direct.check()
        expected=np.array([disc_cubic_mass(c,radius,p,SUPPORT,176) for p in q])
        actual=direct.numpy()[:,0]
        np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget)
        # Positive exterior occupancy near tangency must remain relative.
        exterior=(np.linalg.norm(q.astype(float)-c,axis=1)>radius)&(expected>0)
        np.testing.assert_allclose(actual[exterior],expected[exterior],atol=0.,rtol=budget)
        assert actual[-2]==1. and actual[-1]==0.
        if ratio!=4.:
            continue
        jet=Evaluator(g,(MASS,*GRADIENT,*HESSIAN),kernel='cubic',precision=precision,device=device,search=s)
        mixed=jet.prepare_device(x,z,pair_capacity=len(q))
        stream=jet.prepare_streamed_device(x,z,query_capacity=7,pair_capacity=7)
        bound=jet.bind_device(mixed.neighbors)
        out,status=wp.empty_like(mixed.values),wp.zeros(1,dtype=int,device=device)
        mixed.launch()
        stream.launch()
        bound.launch(out=out,status=status)
        with monkeypatch.context() as patch:
            block(patch,g.device,True)
            mixed.launch()
            stream.launch()
            bound.launch(out=out,status=status)
        mixed.check()
        stream.check()
        bound.check()
        np.testing.assert_array_equal(mixed.numpy()[:,0],actual)
        np.testing.assert_array_equal(mixed.numpy(),out.numpy())
        np.testing.assert_array_equal(mixed.numpy(),stream.values.numpy())
        assert not mixed.pairs.capacity and not mixed.work.capacity

    for center_radius in (.125,.375,.625,.875):
        r=SUPPORT*center_radius
        g,s,_,_,_,x,z=inputs([c],[r],[c],[SUPPORT],precision,device)
        b=Evaluator(g,(MASS,),kernel='cubic',precision=precision,device=device,search=s
                    ).prepare_device(x,z,pair_capacity=1)
        b.launch()
        b.check()
        np.testing.assert_allclose(b.numpy()[0,0],disc_cubic_mass(c,r,c,SUPPORT,176),atol=0.,rtol=budget)

    site=(c+SUPPORT*direction).astype(precision)
    g,s,_,_,_,x,z=inputs([c],[RADIUS/8],[site],[SUPPORT],precision,device)
    b=Evaluator(g,(MASS,),kernel='cubic',precision=precision,device=device,search=s
                ).prepare_device(x,z,pair_capacity=1)
    b.launch()
    b.check()
    np.testing.assert_allclose(b.numpy()[0,0],disc_cubic_mass(c,RADIUS/8,site,SUPPORT,176),
                               atol=0.,rtol=budget)
