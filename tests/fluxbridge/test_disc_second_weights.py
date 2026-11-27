"""Physical C2 second moments of a resolved circular obstacle."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import MASS,SPACING,SUPPORT
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.fluxbridge import Evaluator,Request
from warpSPHBoundaries.validation.disc_weighted import polygon_second_weights,second_weight_gradient,second_weights


SECOND=(Request((2,0)),Request((1,1)),Request((0,2)))
SECOND_GRADIENT=tuple(Request(request.alpha,(axis,)) for request in SECOND for axis in (0,1))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_resolved_second_spatial_tensor(device,precision,budget,monkeypatch):
    center=np.array([.125,-.25],dtype=precision)
    direction=np.array([15/17,8/17])
    for ratio in (1.,1.25,2.,4.,8.,16.):
        radius=ratio*SUPPORT
        offsets=np.r_[np.linspace(ratio-1,ratio+1,128,endpoint=False),ratio-.25,ratio+.25,0.]
        q=(center+offsets[:,None]*SUPPORT*direction).astype(precision)
        if ratio==4.:
            q=np.vstack((center+SPACING*np.array([15.,8.],dtype=precision),q))
        g,s,_,_,_,x,h=inputs([center],[radius],q,np.full(len(q),SUPPORT,dtype=precision),precision,device)
        requests=(MASS,Request((1,0)),Request((0,1)),*SECOND)
        ev=Evaluator(g,requests,precision=precision,device=device,search=s)
        b=ev.prepare_device(x,h,pair_capacity=len(q))
        b.launch()
        b.check()
        oracle=np.array([second_weights(center,radius,p,SUPPORT,176) for p in q])
        truth=oracle[:,(0,0,1),(0,1,1)]
        values=b.numpy()
        actual=values[:,3:]
        assert np.max(abs(actual-truth)/(SUPPORT**2+abs(truth)))<=budget
        np.testing.assert_allclose(actual[-1],SUPPORT**2*np.array([5./72,0.,5./72]),atol=0.,rtol=budget)
        gradient=Evaluator(g,SECOND_GRADIENT,precision=precision,device=device,search=s).bind_device(b.neighbors)
        output=wp.empty((len(q),6),dtype=getattr(wp,precision),device=device)
        gradient_status=wp.zeros(1,dtype=int,device=device)
        gradient.launch(out=output,status=gradient_status)
        gradient.check()
        reference=np.array([second_weight_gradient(center,radius,p,SUPPORT,176) for p in q])
        expected=reference[:,(0,0,1),(0,1,1),:].reshape(len(q),6)
        observed=output.numpy()
        assert np.max(abs(observed-expected)/(SUPPORT+abs(expected)))<=budget
        np.testing.assert_array_equal(observed[-1],0.)
        if ratio!=4.:
            continue
        np.testing.assert_allclose(actual[0],truth[0],atol=0.,rtol=budget)
        np.testing.assert_allclose(observed[0],expected[0],atol=0.,rtol=budget)
        errors=[]
        for count in (64,256,1024,4096):
            angles=2*np.pi*np.arange(count)/count
            p=(center+radius*np.column_stack((np.cos(angles),np.sin(angles)))).astype(precision)
            edges=np.stack((p,np.roll(p,-1,axis=0)),axis=1)
            reference=polygon_second_weights(edges,q[0].astype(float),SUPPORT,32)
            errors.append(np.linalg.norm(reference-oracle[0])/np.linalg.norm(oracle[0]))
        assert np.all(np.array(errors[1:])<.18*np.array(errors[:-1]))

        bound=ev.bind_device(b.neighbors)
        stream=ev.prepare_streamed_device(x,h,query_capacity=7,pair_capacity=7)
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
        assert not b.pairs.capacity and not b.work.capacity

    for distance in (0.,.1):
        point=(center+distance*SUPPORT*direction).astype(precision)
        g,s,_,_,_,x,h=inputs([center],[.5*SUPPORT],[point],[SUPPORT],precision,device)
        ev=Evaluator(g,SECOND,precision=precision,device=device,search=s)
        b=ev.prepare_device(x,h,pair_capacity=1)
        b.launch()
        if distance==0.:
            b.check()
            expected=second_weights(center,.5*SUPPORT,point,SUPPORT,176)
            np.testing.assert_allclose(b.numpy()[0],expected[(0,0,1),(0,1,1)],atol=0.,rtol=budget)
        else:
            with pytest.raises(ValueError,match='second moments require radius/support >= 1'):
                b.check()
