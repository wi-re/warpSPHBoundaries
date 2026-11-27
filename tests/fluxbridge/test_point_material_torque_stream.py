"""One material action per window, complete body loads and failure recovery."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import Request, ResistanceMaterial
from test_direct_triangle_adoption import prepare
from test_point_material_torque import distributed_load
from test_resident_search import DEVICES, TYPES, block


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('n,capacity,kernel',[(0,4,'w2'),(8,4,'w2'),(13,5,'w2'),(2051,1024,'w2'),(13,5,'cubic')])
def test_streamed_point_torque_windows(device,precision,budget,n,capacity,kernel,monkeypatch):
    dev=wp.get_device(device)
    real=getattr(wp,precision)
    vertices=np.array([[[0,0],[1,0],[0,1]]],dtype=precision)
    sites=np.array([[-.125,.25],[.25,-.125]],dtype=precision)
    site=np.arange(n)%2
    raw,grid,q,h=prepare(vertices,sites[site],np.ones(n,dtype=precision),(Request((0,0)),),precision,device)
    ev=raw.evaluator
    D=wp.array(np.eye(2).reshape((1,1,2,2)),dtype=real,device=device)
    us=wp.zeros((1,1,2),dtype=real,device=device)
    owner=ResistanceMaterial(ev.geometry,D,us,resistance_degree=0,velocity_degree=0).compile(
        kernel=kernel,device=device,precision=precision,search=ev.device_search)
    stream=owner.prepare_streamed_device(q,h,query_capacity=capacity,pair_capacity=min(n,capacity))
    ids=wp.array([0],dtype=int,device=device)
    loads=stream.prepare_body_loads(ids,2)
    force_only=stream.prepare_body_loads(ids,2,torque=False)
    assert loads.workspace_bytes==force_only.workspace_bytes
    assert loads.array_bytes-force_only.array_bytes==2*wp.types.type_size_in_bytes(real)+16
    centers=wp.array([[0.,0.],[.2,.4]],dtype=real,device=device)
    directions=np.array([[0.,1.],[0.,-1.]],dtype=precision)
    velocity=wp.array(directions[site],dtype=real,device=device)
    masses=wp.ones(n,dtype=real,device=device)
    def run():
        loads.apply_device(centers,velocity=velocity,masses=masses)
    if n==13:
        from unittest.mock import Mock
        with monkeypatch.context() as patch:
            updates=[]
            actions=[]
            for window in stream.batches:
                update=Mock(wraps=window.batch.update_device)
                action=Mock(wraps=window.apply_device)
                patch.setattr(window.batch,'update_device',update)
                patch.setattr(window,'apply_device',action)
                updates.append(update)
                actions.append(action)
            run()
            assert sum(call.call_count for call in updates)==len(stream.windows)
            assert sum(call.call_count for call in actions)==len(stream.windows)
    else:run()
    loads.check()
    def check_value(body):
        counts=np.bincount(site,minlength=2)
        center=centers.numpy()[body]
        def reference(order):
            return counts@np.array([distributed_load(vertices[0],x,1.,d,center,kernel,order)
                                    for x,d in zip(sites,directions)])
        expected=reference(256)
        np.testing.assert_allclose(reference(192),expected,atol=budget/10,rtol=budget/10)
        np.testing.assert_allclose(np.r_[loads.force.numpy()[body],loads.torque.numpy()[body]],expected,atol=budget,rtol=budget)
        np.testing.assert_array_equal(loads.force.numpy()[1-body],0.)
        np.testing.assert_array_equal(loads.torque.numpy()[1-body],0.)
    check_value(0)
    before=loads.torque.numpy()
    expected={k:getattr(stream,k).numpy() for k in ('force','power','reaction','dissipation')}
    stream.apply_device(velocity,masses)
    with pytest.raises(ValueError,match='body loads'):loads.check()
    for k,v in expected.items():
        np.testing.assert_allclose(getattr(stream,k).numpy(),v,atol=budget,rtol=budget)
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        run()
    np.testing.assert_array_equal(loads.torque.numpy(),before)
    if not n:return
    if dev.is_cuda:
        with wp.ScopedCapture(device=dev) as capture:run()
        def replay():wp.capture_launch(capture.graph)
    else:
        replay=run
    ids.fill_(1)
    loads.update_device(ids)
    with pytest.raises(ValueError,match='stale body loads'):loads.check()
    with monkeypatch.context() as patch:
        block(patch,dev,True)
        replay()
    loads.check()
    check_value(1)
    # The compiled material owns a snapshot. The same D/us source addresses
    # may legitimately carry new coefficients for an already captured action.
    D.zero_()
    owner.update_device(D,us)
    with pytest.raises(ValueError,match='stale'):loads.check()
    replay()
    loads.check()
    for result in (loads.force,loads.torque,stream.power,stream.dissipation):
        np.testing.assert_array_equal(result.numpy(),0.)
    D.assign(np.eye(2,dtype=precision).reshape(1,1,2,2))
    owner.update_device(D,us)
    replay()
    loads.check()
    check_value(1)
    # The tail must invalidate all outputs, including earlier-window torque.
    invalid=np.ones(n,dtype=precision)
    invalid[-1]=-1.
    masses.assign(invalid)
    replay()
    with pytest.raises(ValueError):loads.check()
    for result in [loads.force,loads.torque,stream.force,stream.power,stream.reaction,stream.dissipation]:
        assert np.isnan(result.numpy()).all()
    masses.fill_(1.)
    centers.fill_(wp.nan)
    replay()
    stream.check()
    with pytest.raises(ValueError,match='body loads'):loads.check()
    assert np.isnan(loads.force.numpy()).all() and np.isnan(loads.torque.numpy()).all()
    centers.zero_()
    replay()
    loads.check()
    check_value(1)
    q.fill_(ev.api.vec(4.,4.,0.))
    grid.update(np.full((n,2),4.,dtype=precision),np.ones(n,dtype=precision))
    replay()
    loads.check()
    np.testing.assert_array_equal(loads.force.numpy(),0.)
    np.testing.assert_array_equal(loads.torque.numpy(),0.)
