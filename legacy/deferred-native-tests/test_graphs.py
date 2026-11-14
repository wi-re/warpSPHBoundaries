"""Actual native CUDA graph replay: moved inputs, overflow and recovery."""
import os
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import SolidEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph gate')
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_native_stage_graph_replay(d,precision,kernel):
    v=np.vstack([np.zeros(d),2*np.eye(d)])[None]
    e=SolidEvaluator(v,device=DEVICE,precision=precision,bundle='lean',kernel=kernel)
    s=e.simulation(2,1)
    x=torch.tensor(np.array([np.full(d,.2),np.full(d,5.)]),device=DEVICE,dtype=e.dtype)
    h=torch.ones(2,device=DEVICE,dtype=e.dtype);c=torch.ones_like(h)
    s.update(x,h);s.contract(c);assert s.check()==1
    initial=s.aggregate.clone();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):s.update(x,h);s.contract(c)
    graph.replay();assert s.check()==1
    assert torch.equal(initial,s.aggregate)
    x[0].fill_(.35);c.fill_(2.)
    graph.replay();assert s.check()==1
    moved=s.aggregate.clone();force=s.contraction.clone()
    assert not torch.equal(initial,moved)
    s.update(x,h);s.contract(c);assert torch.equal(moved,s.aggregate) and torch.equal(force,s.contraction)
    x[1].fill_(.3);graph.replay()
    with pytest.raises(OverflowError,match='capacity'):s.check()
    assert not s.aggregate.count_nonzero() and not s.contraction.count_nonzero()
    x[1].fill_(5.);graph.replay();assert s.check()==1
    assert torch.equal(moved,s.aggregate) and torch.equal(force,s.contraction)
