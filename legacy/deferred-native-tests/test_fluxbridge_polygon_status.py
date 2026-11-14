"""Status-only eager checks preserve guards without a successful pair-count read."""
import os
import pytest
import torch
from warpSPHBoundaries.native.polygon import PolygonEvaluator

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('workspace',[False,True])
def test_status_only_guards_readbacks_and_recovery(precision,workspace,monkeypatch):
    e=PolygonEvaluator.box((-.5,-.4),(.5,.4),backend='native',device=DEVICE,precision=precision)
    x=torch.tensor([[.4,.08],[0.,0.]],device=DEVICE,dtype=e.dtype)
    h=torch.full((len(x),),.35,device=DEVICE,dtype=e.dtype)
    s=(e.simulation if workspace else e.adjacency)(len(x),4*len(x))
    with pytest.raises(RuntimeError,match='not been updated'):s.check_status()
    with pytest.raises(RuntimeError,match='not been updated'):s.check()
    s.update(x,h)
    adjacency=s.adjacency if workspace else s
    offsets=adjacency.offsets
    class UnreadableOffsets:
        def __getitem__(self,key):raise AssertionError('successful status check read pair count')
    with monkeypatch.context() as m:
        m.setattr(adjacency,'offsets',UnreadableOffsets())
        assert s.check_status() is None
    assert s.check()==int(offsets[-1])
    h[0]=-1;s.update(x,h)
    for check in (s.check_status,s.check):
        with pytest.raises(ValueError,match='positive supports'):check()
    h[0]=.35;s.update(x,h);s.check_status()
    overflow=(e.simulation if workspace else e.adjacency)(len(x),0).update(x,h)
    messages=[]
    for check in (overflow.check_status,overflow.check):
        with pytest.raises(OverflowError,match='capacity is 0') as exc:check()
        messages.append(str(exc.value))
    assert messages[0]==messages[1]


@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('bundle,activity',[('lean',False),('wcsph',False),('wcsph',True),('wcsph_extended',True)])
@pytest.mark.parametrize('n,k',[(0,0),(3,7)])
def test_simulation_byte_estimate_matches_arrays_without_allocations(precision,bundle,activity,n,k,monkeypatch):
    e=PolygonEvaluator.box((-.5,-.4),(.5,.4),backend='native',device=DEVICE,precision=precision,bundle=bundle,laplacian_activity=activity)
    actual=e.simulation(n,k).array_bytes
    def forbidden(*a,**k):raise AssertionError('byte estimate allocated or read device storage')
    with monkeypatch.context() as m:
        for name in ('empty','zeros','tensor'):m.setattr(torch,name,forbidden)
        m.setattr(torch.Tensor,'item',forbidden)
        assert e.simulation_bytes(n,k)==actual
    with pytest.raises(ValueError):e.simulation_bytes(-1,k)
