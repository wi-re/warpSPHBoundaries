"""Full native primal stage, CSR guards and cached contraction parity."""
import os
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import SolidEvaluator
from warpSPHBoundaries.fluxbridge.geometry import adjacency

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('periodic',[False,True])
def test_stage_and_cached_contract(d,precision,periodic,monkeypatch):
    import warp as wp
    from warpSPHBoundaries.fluxbridge import SolidEvaluator as WarpSolid
    v=np.vstack([np.zeros(d),.6*np.eye(d)])
    vertices=np.array([v+np.array([.4*i,0.]+([.2*j] if d==3 else [])) for i in range(4) for j in range(2)])
    rng=np.random.default_rng(611);q=rng.uniform(-.4,2.,(24,d));h=rng.uniform(.3,.5,len(q))
    dtype=np.float32 if precision=='float32' else np.float64
    q=q.astype(dtype);h=h.astype(dtype)
    periods=tuple([2.,0.]+([2.] if d==3 else [])) if periodic else None
    ref=WarpSolid(vertices,device=DEVICE,kernel='w2',precision=precision,bundle='lean').prepare(q,h,periods=periods).evaluate()
    expected=ref.aggregate.numpy();r_adj=ref.adjacency
    def reject(*a,**kw):raise AssertionError('Native stage launched Warp')
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setattr(wp,'capture_launch',reject);monkeypatch.setattr(wp.Launch,'launch',reject)
    e=SolidEvaluator(vertices,device=DEVICE,kernel='w2',precision=precision,bundle='lean')
    s=e.simulation(len(q),len(r_adj.query)+17,periods=periods)
    x=torch.tensor(q,device=DEVICE);r=torch.tensor(h,device=DEVICE)
    s.update(x,r);count=s.check();assert count==len(r_adj.query)
    a=s.adjacency
    np.testing.assert_array_equal(a.query[:count].cpu(),r_adj.query)
    np.testing.assert_array_equal(a.element[:count].cpu(),r_adj.element)
    np.testing.assert_array_equal(a.shift[:count,:d].cpu(),r_adj.shift)
    np.testing.assert_array_equal(a.offsets.cpu(),r_adj.offsets)
    actual=s.aggregate.cpu().numpy()
    tol=1e-5 if precision=='float32' else 1e-10
    assert np.max(abs(actual-expected)/(1+abs(expected)))<tol
    c=torch.tensor(rng.normal(size=len(q)),device=DEVICE,dtype=e.dtype)
    g=torch.tensor(rng.normal(size=(len(q),d)),device=DEVICE,dtype=e.dtype)
    cov=torch.zeros((len(q),d,d),device=DEVICE,dtype=e.dtype);index=1+d
    for i in range(d):
        for j in range(i,d):cov[:,i,j]=s.aggregate[index];cov[:,j,i]=s.aggregate[index];index+=1
    expected_contract=c[:,None]*s.aggregate[1:1+d].T+torch.einsum('nij,nj->ni',cov,g)
    torch.testing.assert_close(s.contract(c,g),expected_contract,rtol=tol,atol=tol)
    saved=s.aggregate.clone();ptr=s.aggregate.data_ptr()
    s.update(x,r);s.check();assert ptr==s.aggregate.data_ptr();assert torch.equal(saved,s.aggregate)
    small=e.simulation(len(q),0,periods=periods).update(x,r)
    with pytest.raises(OverflowError,match='capacity'):small.check()
    assert not small.aggregate.count_nonzero() and not small.contract(c,g).count_nonzero()
    bad=r.clone();bad[0]=0
    s.update(x,bad)
    with pytest.raises(ValueError,match='positive'):s.check()
    assert not s.aggregate.count_nonzero()
    s.update(x,r);assert s.check()==count


def test_empty_and_guards():
    e=SolidEvaluator(np.empty((0,3,2)),device=DEVICE,bundle='lean')
    s=e.simulation(0,0).update(torch.empty((0,2),device=DEVICE,dtype=torch.float64),torch.empty(0,device=DEVICE,dtype=torch.float64))
    assert s.check()==0 and s.aggregate.shape==(6,0)
    with pytest.raises(ValueError):e.simulation(1,-1)
    s=e.simulation(1,0)
    with pytest.raises(ValueError,match='positions'):s.update(torch.zeros((1,2),device=DEVICE),torch.ones(1,device=DEVICE))
    with pytest.raises(NotImplementedError,match='derivatives'):s.update(torch.zeros((1,2),device=DEVICE,dtype=torch.float64,requires_grad=True),torch.ones(1,device=DEVICE,dtype=torch.float64))
