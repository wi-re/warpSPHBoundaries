"""Primal box-table construction/lookup gate, separate from complete provider."""
import os
import subprocess
import sys
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import box_tables, BoxTables

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('kernel',['w2','w4','lw2','w2p5'])
def test_table_construction_and_lookup(monkeypatch,kernel):
    import warp as wp
    from warpSPHBoundaries.scene.scene import boxTables
    from warpSPHBoundaries.edge import warpbc
    from warpSPHBoundaries.scene.viscosity import _register
    from warpSPHBoundaries.scene import tensile
    _register('w2');tensile._register('w2')
    reference=boxTables(kernel,DEVICE)
    rng=np.random.default_rng(601)
    x=torch.as_tensor(np.concatenate([rng.uniform(-2,2,(64,2)),[[0,0],[1,1],[-1,-1],[1,0],[0,-1],[4,4]]]),device=DEVICE)
    h=torch.full((len(x),),.5,device=DEVICE,dtype=torch.float64)
    expected=reference.block(x,h,(-1.,-1.),(1.,1.))
    # Construction and lookup have different established contracts. Compare
    # lookup on identical coefficients at 1e-13 of scale, then independently
    # check the constructed table against SurfaceRep at test_box_rep budgets.
    if warpbc.torch_real==torch.float64:
        from warpSPHBoundaries.scene.scene import SurfaceRep
        rep=SurfaceRep.box((-1.,-1.),(1.,1.)).to(DEVICE)
        mp=rep.pairs(x,h,torch.arange(len(x),device=DEVICE),kernel,DEVICE,channels=tuple(range(9)))
        polygon=torch.cat([mp.lam[:,None],mp.m1/h[:,None],mp.g0*h[:,None],mp.g1.flatten(1)],1)

    def reject(*a,**kw):raise AssertionError('Native box launched Warp')
    monkeypatch.setattr(wp,'launch',reject)
    monkeypatch.setattr(wp,'capture_launch',reject)
    monkeypatch.setattr(wp.Launch,'launch',reject)
    # Exercise the real provider table factory, with no prebuilt native cache.
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    if warpbc.torch_real == torch.float32:
        with pytest.raises(NotImplementedError,match='float64 only'):
            boxTables(kernel,DEVICE)
        return
    actual_table=boxTables(kernel,DEVICE)
    constructed=box_tables(kernel,DEVICE,precision='float64',stable=warpbc.STABLE_KERNELS.get(kernel))
    for name in ('Phi','Phi1'):
        torch.testing.assert_close(constructed.coef[name],reference.coef[name],rtol=0,atol=2e-13)
    actual=constructed.block(x,h,(-1.,-1.),(1.,1.))
    shared_model=actual_table.block(x,h,(-1.,-1.),(1.,1.))
    identical=BoxTables(reference.coef,reference.breaks,reference.N,DEVICE).block(x,h,(-1.,-1.),(1.,1.))
    scale=max(float(expected.abs().max()),1.)
    assert float((identical-expected).abs().max()) <= 1e-13*scale
    assert float((shared_model-expected).abs().max()) <= 1e-13*scale
    gradient_budget={'w2':3e-7,'w4':1e-8,'lw2':3e-6,'w2p5':1e-8}[kernel]
    assert float((actual[:,0]-polygon[:,0]).abs().max()) <= 1e-8*max(float(polygon[:,0].abs().max()),1.)
    assert float((actual[:,1:]-polygon[:,1:]).abs().max()) <= gradient_budget*max(float(polygon[:,1:].abs().max()),1.)
    print(dict(kernel=kernel,lookup_error=float((identical-expected).abs().max()),construction_error=float((actual-polygon).abs().max())))
    assert actual_table.block(x[:0],h[:0],(-1.,-1.),(1.,1.)).shape==(0,9)
    with pytest.raises(ValueError,match='positive'):
        actual_table.block(x,h*0,(-1.,-1.),(1.,1.))
    with pytest.raises(NotImplementedError,match='derivatives'):
        actual_table.block(x.requires_grad_(),h,(-1.,-1.),(1.,1.))


def test_fresh_native_box_without_warp():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name=='warp' or name.startswith('warp.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native import box_tables, BoxTables
import torch
b=box_tables('w2',precision='float64',degree=8)
x=torch.tensor([[0.,0.],[3.,3.]],dtype=torch.float64)
y=b.block(x,torch.ones(2,dtype=torch.float64),(-1.,-1.),(1.,1.))
assert y.isfinite().all() and y[0,0]>.99 and abs(y[1,0])<1e-10
assert not any(k=='warp' or k.startswith('warp.') for k in sys.modules)
"""
    result=subprocess.run([sys.executable,'-c',code],env=os.environ,capture_output=True,text=True)
    assert result.returncode==0,result.stdout+result.stderr
