"""Term-parallel groups against the retained single-group native evaluator."""
import os
import pytest
import torch
from warpSPHBoundaries.native.edge import _fixed_channels
from warpSPHBoundaries.native._fused_edge import channels as fixed_fused_channels
from warpSPHBoundaries.edge.fused_group import FusedGroup
from warpSPHBoundaries.scene.fixedadj import FixedTopology
from .test_scene_autograd import products

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
PRECISION=os.environ.get('BOUNDARIES_TEST_PRECISION','float64')
DTYPE=getattr(torch,PRECISION)


def fixture():
    x=torch.tensor([[.13,.22],[.67,.1],[2.,3.]],device=DEVICE,dtype=DTYPE)
    h=torch.tensor([.71,.65,.4],device=DEVICE,dtype=DTYPE)
    vertices=torch.tensor([[-.5,-.4],[.6,-.4],[.6,.2],[-.5,.2]],device=DEVICE,dtype=DTYPE)
    edges=torch.tensor([[0,1],[1,2],[2,3],[3,0],[0,0]],device=DEVICE)
    # FixedTopology's slot storage is all the evaluator needs. Inactive query
    # IDs deliberately cannot be gathered without the active mask.
    topo=object.__new__(FixedTopology)
    topo.qi=torch.tensor([0]*5+[1]*5+[2]*5+[-999],device=DEVICE)
    topo.e=torch.tensor(list(range(5))*3+[-1],device=DEVICE)
    return topo,x,h,vertices,edges


@pytest.mark.parametrize('route',['default','cheb','mixed'])
def test_fused_groups_primal_and_products(route):
    topo,x,h,v,edges=fixture()
    groups=(FusedGroup('w2'),FusedGroup('cone',(3,4)),FusedGroup('w4',(0,1,3,5,8)))
    if route=='cheb':groups=tuple(FusedGroup(g.kernel,g.channels,'cheb',16,8) for g in groups)
    if route=='mixed':
        if PRECISION=='float32':return  # monomial FP32 is explicitly unsupported
        groups=(groups[0],FusedGroup('cone',(3,4),'cheb',8,6),groups[2])
    def single(x,h,v):
        values=[]
        for group in groups:
            g=group.resolved();stable=(g.nodes,g.panels) if g.route=='cheb' else False
            values.append(_fixed_channels(topo,x,h,v,edges,g.kernel,stable=stable,channels=g.channels,precision=PRECISION))
        return torch.cat(values,1).to(DTYPE)
    fused=lambda x,h,v:fixed_fused_channels(topo,x,h,v,edges,groups)
    expected=single(x,h,v)
    actual=fused(x,h,v)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert not actual[-1].count_nonzero()
    live_values=tuple(a.clone().requires_grad_() for a in (x,h,v))
    load=torch.cos(torch.arange(actual.numel(),device=DEVICE,dtype=DTYPE)).reshape(actual.shape)
    a=torch.autograd.grad(fused(*live_values),live_values,load)
    b=torch.autograd.grad(single(*live_values),live_values,load)
    # Same local products; the single route accumulates the three group VJPs
    # after separate index_add calls, so only scatter addition order differs.
    for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,rtol=2e-5 if PRECISION=='float32' else 2e-11,atol=2e-6 if PRECISION=='float32' else 2e-11)
    products(fused,(x,h,v),tolerance=2e-3 if PRECISION=='float32' else 1e-7)


def test_empty_groups_and_inactive_products():
    topo,x,h,v,edges=fixture()
    groups=(FusedGroup('w2',()),)
    for selected in ((),groups):
        fn=lambda x,h,v:fixed_fused_channels(topo,x,h,v,edges,selected)
        products(fn,(x,h,v),numerical=False)
        assert not fn(x,h,v).count_nonzero()
    topo.qi=topo.qi[:0];topo.e=topo.e[:0]
    products(lambda x,h,v:fixed_fused_channels(topo,x,h,v,edges,(FusedGroup('w2'),)),(x,h,v),numerical=False)


@pytest.mark.parametrize('family',['w2','w4'])
def test_high_degree_cooperative_products(family):
    from warpSPHBoundaries.scene.tensile import tensile_factor
    from warpSPHBoundaries.native._fused_edge import fused_plan
    from warpSPHBoundaries.native._edge_autograd import evaluate_fused
    from copy import copy
    tensile_factor(1.,family)
    groups=(FusedGroup(family+'p5',(3,4)),)
    topo,x,h,v,edges=fixture()
    plan=fused_plan(tuple(g.resolved() for g in groups),str(x.device),PRECISION)
    assert plan.quadrature_size==288
    serial=copy(plan);serial.quadrature_size=0
    def evaluate(plan,x,h,v):
        return evaluate_fused(topo.qi.long(),topo.e.long(),x,h,v,edges.long(),plan)
    # Compare both the declared primal and every local Jacobian byte for byte.
    from warpSPHBoundaries.native._build import build
    op=build('fused_edge')
    args=(topo.qi.long(),topo.e.long(),x,h,v,edges.long(),plan.arrays)
    a=op.fused_edge(*args,True,plan.quadrature_size)
    b=op.fused_edge(*args,True,0)
    for left,right in zip(a,b):
        assert torch.equal(left.contiguous().view(torch.uint8),right.contiguous().view(torch.uint8))
    products(lambda x,h,v:evaluate(plan,x,h,v),(x,h,v),tolerance=2e-3 if PRECISION=='float32' else 1e-7)
    assert torch.equal(evaluate(plan,x,h,v).view(torch.uint8),evaluate(serial,x,h,v).view(torch.uint8))


def test_large_quadrature_retains_serial_route():
    from warpSPHBoundaries.scene.tensile import tensile_factor
    from warpSPHBoundaries.native._fused_edge import fused_plan
    tensile_factor(1.,'w2')
    group=FusedGroup('w2p5',(3,4),'cheb',16,16)
    topo,x,h,v,edges=fixture()
    plan=fused_plan((group.resolved(),),str(x.device),PRECISION)
    # This valid plan exceeds the bounded cooperative shared workspace. It must
    # retain the existing serial evaluator and its geometry products.
    assert plan.quadrature_size==0
    fn=lambda x,h,v:fixed_fused_channels(topo,x,h,v,edges,(group,))
    reference=_fixed_channels(topo,x,h,v,edges,'w2p5',stable=(16,16),channels=(3,4),precision=PRECISION).to(DTYPE)
    assert torch.equal(fn(x,h,v).view(torch.uint8),reference.contiguous().view(torch.uint8))
    products(fn,(x,h,v),tolerance=2e-3 if PRECISION=='float32' else 1e-7)
