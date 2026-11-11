"""Bounds cache follows live geometry, owns inputs and never reuses AD tapes."""
import os,gc,weakref
from contextlib import nullcontext
import pytest
import torch
from warpSPHBoundaries.scene.scene import Body,BoxRep,SurfaceRep,Scene
from warpSPHBoundaries.scene import AnalyticBoundary
from warpSPHCore import ParticleState,KernelFunctions
from .test_box_distance import NoDouble

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')


def fixture(kind,dtype=torch.float64):
    if kind=='box':
        rep=BoxRep((-.3,-.2),(.4,.35)).to(DEVICE)
        values=(rep.lo.to(dtype),rep.hi.to(dtype))
        def assign(v):rep.lo,rep.hi=v
        def expected(v):return torch.cat(v)
    else:
        vertices=torch.tensor([[-.3,-.1],[.4,-.25],[.25,.35]],device=DEVICE,dtype=dtype)
        rep=SurfaceRep(vertices,torch.tensor([[0,1],[1,2],[2,0]],device=DEVICE,dtype=torch.int32),conditioned=False)
        values=(vertices,)
        def assign(v):rep.vertices=v[0]
        def expected(v):return torch.cat((v[0].amin(0),v[0].amax(0)))
    assign(values);body=Body(reps=[rep]);Scene([body],DEVICE)
    def evaluate(v):
        assign(v)
        return torch.cat(body.obb())
    return body,rep,values,evaluate,expected


@pytest.mark.parametrize('kind',['box','surface'])
def test_static_bounds_refresh_versions_and_own_inputs(kind):
    body,rep,values,evaluate,expected=fixture(kind)
    initial=evaluate(values);cached=body.obb()
    assert body.obb()[0] is cached[0]
    values[-1].add_(.15)
    updated=evaluate(values)
    torch.testing.assert_close(updated,expected(values),rtol=0,atol=0)
    assert not torch.equal(initial,updated)
    old=rep.hi if kind=='box' else rep.vertices
    reference=weakref.ref(old)
    if kind=='box':rep.hi=old+.03
    else:rep.vertices=old+.03
    del old,values
    gc.collect()
    assert reference() is not None
    body.obb();gc.collect()
    assert reference() is None


@pytest.mark.parametrize('kind',['box','surface'])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_live_bounds_primal_reverse_forward_and_fresh_tapes(kind,dtype):
    body,rep,values,evaluate,expected=fixture(kind,dtype)
    evaluate(values) # warm a static cache before controls become live
    controls=tuple(v.clone().requires_grad_() for v in values)
    direction=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=dtype)+.3).reshape_as(v)*.03 for v in values)
    with NoDouble() if dtype==torch.float32 else nullcontext():out=evaluate(controls)
    assert not body._obbCache and '_obbInputs' not in vars(body)
    torch.testing.assert_close(out.double(),expected(tuple(v.double() for v in values)),rtol=0,atol=0)
    load=out.new_tensor([.7,-.3,.2,.5])
    with NoDouble() if dtype==torch.float32 else nullcontext():
        reverse=torch.autograd.grad(out,controls,load)
        again=evaluate(controls);other=torch.autograd.grad(again,controls,load)
    for a,b in zip(reverse,other):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for selected in [*range(len(values)),None]:
        ds=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(direction))
        with torch.autograd.forward_ad.dual_level(),(NoDouble() if dtype==torch.float32 else nullcontext()):
            primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(tuple(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds))))
        torch.testing.assert_close(primal,out,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5 if dtype==torch.float32 else 3e-9,atol=4e-6 if dtype==torch.float32 else 3e-10)
        eps=1e-5
        difference=(expected(tuple(v.double()+eps*d.double() for v,d in zip(values,ds)))-expected(tuple(v.double()-eps*d.double() for v,d in zip(values,ds))))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3 if dtype==torch.float32 else 3e-7,atol=4e-5 if dtype==torch.float32 else 3e-9)


def test_changed_box_bounds_rebuild_actual_provider_candidates():
    dtype=getattr(torch,os.environ.get('BOUNDARIES_TEST_PRECISION','float64'))
    rep=BoxRep((-.1,-.1),(.1,.1));body=Body(reps=[rep]);provider=AnalyticBoundary(Scene([body],DEVICE),box_mode='polygon')
    x=torch.tensor([[.2,0.]],device=DEVICE,dtype=dtype);h=torch.full((1,),.08,device=DEVICE,dtype=dtype)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(1,device=DEVICE,dtype=torch.int32))
    initial=provider.aggregate(ps,.08,KernelFunctions.Wendland2,laplacian=True)
    assert not initial.adj.bodies[0].valid.any() and not initial.out['lam'].any()
    rep.hi.add_(rep.hi.new_tensor([.15,0.]))
    updated=provider.aggregate(ps,.08,KernelFunctions.Wendland2,laplacian=True)
    fresh=AnalyticBoundary(Scene([Body(reps=[BoxRep(rep.lo,rep.hi)])],DEVICE),box_mode='polygon').aggregate(ps,.08,KernelFunctions.Wendland2,laplacian=True)
    assert updated.adj.bodies[0].valid.all() and updated.out['lam'].sum()>0
    for name in fresh.out:torch.testing.assert_close(updated.out[name],fresh.out[name],rtol=0,atol=0)


@pytest.mark.parametrize('kind',['box','surface'])
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA bounds replay')
def test_changed_bound_buffers_replay(kind):
    body,rep,values,evaluate,expected=fixture(kind)
    evaluate(values)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(values)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=evaluate(values)
    for v in values:v.add_(.03)
    graph.replay()
    torch.testing.assert_close(out,expected(values),rtol=0,atol=0)
    torch.testing.assert_close(out,evaluate(values),rtol=0,atol=0)
