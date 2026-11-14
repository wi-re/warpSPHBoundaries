"""First-order native polygon consumer products on independent directions.

Discrete membership and maximum ties are selected branches. Every continuous
query/support/pose/field control is exercised separately as well as together.
"""
import os
import pytest
import torch
from warpSPHCore import ParticleState, KernelFunctions
from warpSPHBoundaries.native import EdgePlan, edge_channels
from warpSPHBoundaries.scene import AnalyticBoundary
from warpSPHBoundaries.scene.scene import Body, Scene, SurfaceRep
from warpSPHBoundaries.scene.fused import WallOutput

DEVICE = os.environ.get('BOUNDARIES_TEST_DEVICE', 'cpu')
PRECISION = os.environ.get('BOUNDARIES_TEST_PRECISION', 'float64')
DTYPE = getattr(torch, PRECISION)


def products(fn, values, *, numerical=True, tolerance=1e-7):
    values = tuple(v.clone().requires_grad_() for v in values)
    gen = torch.Generator(device=DEVICE).manual_seed(902)
    directions = tuple(torch.randn(v.shape, dtype=v.dtype, device=v.device, generator=gen) * .1 for v in values)
    output = fn(*values)
    load = torch.randn(output.shape, dtype=output.dtype, device=output.device, generator=gen)
    reverse = torch.autograd.grad(output, values, load)
    with torch.autograd.forward_ad.dual_level():
        result = fn(*(torch.autograd.forward_ad.make_dual(v, d) for v, d in zip(values, directions)))
        primal, tangent = torch.autograd.forward_ad.unpack_dual(result)
    torch.testing.assert_close(primal, output, rtol=0, atol=0)
    transpose = sum((g.double() * d.double()).sum() for g, d in zip(reverse, directions))
    torch.testing.assert_close(transpose, (load.double() * tangent.double()).sum(), rtol=2e-5 if PRECISION == 'float32' else 2e-11, atol=2e-6 if PRECISION == 'float32' else 2e-11)
    assert tangent.isfinite().all() and all(g.isfinite().all() for g in reverse)
    if numerical:
        # Central differences are independent of the native analytic products.
        eps = 2e-3 if PRECISION == 'float32' else 1e-4
        for control in range(len(values)):
            direction = tuple(d if k == control else torch.zeros_like(d) for k, d in enumerate(directions))
            with torch.autograd.forward_ad.dual_level():
                one = fn(*(torch.autograd.forward_ad.make_dual(v, d) for v, d in zip(values, direction)))
                one = torch.autograd.forward_ad.unpack_dual(one).tangent
            with torch.no_grad():
                plus = fn(*(v + eps * d for v, d in zip(values, direction)))
                minus = fn(*(v - eps * d for v, d in zip(values, direction)))
            torch.testing.assert_close(one, (plus-minus)/(2*eps), rtol=tolerance, atol=tolerance)
    return output


@pytest.mark.parametrize('stable', [False, (16, 8)])
@pytest.mark.parametrize('kernel', ['w2', 'w4'])
def test_edge_geometry_products(stable, kernel):
    x = torch.tensor([[.13,.22],[.67,.1]], device=DEVICE, dtype=DTYPE)
    h = torch.tensor([.71,.65], device=DEVICE, dtype=DTYPE)
    v = torch.tensor([[-.5,-.4],[.6,-.4],[.6,.2],[-.5,.2]], device=DEVICE, dtype=DTYPE)
    edges = torch.tensor([[0,1],[1,2],[2,3],[3,0],[0,0]], device=DEVICE)
    q = torch.tensor([0]*5+[1]*5+[-999], device=DEVICE)
    e = torch.tensor(list(range(5))*2+[-1], device=DEVICE)
    plan = EdgePlan(kernel, device=DEVICE, precision=PRECISION, stable=stable)
    fn = lambda x,h,v: edge_channels(q,e,x,h,v,edges,kernel,device=DEVICE,plan=plan)
    if PRECISION == 'float32' and stable is False:
        with pytest.raises(NotImplementedError, match='Raw FP32 monomial'):
            fn(x.requires_grad_(),h,v)
        return
    products(fn, (x,h,v), tolerance=2e-3 if PRECISION == 'float32' else 1e-7)
    # Live and non-live primals use the same fixed-order evaluator.
    a = fn(x,h,v)
    b = fn(x.requires_grad_(),h.requires_grad_(),v.requires_grad_())
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert not b[-1].count_nonzero()


def scene_outputs(x, h, center, angle, axis, vertices, *, contact=False, outside=False):
    edges = torch.tensor([[0,1],[1,2],[2,3],[3,0]],device=DEVICE,dtype=torch.int32)
    rep = SurfaceRep(vertices,edges.flip(1) if outside else edges,background=int(outside),conditioned=False)
    provider = AnalyticBoundary(Scene([Body(center=center,angle=angle,reps=[rep])],DEVICE))
    ps = ParticleState(positions=x, supports=h, masses=torch.ones_like(h), densities=torch.ones_like(h), kinds=torch.zeros(len(h),dtype=torch.int32,device=DEVICE))
    wall = provider.aggregate(ps,1.,KernelFunctions.Wendland2,laplacian=True)
    if contact:
        result = [wall.cone_area(axis,.7), wall.cone_area(axis,torch.pi), wall.dir_extreme(axis[None])]
    else:
        result = list(wall.out.values())
        result.extend(wall.evaluate((WallOutput('A',0,'a1g1'),WallOutput('m1',0,'m1'),WallOutput('m2',0,'m2')),axis[None]).values())
        result.append(wall.evaluate((WallOutput('only_m2',0,'m2'),))['only_m2'])
    return torch.cat([v.reshape(-1) for v in result])


@pytest.mark.parametrize('contact', [False, True])
@pytest.mark.parametrize('outside', [False, True])
def test_actual_polygon_pose_support_field_products(monkeypatch, contact, outside):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    values = (torch.tensor([[.1,.4],[.7,.1],[3.,3.]],device=DEVICE,dtype=DTYPE),
              torch.tensor([.7,.65,.5],device=DEVICE,dtype=DTYPE),
              torch.tensor([.07,-.1],device=DEVICE,dtype=DTYPE),torch.tensor(.2,device=DEVICE,dtype=DTYPE),
              torch.tensor([[.2,-1.],[.1,-.9],[.3,.1]],device=DEVICE,dtype=DTYPE),
              torch.tensor([[-.5,-.4],[.6,-.4],[.6,.2],[-.5,.2]],device=DEVICE,dtype=DTYPE))
    fn = lambda *args: scene_outputs(*args, contact=contact, outside=outside)
    products(fn,values,tolerance=3e-3 if PRECISION == 'float32' else 2e-7)
    torch.testing.assert_close(fn(*values),fn(*(v.clone().requires_grad_() for v in values)),rtol=0,atol=0)


def test_empty_inactive_edge_products():
    plan = EdgePlan('w2',device=DEVICE,precision=PRECISION)
    x = torch.empty((0,2),device=DEVICE,dtype=DTYPE,requires_grad=True)
    h = torch.empty(0,device=DEVICE,dtype=DTYPE,requires_grad=True)
    v = torch.empty((0,2),device=DEVICE,dtype=DTYPE,requires_grad=True)
    y = edge_channels([],[],x,h,v,torch.empty((0,2),device=DEVICE,dtype=torch.long),'w2',device=DEVICE,plan=plan)
    assert y.shape==(0,9)
    assert all(g.numel()==0 for g in torch.autograd.grad(y.sum(),(x,h,v)))
    inactive=edge_channels([-999],[-1],x,h,v,torch.empty((0,2),device=DEVICE,dtype=torch.long),'w2',device=DEVICE,plan=plan)
    assert not inactive.count_nonzero()
    assert all(g.numel()==0 for g in torch.autograd.grad(inactive.sum(),(x,h,v)))


def test_surface_cache_rebuild_and_live_kinematics(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    vertices=torch.tensor([[-.5,-.4],[.6,-.4],[.6,.2],[-.5,.2]],device=DEVICE,dtype=DTYPE)
    edges=torch.tensor([[0,1],[1,2],[2,3],[3,0]],device=DEVICE,dtype=torch.int32)
    rep=SurfaceRep(vertices,edges,conditioned=False)
    body=Body(center=(.07,-.1),angle=.2,reps=[rep])
    provider=AnalyticBoundary(Scene([body],DEVICE))
    x=torch.tensor([[.1,.4],[.7,.1]],device=DEVICE,dtype=DTYPE)
    h=torch.full((2,),.7,device=DEVICE,dtype=DTYPE)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(2,device=DEVICE,dtype=torch.int32))
    old=provider.aggregate(ps,1.,KernelFunctions.Wendland2)
    assert rep._fixedStatic
    rep.vertices=rep.vertices+rep.vertices.new_tensor([.12,-.03])
    actual=provider.aggregate(ps,1.,KernelFunctions.Wendland2)
    fresh=AnalyticBoundary(Scene([Body(center=body.center,angle=body.angle,reps=[SurfaceRep(rep.vertices,edges,conditioned=False)])],DEVICE))
    expected=fresh.aggregate(ps,1.,KernelFunctions.Wendland2)
    for key in expected.out:torch.testing.assert_close(actual.out[key],expected.out[key],rtol=0,atol=0)
    assert not torch.equal(old.out['lam'],actual.out['lam'])
    # Reusing the same position storage after warming must create a new tape.
    provider.scene.kinematics(x)
    x.requires_grad_()
    first=provider.aggregate(ps,1.,KernelFunctions.Wendland2).out['lam'].sum()
    torch.autograd.grad(first,x)
    second=provider.aggregate(ps,1.,KernelFunctions.Wendland2).out['lam'].sum()
    assert torch.autograd.grad(second,x)[0].isfinite().all()


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay')
def test_changed_query_support_pose_replay(monkeypatch):
    monkeypatch.setenv('WARPSPHBOUNDARIES_BACKEND','native')
    rep=SurfaceRep.box((-.5,-.4),(.6,.2))
    body=Body(center=(.07,-.1),reps=[rep])
    scene=Scene([body],DEVICE)
    body.angle=torch.tensor(.2,device=DEVICE,dtype=torch.float64)
    provider=AnalyticBoundary(scene)
    x=torch.tensor([[.1,.4],[.7,.1]],device=DEVICE,dtype=DTYPE)
    h=torch.full((2,),.7,device=DEVICE,dtype=DTYPE)
    ps=ParticleState(positions=x,supports=h,masses=h,densities=h,kinds=torch.zeros(2,device=DEVICE,dtype=torch.int32))
    axis=torch.tensor([[.3,-1.],[1.,.2]],device=DEVICE,dtype=DTYPE)
    def evaluate():
        wall=provider.aggregate(ps,1.,KernelFunctions.Wendland2,laplacian=True)
        return [*wall.out.values(),wall.cone_area(axis,.7),wall.dir_extreme(axis[None])]
    evaluate()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):captured=evaluate()
    x.add_(.03);h.mul_(.94);body.center.add_(.02);body.angle.add_(.04)
    graph.replay()
    snapshot=[v.clone() for v in captured]
    expected=evaluate()
    for a,b in zip(snapshot,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('stable',[False,(16,8)])
def test_collinear_outside_segment_transverse_products(stable):
    # Collinear with the supporting line, but strictly outside the segment:
    # membership/winding are unchanged and the transverse derivative is smooth.
    if PRECISION=='float32' and stable is False:
        return  # raw monomial AD rejection is exercised above
    x=torch.tensor([[.8,.2]],device=DEVICE,dtype=DTYPE)
    h=torch.tensor([.7],device=DEVICE,dtype=DTYPE)
    v=torch.tensor([[-.5,.2],[.6,.2]],device=DEVICE,dtype=DTYPE)
    plan=EdgePlan('w2',device=DEVICE,precision=PRECISION,stable=stable)
    fn=lambda x,h,v:edge_channels([0],[0],x,h,v,[[0,1]],'w2',device=DEVICE,plan=plan)
    products(fn,(x,h,v),tolerance=2e-3 if PRECISION=='float32' else 1e-7)
