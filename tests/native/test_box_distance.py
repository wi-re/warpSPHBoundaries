"""Native FP32 box distances: original formula, selected branches, first order."""
import os
from types import SimpleNamespace
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from warpSPHBoundaries.scene import AnalyticBoundary
from warpSPHBoundaries.scene.scene import Body, BoxRep, Scene, SurfaceRep
from warpSPHBoundaries.native.box_distance import signed_distance

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

class NoDouble(TorchDispatchMode):
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        from torch.utils._pytree import tree_flatten
        leaves,_=tree_flatten((args,kwargs or {}))
        assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
        result=func(*args,**(kwargs or {}))
        leaves,_=tree_flatten(result)
        assert not any(isinstance(x,torch.Tensor) and x.dtype==torch.float64 for x in leaves),func
        return result


def fixture(outside=False,captured=False):
    rep=BoxRep((-.6,-.4),(.5,.3),solid='outside' if outside else 'inside')
    body=Body(reps=[rep])
    scene=Scene([body],DEVICE)
    provider=AnalyticBoundary(scene,box_mode='polygon')
    def evaluate(values,reference=False):
        x,center,rotation,lo,hi=values
        body.center=center;rep.lo=lo;rep.hi=hi
        if captured:body._cs=(rotation[0],rotation[1])
        else:body.angle=rotation
        result=scene.signed_distance(x) if reference else provider.signed_distance(x)
        return torch.cat((result[0][:,None],result[1]),1)
    rotation=[.98,.19] if captured else .2
    values=[[[.85,.5],[-.65,-.1],[.12,.68],[.08,.02]],[.07,-.03],rotation,[-.6,-.4],[.5,.3]]
    return evaluate,tuple(torch.tensor(x,device=DEVICE,dtype=torch.float32) for x in values)


@pytest.mark.parametrize('outside',[False,True])
@pytest.mark.parametrize('captured',[False,True])
def test_box_primal_reverse_forward_independent_differences(outside,captured):
    evaluate,values=fixture(outside,captured)
    evaluate(values) # warm compilation/constants outside the strict dtype audit
    controls=tuple(x.clone().requires_grad_() for x in values)
    directions=tuple(torch.cos(torch.arange(x.numel(),device=DEVICE,dtype=x.dtype)+.3).reshape_as(x)*.03 for x in values)
    with NoDouble():output=evaluate(controls)
    torch.testing.assert_close(output.double(),evaluate(tuple(x.double() for x in values),True),rtol=4e-6,atol=4e-8)
    load=torch.cos(torch.arange(output.numel(),device=DEVICE,dtype=output.dtype)*.31).reshape_as(output)
    with NoDouble():reverse=torch.autograd.grad(output,controls,load)
    for selected in [*range(len(values)),None]:
        direction=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(directions))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            result=evaluate(tuple(torch.autograd.forward_ad.make_dual(x,d) for x,d in zip(controls,direction)))
            primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal,output,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,direction)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        plus=tuple(x.double()+eps*d.double() for x,d in zip(values,direction))
        minus=tuple(x.double()-eps*d.double() for x,d in zip(values,direction))
        difference=(evaluate(plus,True)-evaluate(minus,True))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


@pytest.mark.parametrize('outside',[False,True])
def test_box_selected_face_corner_and_threshold_products(outside):
    evaluate,values=fixture(outside)
    points=torch.tensor([[0.,0.],[.5,0.],[.5,.3],[.7,.3],[.50000006,0.]],device=DEVICE,dtype=torch.float32)
    values=(points,torch.zeros_like(values[1]),values[2]*0,values[3],values[4])
    controls=tuple(v.clone().requires_grad_() for v in values)
    output=evaluate(controls);load=torch.sin(torch.arange(output.numel(),device=DEVICE,dtype=output.dtype)).reshape_as(output)
    reverse=torch.autograd.grad(output,controls,load)
    reference_controls=tuple(v.double().requires_grad_() for v in values)
    reference=evaluate(reference_controls,True)
    reference_reverse=torch.autograd.grad(reference,reference_controls,load.double())
    torch.testing.assert_close(output.double(),reference,rtol=4e-6,atol=4e-8)
    for actual,expected in zip(reverse,reference_reverse):torch.testing.assert_close(actual.double(),expected,rtol=4e-5,atol=4e-6)


def test_tiny_box_distance_norm_does_not_square_underflow():
    evaluate,values=fixture()
    values=(torch.tensor([[3e-30,4e-30]],device=DEVICE,dtype=torch.float32),torch.zeros_like(values[1]),values[2]*0,
            torch.full_like(values[3],-1e-30),torch.full_like(values[4],1e-30))
    controls=tuple(v.clone().requires_grad_() for v in values)
    output=evaluate(controls);reverse=torch.autograd.grad(output[:,0].sum(),controls)
    expected_controls=tuple(v.double().requires_grad_() for v in values)
    expected=evaluate(expected_controls,True);expected_reverse=torch.autograd.grad(expected[:,0].sum(),expected_controls)
    torch.testing.assert_close(output.double(),expected,rtol=4e-6,atol=0)
    for actual,reference in zip(reverse,expected_reverse):torch.testing.assert_close(actual.double(),reference,rtol=4e-5,atol=4e-6)


def test_body_selection_ties_and_scattered_geometry_products():
    bodies=[Body(center=(0.,0.),reps=[BoxRep((-.2,-.2),(.2,.2))]),Body(center=(1.,0.),reps=[BoxRep((-.2,-.2),(.2,.2))])]
    scene=Scene(bodies,DEVICE)
    points=torch.tensor([[.5,.1],[.9,.05],[.1,.06]],device=DEVICE,dtype=torch.float32,requires_grad=True)
    for b in bodies:
        b.center=b.center.float().requires_grad_();b.angle=torch.tensor(0.,device=DEVICE,dtype=torch.float32)
        for rep in b.reps:rep.lo=rep.lo.float();rep.hi=rep.hi.float()
    d,n,covered,index=signed_distance(scene,points,want_body=True)
    assert index.tolist()==[0,1,0] and covered.all()
    gradient=torch.autograd.grad(d.sum(),(points,*[b.center for b in bodies]))
    assert all(g.isfinite().all() for g in gradient)
    expected=scene.signed_distance(points.double(),want_body=True)
    torch.testing.assert_close(d.double(),expected[0],rtol=4e-6,atol=4e-8)
    torch.testing.assert_close(n.double(),expected[1],rtol=4e-6,atol=4e-8)
    assert torch.equal(index,expected[3])
    _,_,_,selected=signed_distance(scene,points,body=1,want_body=True)
    assert (selected==1).all()


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay fixture')
def test_changed_query_pose_box_replay():
    evaluate,values=fixture()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(values)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):output=evaluate(values)
    with torch.no_grad():
        values[0].add_(.03);values[1].add_(.01);values[2].add_(.04)
        values[3].sub_(.02);values[4].add_(.01)
    graph.replay()
    torch.testing.assert_close(output,evaluate(values),rtol=0,atol=0)
    torch.testing.assert_close(output.double(),evaluate(tuple(v.double() for v in values),True),rtol=4e-6,atol=4e-8)


@pytest.mark.parametrize('outside',[False,True])
def test_box_surface_keeps_live_geometry_and_refreshes_versions(outside):
    rep=BoxRep((-.6,-.4),(.5,.3),solid='outside' if outside else 'inside').to(DEVICE)
    original=rep.surface()
    with torch.no_grad():rep.hi.add_(.01)
    assert rep.surface() is not original
    lo=rep.lo.clone().requires_grad_();hi=rep.hi.clone().requires_grad_()
    rep.lo,rep.hi=lo,hi
    surface=rep.surface();again=rep.surface()
    assert surface is not again and surface.vertices.requires_grad
    weights=torch.arange(8,device=DEVICE,dtype=torch.float64).reshape(4,2)*.13
    gradient=torch.autograd.grad(surface.vertices,(lo,hi),weights)
    def expected(lo,hi):
        vertices=torch.stack((torch.stack((lo[0],lo[1])),torch.stack((hi[0],lo[1])),
                              torch.stack((hi[0],hi[1])),torch.stack((lo[0],hi[1]))))
        return vertices.flip(0) if outside else vertices
    torch.testing.assert_close(surface.vertices,expected(lo,hi),rtol=0,atol=0)
    reference=torch.autograd.grad(expected(lo,hi),(lo,hi),weights)
    for actual,ref in zip(gradient,reference):torch.testing.assert_close(actual,ref,rtol=0,atol=0)
    direction=(lo.new_tensor([.03,-.02]),hi.new_tensor([.02,.01]))
    with torch.autograd.forward_ad.dual_level():
        rep.lo=torch.autograd.forward_ad.make_dual(lo,direction[0]);rep.hi=torch.autograd.forward_ad.make_dual(hi,direction[1])
        value,tangent=torch.autograd.forward_ad.unpack_dual(rep.surface().vertices)
    eps=1e-5
    difference=(expected(lo+eps*direction[0],hi+eps*direction[1])-expected(lo-eps*direction[0],hi-eps*direction[1]))/(2*eps)
    torch.testing.assert_close(tangent,difference,rtol=3e-7,atol=3e-9)


def test_subnormal_distance_products_keep_unit_direction():
    from warpSPHBoundaries.native.box_distance import _BoxDistance
    points=torch.tensor([[3e-44,4e-44]],device=DEVICE,dtype=torch.float32,requires_grad=True)
    geometry=torch.tensor([[0.,0.,1.,0.,-1e-44,-1e-44,1e-44,1e-44]],device=DEVICE,dtype=torch.float32)
    flags=torch.tensor([False],device=DEVICE)
    _BoxDistance.apply(points,geometry,flags) # warm compilation
    with NoDouble():
        output,_=_BoxDistance.apply(points,geometry,flags)
        reverse=torch.autograd.grad(output[:,0].sum(),points)[0]
    q=points.detach().double()-geometry.double()[:,6:8]
    reference=q/q.norm(dim=1,keepdim=True)
    torch.testing.assert_close(output[:,0],q.norm(dim=1).float(),rtol=0,atol=0)
    torch.testing.assert_close(reverse.double(),reference,rtol=4e-5,atol=4e-6)
    direction=points.new_tensor([[.03,-.02]])
    with torch.autograd.forward_ad.dual_level(),NoDouble():
        value,_=_BoxDistance.apply(torch.autograd.forward_ad.make_dual(points,direction),geometry,flags)
        primal,tangent=torch.autograd.forward_ad.unpack_dual(value)
    torch.testing.assert_close(primal,output,rtol=0,atol=0)
    torch.testing.assert_close((reverse*direction).sum(),tangent[:,0].sum(),rtol=4e-5,atol=4e-6)
    eps=1e-48
    difference=((q+eps*direction.double()).norm(dim=1)-(q-eps*direction.double()).norm(dim=1))/(2*eps)
    torch.testing.assert_close(tangent[:,0].double(),difference,rtol=4e-3,atol=4e-5)
