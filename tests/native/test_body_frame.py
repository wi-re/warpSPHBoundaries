"""Typed rigid frames: independent real-valued products, cache and replay."""
import os
import pytest
import torch
from warpSPHBoundaries.scene.scene import Body, BoxRep, Scene
from warpSPHBoundaries.scene.periodic import Periodic
from .test_box_distance import NoDouble

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')


def fixture(captured=False,periodic=False):
    bodies=[Body(reps=[BoxRep((-.2,-.1),(.2,.1))]) for _ in range(2)]
    scene=Scene(bodies,DEVICE)
    if periodic:scene.setPeriodic(Periodic((0.,0.),(1.,1.),(True,False)),.1)
    values=([[.18,.12],[.52,.31],[-.17,.72]], [[.11,.03],[-.08,.12]],
            [[.98,.17],[.94,-.32]] if captured else [.17,-.32],
            [[.2,-.1],[-.3,.4]], [.2,-.3], [[.03,-.04],[.02,.07]], [.04,-.02])
    values=tuple(torch.tensor(v,device=DEVICE,dtype=torch.float32) for v in values)
    def evaluate(values,dtype=torch.float32,reference=False):
        x,C,rot,V,w,A,alpha=values
        for i,b in enumerate(bodies):
            b.center=C[i];b.linearVelocity=V[i];b.angularVelocity=w[i]
            b.linearAcceleration=A[i];b.angularAcceleration=alpha[i]
            if captured:b._cs=(rot[i,0],rot[i,1])
            else:b.angle=rot[i]
        if reference:
            # Independent matrix rigid map, including nearest periodic image.
            rel=x[None]-C[:,None]
            if periodic:
                rel=torch.stack((rel[...,0]-rel[...,0].round(),rel[...,1]),-1)
            c,s=(rot[:,0],rot[:,1]) if captured else (rot.cos(),rot.sin())
            R=torch.stack((c,-s,s,c),-1).reshape(2,2,2)
            image=x[None].expand(2,-1,-1) if not periodic else C[:,None]+rel
            local=(image-C[:,None]) @ R
            J=rel.new_tensor([[0.,1.],[-1.,0.]])
            perp=rel @ J
            velocity=V[:,None]+w[:,None,None]*perp
            acceleration=A[:,None]+alpha[:,None,None]*perp-w[:,None,None]**2*rel
            outputs=(rel,local,velocity,acceleration)
        else:
            kin=scene.kinematics(x,dtype=dtype)
            outputs=(kin.rel,kin.local,kin.velocity,kin.acceleration)
        return torch.cat([t.reshape(-1) for t in outputs])
    return scene,evaluate,values


@pytest.mark.parametrize('captured',[False,True])
@pytest.mark.parametrize('periodic',[False,True])
def test_fp32_frame_independent_products(captured,periodic):
    scene,evaluate,values=fixture(captured,periodic)
    controls=tuple(v.clone().requires_grad_() for v in values)
    direction=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=v.dtype)+.2).reshape_as(v)*.03 for v in values)
    evaluate(values) # warm constants
    with NoDouble():output=evaluate(controls)
    reference=evaluate(tuple(v.double() for v in values),reference=True)
    torch.testing.assert_close(output.double(),reference,rtol=4e-6,atol=4e-8)
    load=torch.sin(torch.arange(output.numel(),device=DEVICE,dtype=output.dtype)*.31)
    with NoDouble():reverse=torch.autograd.grad(output,controls,load)
    for selected in [*range(len(values)),None]:
        ds=tuple(d if selected is None or i==selected else torch.zeros_like(d) for i,d in enumerate(direction))
        with torch.autograd.forward_ad.dual_level(),NoDouble():
            result=evaluate(tuple(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds)))
            primal,tangent=torch.autograd.forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal,output,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        difference=(evaluate(tuple(v.double()+eps*d.double() for v,d in zip(values,ds)),reference=True)-evaluate(tuple(v.double()-eps*d.double() for v,d in zip(values,ds)),reference=True))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3,atol=4e-5)


def test_frame_dtype_cache_and_legacy_fp64_contract():
    scene,evaluate,values=fixture()
    evaluate(values)
    x=values[0];k=scene.kinematics(x,dtype=torch.float32)
    assert scene.kinematics(x,dtype=torch.float32) is k
    old=scene.kinematics(x.double())
    assert old is not k and old.rel.dtype==torch.float64
    for i,b in enumerate(scene.bodies):
        # Original default remains the per-body FP64 formula even for FP32 body fields.
        torch.testing.assert_close(old.rel[i],b.relative(x.double()),rtol=0,atol=0)
    values[1].add_(.01)
    assert scene.kinematics(x,dtype=torch.float32) is not k
    with torch.autograd.forward_ad.dual_level():
        scene.bodies[0].center=torch.autograd.forward_ad.make_dual(scene.bodies[0].center,torch.ones(2,device=DEVICE))
        assert scene.kinematics(x,dtype=torch.float32) is not scene.kinematics(x,dtype=torch.float32)
    from warpSPHBoundaries.scene.scene import BodyKinematics
    t=torch.tensor(.3,device=DEVICE,requires_grad=True)
    with NoDouble():mixed=BodyKinematics._scalars([.2,t],x.device,torch.float32)
    torch.testing.assert_close(torch.autograd.grad(mixed.sum(),t)[0],torch.ones_like(t),rtol=0,atol=0)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA frame replay')
def test_changed_frame_inputs_replay():
    scene,evaluate,values=fixture()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):evaluate(values)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):output=evaluate(values)
    for i,v in enumerate(values):v.add_(.003*(i+1))
    graph.replay()
    torch.testing.assert_close(output,evaluate(values),rtol=0,atol=0)
    torch.testing.assert_close(output.double(),evaluate(tuple(v.double() for v in values),reference=True),rtol=4e-6,atol=4e-8)


def test_frame_cache_owns_body_tensor_identity_inputs():
    import gc
    import weakref
    scene,evaluate,values=fixture()
    evaluate(values)
    x=values[0]
    body=scene.bodies[0]
    body.linearVelocity=body.linearVelocity.clone()
    reference=weakref.ref(body.linearVelocity)
    old=scene.kinematics(x,dtype=torch.float32)
    body.linearVelocity=body.linearVelocity+.1
    gc.collect()
    assert reference() is not None
    fresh=scene.kinematics(x,dtype=torch.float32)
    assert fresh is not old
    del old
    gc.collect()
    assert reference() is None
