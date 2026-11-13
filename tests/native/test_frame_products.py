"""Planar rigid-frame first-order products; tiny algebraic fixtures omit video."""
import os,gc
import pytest
import torch
from warpSPHBoundaries.native.frame import rigid_frame
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')


def inputs(n,b,dtype):
    i=torch.arange(n,device=DEVICE,dtype=dtype);body=torch.arange(b,device=DEVICE,dtype=dtype)
    x=torch.stack((.4*torch.sin(.17*i),.3*torch.cos(.13*i)),-1)
    C=torch.stack((.12*torch.sin(.7*body+.3),.08*torch.cos(.4*body)),-1)
    angle=.13+.3*body;cs=torch.stack((angle.cos(),angle.sin()),-1)
    V=torch.stack((.07*torch.sin(body+.1),.05*torch.cos(body+.4)),-1)
    w=.23+.03*body;A=.04*V+.001;alpha=.013-.007*body
    return tuple(t.requires_grad_() for t in (x,C,cs,V,w,A,alpha))


def directions(v):
    return tuple(.03*torch.cos(torch.arange(t.numel(),device=t.device,dtype=t.dtype)*.31).reshape(t.shape)*(t.abs()+.1) for t in v)


def jvp(v,ds,backend):
    with torch.autograd.forward_ad.dual_level():
        dual=[t if d is None else torch.autograd.forward_ad.make_dual(t,d) for t,d in zip(v,ds)]
        values=rigid_frame(*dual,backend=backend)
        both=[torch.autograd.forward_ad.unpack_dual(t) for t in values]
    return tuple(t.primal for t in both),tuple(t.tangent for t in both)


def close(a,b,dtype,gradient=False):
    atol,rtol=((4e-6,4e-5) if gradient else (6e-8,2e-6)) if dtype==torch.float32 else (2e-16,3e-14)
    torch.testing.assert_close(a.double(),torch.zeros_like(a).double() if b is None else b.double(),atol=atol,rtol=rtol)


def weights(out):
    return tuple(.5+.2*torch.cos(torch.arange(t.numel(),device=t.device,dtype=t.dtype).reshape(t.shape)*.13+k) for k,t in enumerate(out))


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('n,b',[(0,2),(7,1),(257,3),(960,2),(61440,2),(17,0)])
def test_primal_products_differences_transpose_and_ownership(dtype,n,b):
    v=inputs(n,b,dtype);ds=directions(v);out=rigid_frame(*v);ref=rigid_frame(*v,backend='torch')
    for a,r in zip(out,ref):close(a,r,dtype)
    p,t=jvp(v,ds,'native');_,rt=jvp(v,ds,'torch')
    for a,r in zip(p,out):torch.testing.assert_close(a,r,rtol=0,atol=0)
    for a,r in zip(t,rt):close(a,r,dtype)
    w=weights(out);g=torch.autograd.grad(out,v,w,retain_graph=True);rg=torch.autograd.grad(ref,v,w)
    for a,r in zip(g,rg):close(a,r,dtype,True)
    close(sum((a.double()*d.double()).sum() for a,d in zip(g,ds)),sum((a.double()*d.double()).sum() for a,d in zip(w,t)),dtype,True)
    wide=tuple(z.detach().double() for z in v);eps=1e-5
    plus=rigid_frame(*(z+eps*d.double() for z,d in zip(wide,ds)),backend='torch')
    minus=rigid_frame(*(z-eps*d.double() for z,d in zip(wide,ds)),backend='torch')
    for a,up,down in zip(t,plus,minus):
        torch.testing.assert_close(a.double(),(up-down)/(2*eps),atol=(6e-8 if dtype==torch.float32 else 2e-16)+2e-11,rtol=2e-6 if dtype==torch.float32 else 3e-14)
    old=[z.detach().clone() for z in out]
    changed=tuple(z+.003*(k+1) for k,z in enumerate(v))
    for a,r in zip(rigid_frame(*changed),rigid_frame(*changed,backend='torch')):close(a,r,dtype)
    for a,r in zip(out,old):torch.testing.assert_close(a,r,rtol=0,atol=0)
    for a,r in zip(torch.autograd.grad(out,v,w),g):torch.testing.assert_close(a,r,rtol=0,atol=0)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_strides_missing_tangents_cotangents_and_masks(dtype):
    base=inputs(17,3,dtype);v=[]
    for t in base:
        storage=t.new_empty((2*t.shape[0],*t.shape[1:]));view=storage[::2]
        with torch.no_grad():view.copy_(t)
        v.append(view.requires_grad_())
    ds=directions(v)
    for selected in range(7):
        sparse=tuple(d if k==selected else None for k,d in enumerate(ds))
        _,a=jvp(v,sparse,'native');_,b=jvp(v,sparse,'torch')
        for x,y in zip(a,b):close(x,y,dtype)
        leaves=tuple(t.detach().requires_grad_(k==selected) for k,t in enumerate(v))
        # Use one output at a time; other output cotangents stay absent.
        for field in range(4):
            o=rigid_frame(*leaves)[field];r=rigid_frame(*leaves,backend='torch')[field]
            bar=o.new_tensor(1.).expand_as(o)
            g=torch.autograd.grad(o,leaves[selected],bar)[0]
            ref=torch.autograd.grad(r,leaves[selected],bar,allow_unused=True)[0] if r.requires_grad else None
            close(g,torch.zeros_like(g) if ref is None else ref,dtype,True)


@pytest.fixture
def capture_safe_gc():
    gc.collect();enabled=gc.isenabled();gc.disable()
    try:yield
    finally:
        if enabled:gc.enable()


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA replay')
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_changed_primal_jvp_reverse_capture(dtype,capture_safe_gc):
    v=tuple(z.detach() for z in inputs(960,2,dtype));ds=directions(v)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):rigid_frame(*v);jvp(v,ds,'native')
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=rigid_frame(*v);_,t=jvp(v,ds,'native')
    for repeat in range(2):
        for k,z in enumerate(v):z.add_(.0003*(repeat+1)*(k+1))
        graph.replay()
        for a,r in zip(out,rigid_frame(*v,backend='torch')):close(a,r,dtype)
        for a,r in zip(t,jvp(v,ds,'torch')[1]):close(a,r,dtype)
    with torch.cuda.stream(stream):
        leaves=tuple(z.clone().requires_grad_() for z in v);w=weights(rigid_frame(*leaves))
        def reverse():return torch.autograd.grad(rigid_frame(*leaves),leaves,w)
        for _ in range(3):reverse()
    torch.cuda.current_stream().wait_stream(stream);back=torch.cuda.CUDAGraph()
    with torch.cuda.graph(back,stream=stream):grads=reverse()
    with torch.no_grad():
        for z in leaves:z.add_(.0002)
    back.replay();ref=torch.autograd.grad(rigid_frame(*leaves,backend='torch'),leaves,w)
    for a,r in zip(grads,ref):close(a,r,dtype,True)


def test_saved_versions_higher_order_and_metadata():
    v=inputs(7,2,torch.float32);out=rigid_frame(*v)
    with torch.no_grad():v[1].add_(.01)
    with pytest.raises(RuntimeError,match='modified by an inplace operation'):torch.autograd.grad(out[0].sum(),v[0])
    v=inputs(7,2,torch.float32);_,t=jvp(v,directions(v),'native')
    with pytest.raises(NotImplementedError,match='first-order'):torch.autograd.grad(t[1].sum(),v[0])
    for k,bad in [(0,v[0][:,:1]),(1,v[1].double()),(2,v[2][:1]),(4,v[4][:,None])]:
        changed=list(v);changed[k]=bad
        with pytest.raises(RuntimeError):rigid_frame(*changed)
    with pytest.raises(RuntimeError):rigid_frame(*v,threads=31)
    with pytest.raises(ValueError):rigid_frame(*v,backend='warp')


@pytest.mark.parametrize('threads',[32,64,256])
def test_configured_blocks_keep_native_products(threads):
    v=inputs(4097,2,torch.float64);ds=directions(v)
    out=rigid_frame(*v,threads=threads);w=weights(out)
    g=torch.autograd.grad(out,v,w);ref=torch.autograd.grad(rigid_frame(*v,backend='torch'),v,w)
    for a,b in zip(g,ref):close(a,b,torch.float64,True)
    with torch.autograd.forward_ad.dual_level():
        dual=tuple(torch.autograd.forward_ad.make_dual(t,d) for t,d in zip(v,ds))
        tangent=tuple(torch.autograd.forward_ad.unpack_dual(t).tangent for t in rigid_frame(*dual,threads=threads))
    for a,b in zip(tangent,jvp(v,ds,'torch')[1]):close(a,b,torch.float64)


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Native CUDA owner scope')
def test_scene_dispatch_scope_and_snapshot_cache(monkeypatch):
    from warpSPHBoundaries.native import frame
    from warpSPHBoundaries.scene.scene import Body,BoxRep,Scene
    from warpSPHBoundaries.scene.periodic import Periodic
    original=frame.rigid_frame;calls=[]
    def checked(*args,**kwargs):calls.append(args[0].dtype);return original(*args,**kwargs)
    monkeypatch.setattr(frame,'rigid_frame',checked)
    body=Body(reps=[BoxRep((-.2,-.2),(.2,.2))],dtype=torch.float32)
    scene=Scene([body],DEVICE);x=torch.tensor([[.1,.2],[.3,.4]],device=DEVICE,dtype=torch.float32)
    old=scene.kinematics(x,dtype=torch.float32)
    assert scene.kinematics(x,dtype=torch.float32) is old and len(calls)==1
    body.linearVelocity=body.linearVelocity+.01
    new=scene.kinematics(x,dtype=torch.float32)
    assert new is not old and len(calls)==2
    assert not torch.equal(old.velocity,new.velocity)
    scene.kinematics(x).local
    assert len(calls)==2 # Default FP64 retains the legacy owner.
    assert scene.kinematics(x,dtype=torch.float16).rel.dtype==torch.float16
    assert len(calls)==2 # Other storage precisions retain their previous route.
    scene.setPeriodic(Periodic((0.,0.),(1.,1.)),.1)
    scene.kinematics(x,dtype=torch.float32).local
    assert len(calls)==2
