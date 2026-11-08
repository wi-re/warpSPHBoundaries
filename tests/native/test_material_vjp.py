"""Supplied-input native material VJPs; fixed field/geometry caches."""
import os,subprocess,sys
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHBoundaries.native.material import ResistanceMaterial,AffineResistanceMaterial
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*args,**kwargs):raise AssertionError('Warp launch or hot-path allocation/readback')

def make(d=2,affine=False,precision='float64',method='analytic',preparation='host',degree=1,kernel='w2',queries=None,periods=None):
    g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)]),np.vstack([np.ones(d)*3,np.ones(d)*3+2*np.eye(d)])],d)
    rng=np.random.default_rng(321);A=__import__('math').comb(degree+d,d);controls=rng.normal(size=(2,A,d));factors=rng.normal(size=(2,A if degree==3 else 1,d,d));D=factors@factors.swapaxes(-1,-2)+np.eye(d)*.2
    factory=AffineResistanceMaterial if affine else ResistanceMaterial
    model=factory(g,D,controls,velocity_degree=degree,resistance_degree=3 if degree==3 else 0);b=model.prepare(np.array([[.2]*d,[.3]*d,[8.]*d]) if queries is None else queries,1.,precision=precision,device=DEVICE,method=method,preparation=preparation,kernel=kernel,periods=periods)
    n=len(b.batch.queries);tensor=lambda x:torch.tensor(x,device=DEVICE,dtype=b.batch.values.dtype)
    u=tensor(rng.normal(size=(n,d)));m=tensor(np.linspace(.4,.8,n));L=tensor(rng.normal(size=(n,d,d))*.2) if affine else None
    bars=[tensor(rng.normal(size=tuple(t.shape))) for t in (b.force,b.reaction,b.power)]
    gb=tensor(rng.normal(size=(n,d,d))) if affine else None;bb=tensor(rng.normal(size=(n,d))) if affine else None
    return b,u,m,L,bars,gb,bb

def dense_objective(b,u,m,L,bars,gb,bb):
    """Independent tensor contraction/autodiff reference, no native VJP loops."""
    cache=b.batch;d=cache.evaluator.geometry.dimension;E,A,_=b.reaction.shape;C=cache.columns;q=cache.pq.long();ei=cache.pe.long();P=len(q);o=b.material.offsets
    values=cache.values.detach().double();pairs=cache.pairs.detach().double();rel=cache.evaluation_queries.detach().double()[:,:d]
    fb,rb,pb=(x.detach().double() for x in bars)
    R=pairs[:,o[2]:o[3]].reshape(P,A,d,d);s=pairs[:,o[3]:o[4]].reshape(P,A,d)
    reaction_pair=torch.einsum('paik,pk->pai',R,u[q])-s
    if not b.affine:
        D=values[:,:d*d].reshape(-1,d,d);v=values[:,o[1]:o[2]]
        residual=torch.einsum('nik,nk->ni',D,u)-v
        force=-m[:,None]*residual
        power=m*(values[:,o[4]]+torch.einsum('ni,ni->n',u,residual-v))
        extra=0
    else:
        ao=b.material.affine_offsets
        D=pairs[:,:d*d].reshape(P,d,d);v=pairs[:,o[1]:o[2]]
        z=pairs[:,ao[1]:ao[2]].reshape(P,d,d,d)
        zz=pairs[:,ao[2]:ao[3]].reshape(P,d,d,d,d)
        first=z-D[:,:,:,None]*rel[:,None,None,:]
        second=zz-z[:,:,:,None,:]*rel[:,None,None,:,None]-z[:,:,:,:,None]*rel[:,None,None,None,:]+D[:,:,:,None,None]*rel[:,None,None,:,None]*rel[:,None,None,None,:]
        c=pairs[:,ao[3]:ao[4]].reshape(P,d,d)-v[:,:,None]*rel[:,None,:]
        correction=torch.einsum('pikj,pkj->pi',first,L[q])
        residual=torch.einsum('pik,pk->pi',D,u[q])+correction-v
        moment=torch.einsum('pikj,pk->pij',first,u[q])+torch.einsum('pikjl,pkl->pij',second,L[q])-c
        force=torch.zeros_like(u).index_add(0,q,-m[q,None]*residual)
        gradient=torch.zeros_like(L).index_add(0,q,-m[q,None,None]*moment)
        rhs=torch.zeros_like(u).index_add(0,q,v-correction)
        energy=pairs[:,o[4]]+torch.einsum('pi,pi->p',u[q],residual-v)+torch.einsum('pij,pij->p',L[q],moment-c)
        power=torch.zeros_like(m).index_add(0,q,m[q]*energy)
        rz=pairs[:,ao[4]:ao[5]].reshape(P,A,d,d,d)-R[:,:,:,:,None]*rel[:,None,None,None,:]
        reaction_pair=reaction_pair+torch.einsum('paikl,pkl->pai',rz,L[q])
        extra=(gradient*gb).sum()+(rhs*bb).sum()
    reaction=torch.zeros((E,A,d),dtype=u.dtype,device=u.device).index_add(0,ei,m[q,None,None]*reaction_pair)
    return (force*fb).sum()+(reaction*rb).sum()+(power*pb).sum()+extra

def vjp(b,u,m,L,bars,gb,bb):return b.apply_vjp_device(u,m,*bars,L,gradient_bar=gb,forcing_bar=bb)

def objective_forward(b,u,m,L,bars,gb,bb):
    if b.affine:
        f,g,r,p=b.apply_device(u,m,L);return (f*bars[0]).sum()+(r*bars[1]).sum()+(p*bars[2]).sum()+(g*gb).sum()+(b.rhs*bb).sum()
    f,r,p=b.apply_device(u,m);return (f*bars[0]).sum()+(r*bars[1]).sum()+(p*bars[2]).sum()

@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
@pytest.mark.parametrize('degree',[1,3])
def test_dense_autodiff_and_directional_forward_difference(monkeypatch,d,affine,precision,tol,degree):
    monkeypatch.setattr(wp,'launch',reject)
    for kernel in ('w2','w4'):
        b,u,m,L,bars,gb,bb=make(d,affine,precision,degree=degree,kernel=kernel);out=vjp(b,u,m,L,bars,gb,bb)
        inputs=[t.detach().double().clone().requires_grad_() for t in (u,m,*((L,) if affine else ()))]
        ref=torch.autograd.grad(dense_objective(b,*inputs[:2],inputs[2] if affine else None,bars,gb.double() if affine else None,bb.double() if affine else None),inputs)
        for got,want in zip(out[:2]+((out.velocity_gradient,) if affine else ()),ref):torch.testing.assert_close(got.double(),want,atol=tol,rtol=tol)
        assert not out.velocity[-1].any() and not out.masses[-1].any()
        if precision=='float64':
            directions=[torch.randn_like(t) for t in (u,m,*((L,) if affine else ()))];eps=1e-6;snap=[x.clone() for x in out if x is not None];results=[]
            for sign in (1,-1):
                perturbed=[x+sign*eps*v for x,v in zip((u,m,*((L,) if affine else ())),directions)]
                results.append(objective_forward(b,*perturbed[:2],perturbed[2] if affine else None,bars,gb,bb).item())
            dot=sum(float((bar*direction).sum()) for bar,direction in zip(snap,directions));assert abs((results[0]-results[1])/(2*eps)-dot)<1e-7*(1+abs(dot))

@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('method,d,preparation',[('conditioned_boundary',2,'host'),('tet_quadrature',3,'host'),('tet_quadrature',3,'device')])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_ordinary_cache_routes(monkeypatch,affine,method,d,preparation,precision,tol):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb=make(d,affine,precision,method,preparation,queries=np.array([[.2]*d]));out=vjp(b,u,m,L,bars,gb,bb)
    inputs=[t.detach().double().clone().requires_grad_() for t in (u,m,*((L,) if affine else ()))]
    ref=torch.autograd.grad(dense_objective(b,*inputs[:2],inputs[2] if affine else None,bars,gb.double() if affine else None,bb.double() if affine else None),inputs)
    for got,want in zip(out[:2]+((out.velocity_gradient,) if affine else ()),ref):torch.testing.assert_close(got.double(),want,atol=tol,rtol=tol)

@pytest.mark.parametrize('d',[2,3])
def test_uniform_full_support_exact_force_and_dissipation(monkeypatch,d):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),8*np.eye(d)])],d);D=np.eye(d)*2+.2;us=np.arange(d)*.1
    b=ResistanceMaterial(g,[[D]],np.tile(us,(1,d+1,1))).prepare([[1.]*d],.2,device=DEVICE)
    dtype=b.batch.values.dtype;t=lambda a:torch.tensor(np.asarray(a),device=DEVICE,dtype=dtype);u=t([np.arange(d)+.3]);m=t([.7]);fb=t([np.arange(d)-.2]);pb=t([.4]);rb=torch.zeros_like(b.reaction);out=b.apply_vjp_device(u,m,fb,rb,pb)
    residual=t([D@(u.cpu().numpy()[0]-us)]);du=-m[:,None]*(fb@t(D))+2*m[:,None]*pb[:,None]*residual;dm=-(fb*residual).sum(1)+pb*((u-t(us))*residual).sum(1)
    torch.testing.assert_close(out.velocity,du,atol=1e-10,rtol=1e-10);torch.testing.assert_close(out.masses,dm,atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize('affine',[False,True])
def test_periodic_empty_zero_mass_hot_and_validation(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb=make(affine=affine,queries=np.array([[.2,.2],[6.2,.2]]),periods=(6.,0.));out=vjp(b,u,m,L,bars,gb,bb);snap=[x.clone() if x is not None else None for x in out];before=b.bytes
    with monkeypatch.context() as guard:
        for name in ('empty','empty_like','zeros','zeros_like','tensor'):guard.setattr(torch,name,reject)
        guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject);again=vjp(b,u,m,L,bars,gb,bb)
    assert b.bytes==before
    for got,want in zip(again,snap):
        if got is not None:torch.testing.assert_close(got,want,atol=0,rtol=0)
    with pytest.raises(ValueError):vjp(b,out.velocity,m,L,bars,gb,bb)
    with pytest.raises(ValueError):vjp(b,u[:,0],m,L,bars,gb,bb)
    with pytest.raises(NotImplementedError):vjp(b,u.clone().requires_grad_(),m,L,bars,gb,bb)
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(NotImplementedError):vjp(b,torch.autograd.forward_ad.make_dual(u,torch.ones_like(u)),m,L,bars,gb,bb)
    m.zero_();out=vjp(b,u,m,L,bars,gb,bb);assert not out.velocity.any()
    if affine:
        # Forcing = b-first:L is independent of mass; its pullback remains.
        assert out.velocity_gradient.any()
        bb.zero_();out=vjp(b,u,m,L,bars,gb,bb);assert not out.velocity_gradient.any()
    b,u,m,L,bars,gb,bb=make(affine=affine,queries=np.empty((0,2)));out=vjp(b,u,m,L,bars,gb,bb);assert not out.velocity.numel() and not out.masses.numel()

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA material VJP replay')
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_actual_mutable_inputs_and_loads_cuda_graph(monkeypatch,affine,d,precision):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb=make(d,affine,precision);out=vjp(b,u,m,L,bars,gb,bb);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):vjp(b,u,m,L,bars,gb,bb)
    u.add_(.2);m.mul_(.7);bars[0].mul_(2);bars[1].add_(.1);bars[2].mul_(.3)
    if affine:L.mul_(.4);gb.add_(.1);bb.mul_(2)
    graph.replay();saved=[t.clone() for t in out if t is not None];expected=vjp(b,u,m,L,bars,gb,bb)
    for got,want in zip(saved,[t for t in expected if t is not None]):torch.testing.assert_close(got,want,atol=0,rtol=0)

def test_cold_vjp_without_warp_or_core():
    code='''import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,NoWarp())
import numpy as np,torch
from warpSPHBoundaries.native import ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.fluxbridge import Geometry
for factory in (ResistanceMaterial,AffineResistanceMaterial):
 b=factory(Geometry([[[0,0],[2,0],[0,2]]],2),[[np.eye(2)]],np.zeros((1,3,2))).prepare([[.2,.2]],1.)
 u=torch.ones_like(b.force);m=torch.ones_like(b.power);L=torch.zeros_like(b.gradient_load) if b.affine else None
 out=b.apply_vjp_device(u,m,torch.ones_like(u),torch.ones_like(b.reaction),torch.ones_like(m),L)
 assert torch.isfinite(out.velocity).all() and torch.isfinite(out.masses).all()
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',TORCH_EXTENSIONS_DIR=env['TORCH_EXTENSIONS_DIR']+'-import');subprocess.run([sys.executable,'-c',code],check=True,env=env)

@pytest.mark.parametrize('affine',[False,True])
def test_optional_loads_shape_resource_and_direct_kernel_validation(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb=make(affine=affine)
    expected=vjp(b,u,m,L,bars,torch.zeros_like(gb) if affine else None,torch.zeros_like(bb) if affine else None)
    saved=[x.clone() for x in expected if x is not None];out=b.apply_vjp_device(u,m,*bars,L)
    for a,want in zip([x for x in out if x is not None],saved):torch.testing.assert_close(a,want,atol=0,rtol=0)
    if affine:
        with pytest.raises(ValueError):vjp(b,u,m,L,bars,gb[:,0],bb)
        with pytest.raises(ValueError):vjp(b,u,m,L,bars,gb,bb[:,0])
    else:
        with pytest.raises(ValueError):b.apply_vjp_device(u,m,*bars,gradient_bar=torch.zeros_like(u))
    from warpSPHBoundaries.native._build import build
    with pytest.raises(RuntimeError):build('material_vjp').material_vjp([],[],affine)
    b,u,m,L,bars,gb,bb=make(affine=affine)
    import warpSPHBoundaries.native.search as search
    monkeypatch.setattr(search,'MAX_BYTES',b.bytes)
    with pytest.raises(ValueError):vjp(b,u,m,L,bars,gb,bb)

@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_stale_prepared_fields_preserve_nan_even_with_zero_loads(monkeypatch,affine,precision):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb=make(3,affine,precision,'tet_quadrature',queries=np.full((1,3),.2));vjp(b,u,m,L,bars,gb,bb)
    b.batch.evaluation_queries.fill_(9.)
    for load in bars:load.zero_()
    if affine:gb.zero_();bb.zero_()
    out=vjp(b,u,m,L,bars,gb,bb)
    for value in out:
        if value is not None:assert value.isnan().all()

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA stream/bare-device material VJP')
@pytest.mark.parametrize('affine',[False,True])
def test_cuda_stream_order_and_bare_device(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);monkeypatch.setitem(globals(),'DEVICE','cuda')
    first=torch.cuda.Stream();second=torch.cuda.Stream()
    with torch.cuda.stream(first):
        b,u,m,L,bars,gb,bb=make(affine=affine);expected=[t.clone() for t in vjp(b,u,m,L,bars,gb,bb) if t is not None];ready=torch.cuda.Event();ready.record()
    with torch.cuda.stream(second):
        second.wait_event(ready);result=vjp(b,u,m,L,bars,gb,bb);done=torch.cuda.Event();done.record()
    torch.cuda.current_stream().wait_event(done)
    for actual,want in zip([t for t in result if t is not None],expected):torch.testing.assert_close(actual,want,atol=0,rtol=0)
    assert result.velocity.device==torch.device('cuda:0')
