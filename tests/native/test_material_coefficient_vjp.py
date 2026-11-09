"""Material packed-field coefficient adjoints on the retained native primal."""
import importlib.util,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
spec=importlib.util.spec_from_file_location('_material_coefficient_primal_fixtures',Path(__file__).with_name('test_material_vjp.py'));fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ROUTES=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
def run(b,u,m,L,bars,gb,bb):return b.coefficient_vjp_device(u,m,*bars,L,gradient_bar=gb,forcing_bar=bb)
def pair_objective(b,pairs,u,m,L,bars,gb,bb):
    """Independent tensor contraction/autodiff reference, no native VJP loops."""
    cache=b.batch;d=cache.evaluator.geometry.dimension;E,A,_=b.reaction.shape;C=cache.columns;q=cache.pq.long();ei=cache.pe.long();P=len(q);o=b.material.offsets
    values=torch.zeros_like(cache.values,dtype=torch.float64).index_add(0,q,pairs);rel=cache.evaluation_queries.detach().double()[:,:d]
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

@pytest.mark.parametrize('route',ROUTES)
@pytest.mark.parametrize('affine',[False,True])
def test_independent_dense_pair_pullback_and_coefficient_difference(monkeypatch,route,affine):
    monkeypatch.setattr(wp,'launch',fixtures.reject);method,d,precision,prep=route;b,u,m,L,bars,gb,bb=fixtures.make(d,affine,precision,method,prep);out=run(b,u,m,L,bars,gb,bb);saved=out.clone();pairs=b.batch.pairs.detach().double().clone().requires_grad_()
    objective=pair_objective(b,pairs,u.double(),m.double(),L.double() if affine else None,bars,gb.double() if affine else None,bb.double() if affine else None);pairbar,=torch.autograd.grad(objective,pairs);tol=1e-5 if u.dtype==torch.float32 else 1e-10
    torch.testing.assert_close(b._coefficient_buffers[0].double(),pairbar,atol=tol,rtol=tol)
    ref=b.batch.pair_transpose_device(pairbar.to(dtype=u.dtype).contiguous()).clone();torch.testing.assert_close(saved,ref,atol=tol,rtol=tol);assert not saved[1].any()
    if precision=='float64':
        rng=np.random.default_rng(887);direction=rng.normal(size=tuple(b.batch.owner.coefficients.shape));delta=torch.tensor(direction,device=DEVICE,dtype=u.dtype);base=b.batch.owner.coefficients.clone();values=[]
        for sign in (1,-1):b.batch.owner.coefficients.copy_(base+sign*1e-6*delta);values.append(fixtures.objective_forward(b,u,m,L,bars,gb,bb).item())
        b.batch.owner.coefficients.copy_(base);dot=float((saved*delta).sum());assert abs((values[0]-values[1])/2e-6-dot)<1e-7*(1+abs(dot))
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_degree_nine_products(monkeypatch,d,affine,precision):
    monkeypatch.setattr(wp,'launch',fixtures.reject);b,u,m,L,bars,gb,bb=fixtures.make(d,affine,precision,degree=3,kernel='w4');out=run(b,u,m,L,bars,gb,bb).clone();pairs=b.batch.pairs.detach().double().clone().requires_grad_();loss=pair_objective(b,pairs,u.double(),m.double(),L.double() if affine else None,bars,gb.double() if affine else None,bb.double() if affine else None);pairbar,=torch.autograd.grad(loss,pairs);tol=1e-5 if u.dtype==torch.float32 else 1e-10
    torch.testing.assert_close(b._coefficient_buffers[0].double(),pairbar,atol=tol,rtol=tol);expected=b.batch.pair_transpose_device(pairbar.to(dtype=u.dtype).contiguous()).clone();torch.testing.assert_close(out,expected,atol=tol,rtol=tol)
@pytest.mark.parametrize('affine',[False,True])
def test_optional_zero_mass_empty_hot_and_guards(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',fixtures.reject);b,u,m,L,bars,gb,bb=fixtures.make(affine=affine,queries=np.array([[.2,.2],[6.2,.2]]),periods=(6.,0.));out=run(b,u,m,L,bars,gb,bb);saved=out.clone();size=b.bytes
    with monkeypatch.context() as guard:
        for name in ('empty','empty_like','zeros','zeros_like','tensor'):guard.setattr(torch,name,fixtures.reject)
        guard.setattr(torch.Tensor,'cpu',fixtures.reject);guard.setattr(torch.Tensor,'item',fixtures.reject);guard.setattr(type(b.batch),'launch',fixtures.reject);again=run(b,u,m,L,bars,gb,bb)
    assert b.bytes==size and again.data_ptr()==out.data_ptr();torch.testing.assert_close(again,saved,atol=0,rtol=0)
    with pytest.raises(ValueError):run(b,u[:,0],m,L,bars,gb,bb)
    alias=b.batch.pairs.reshape(-1)[:u.numel()].reshape(u.shape)
    with pytest.raises(ValueError):run(b,alias,m,L,bars,gb,bb)
    with pytest.raises(NotImplementedError):run(b,u.clone().requires_grad_(),m,L,bars,gb,bb)
    with torch.autograd.forward_ad.dual_level():
        with pytest.raises(NotImplementedError):run(b,torch.autograd.forward_ad.make_dual(u,torch.ones_like(u)),m,L,bars,gb,bb)
    if affine:
        with pytest.raises(ValueError):run(b,u,m,L,bars,gb[:,0],bb)
        expected=run(b,u,m,L,bars,torch.zeros_like(gb),torch.zeros_like(bb)).clone();torch.testing.assert_close(b.coefficient_vjp_device(u,m,*bars,L),expected,atol=0,rtol=0)
    else:
        with pytest.raises(ValueError):b.coefficient_vjp_device(u,m,*bars,forcing_bar=torch.zeros_like(u))
    m.zero_();result=run(b,u,m,L,bars,gb,bb)
    if affine:
        assert result.any();bb.zero_();result=run(b,u,m,L,bars,gb,bb)
    assert not result.any()
    b,u,m,L,bars,gb,bb=fixtures.make(affine=affine,queries=np.empty((0,2)));assert not run(b,u,m,L,bars,gb,bb).any()
    b,u,m,L,bars,gb,bb=fixtures.make(affine=affine);import warpSPHBoundaries.native.search as search;monkeypatch.setattr(search,'MAX_BYTES',b.bytes)
    with pytest.raises(ValueError):run(b,u,m,L,bars,gb,bb)
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_stale_prepared_zero_loads(monkeypatch,affine,precision):
    monkeypatch.setattr(wp,'launch',fixtures.reject);b,u,m,L,bars,gb,bb=fixtures.make(3,affine,precision,'tet_quadrature');run(b,u,m,L,bars,gb,bb);b.batch.h.mul_(2)
    for value in bars:value.zero_()
    if affine:gb.zero_();bb.zero_()
    out=run(b,u,m,L,bars,gb,bb);assert out[0].isnan().all() and not out[1].any()
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Actual coefficient VJP CUDA graph')
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_mutable_coefficient_vjp_graph(monkeypatch,affine,d,precision):
    monkeypatch.setattr(wp,'launch',fixtures.reject);b,u,m,L,bars,gb,bb=fixtures.make(d,affine,precision);out=run(b,u,m,L,bars,gb,bb);graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):run(b,u,m,L,bars,gb,bb)
    u.add_(.2);m.mul_(.7);bars[0].mul_(2);bars[1].add_(.1);bars[2].mul_(.3)
    if affine:L.mul_(.4);gb.add_(.1);bb.mul_(2)
    graph.replay();saved=out.clone();expected=run(b,u,m,L,bars,gb,bb);torch.testing.assert_close(saved,expected,atol=0,rtol=0)

def test_cold_coefficient_vjp_without_warp_or_core():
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
 out=b.coefficient_vjp_device(u,m,torch.ones_like(u),torch.ones_like(b.reaction),torch.ones_like(m),L);assert out.isfinite().all()
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',TORCH_EXTENSIONS_DIR=env['TORCH_EXTENSIONS_DIR']+'-import');subprocess.run([sys.executable,'-c',code],check=True,env=env)
