"""Original material control chain, declared structural degrees and native VJPs."""
from fractions import Fraction
from math import comb
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.native import ResistanceMaterial,AffineResistanceMaterial,FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ROUTES=[('analytic',d,p,'host') for d in (2,3) for p in ('float64','float32_compensated')]+[('conditioned_boundary',2,p,'host') for p in ('float64','float32')]+[('tet_quadrature',3,p,prep) for p in ('float64','float32') for prep in ('host','device')]
def reject(*a,**kw):raise AssertionError('Warp launch or warmed primal integration/allocation')
def make(route,affine=False,rd=0,ud=1,zero=False):
    method,d,precision,preparation=route;simplex=np.vstack((np.zeros(d),2*np.eye(d)));g=Geometry([simplex,simplex+.1],d);rng=np.random.default_rng(331);f=rng.normal(size=(2,comb(rd+d,d),d,d));R=f@f.swapaxes(-1,-2)+np.eye(d)*.3;U=rng.normal(size=(2,comb(ud+d,d),d))*.2
    if zero:U.fill(0)
    factory=AffineResistanceMaterial if affine else ResistanceMaterial;model=factory(g,R,U,resistance_degree=rd,velocity_degree=ud);options=dict(method=method,precision=precision,preparation=preparation,device=DEVICE,kernel='w4');b=model.prepare_control_vjp([[.2]*d,[.3]*d],[.7,.9],**options);tensor=lambda a:torch.tensor(a,device=DEVICE,dtype=b.force.dtype)
    u=tensor(rng.normal(size=b.force.shape));m=tensor([.4,.7]);L=tensor(rng.normal(size=(2,d,d))*.2) if affine else None;bars=[tensor(rng.normal(size=t.shape)) for t in (b.force,b.reaction,b.power)];gb=tensor(rng.normal(size=L.shape)) if affine else None;bb=tensor(rng.normal(size=u.shape)) if affine else None
    return b,u,m,L,bars,gb,bb,R,U,options

def run(b,u,m,L,bars,gb,bb):return b.control_vjp_device(u,m,*bars,L,gradient_bar=gb,forcing_bar=bb)
def loss(b,u,m,L,bars,gb,bb):
    if b.affine:
        f,g,r,p=b.apply_device(u,m,L);return (f*bars[0]).sum()+(r*bars[1]).sum()+(p*bars[2]).sum()+(g*gb).sum()+(b.rhs*bb).sum()
    f,r,p=b.apply_device(u,m);return (f*bars[0]).sum()+(r*bars[1]).sum()+(p*bars[2]).sum()

def polynomial_reference(b,R,U,gradient):
    """Independent CPU tensor AD of host polynomial products and basis maps."""
    geometry=b.material.geometry;d=geometry.dimension;rd=b.material.provenance['resistance_degree'];ud=b.material.provenance['velocity_degree'];rb=PolynomialField.basis(geometry,rd,'bernstein');nb=b.material.test
    R=torch.tensor(R,dtype=torch.float64,requires_grad=True);U=torch.tensor(U,dtype=torch.float64,requires_grad=True);total=0
    def product(p,q,action):
        result={}
        for a,c in p.items():
            for z,v in q.items():
                key=tuple(i+j for i,j in zip(a,z));result[key]=result.get(key,0)+action(c,v)
        return result
    for e in range(len(geometry.elements)):
        r={a:torch.einsum('b,bij->ij',torch.tensor(v),R[e]) for a,v in rb.coefficients[e].items()};n={a:torch.tensor(v) for a,v in nb.coefficients[e].items()};u={a:torch.einsum('b,bi->i',v,U[e]) for a,v in n.items()}
        du=product(r,u,torch.matmul);nd=product(n,r,lambda n,D:n[:,None,None]*D);ndu=product(n,du,lambda n,v:n[:,None]*v);energy=product(u,du,torch.dot);fields=[r,du,nd,ndu,energy]
        if b.affine:
            z={tuple(int(k==j) for k in range(d)):torch.eye(d,dtype=torch.float64)[j] for j in range(d)};zd=product(r,z,lambda D,z:D[:,:,None]*z);zzd=product(zd,z,lambda D,z:D[:,:,:,None]*z);zdu=product(du,z,lambda v,z:v[:,None]*z);nzd=product(n,zd,lambda n,D:n[:,None,None,None]*D);fields += [zd,zzd,zdu,nzd]
        sizes=[int(next(iter(field.values())).numel()) for field in fields];offsets=np.r_[0,np.cumsum(sizes)]
        for a,alpha in enumerate(b.batch.owner.alphas):
            for i,field in enumerate(fields):
                if alpha in field:total=total+(field[alpha].reshape(-1)*gradient[e,a,offsets[i]:offsets[i+1]]).sum()
    dr,du=torch.autograd.grad(total,(R,U));return (dr+dr.transpose(-1,-2))*.5,du

@pytest.mark.parametrize('route',ROUTES)
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('zero',[False,True])
def test_original_control_chain_and_directional_forward_difference(monkeypatch,route,affine,zero):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb,R,U,options=make(route,affine,rd=1,zero=zero);out=run(b,u,m,L,bars,gb,bb);saved=[v.clone() for v in out];gradient=b.batch._transpose_storage[2].detach().double().cpu();reference=polynomial_reference(b,R,U,gradient);tol=1e-5 if u.dtype==torch.float32 else 1e-10
    for actual,target in zip(out,reference):assert actual.dtype==torch.float64;torch.testing.assert_close(actual.cpu(),target,atol=tol,rtol=tol)
    torch.testing.assert_close(out.resistance,out.resistance.transpose(-1,-2),atol=0,rtol=0)
    if route[2]=='float64':
        rng=np.random.default_rng(771);dr=rng.normal(size=R.shape);dr=(dr+dr.swapaxes(-1,-2))*.5;du=rng.normal(size=U.shape);values=[];factory=AffineResistanceMaterial if affine else ResistanceMaterial
        for sign in (1,-1):
            perturbed=factory(b.material.geometry,R+sign*1e-6*dr,U+sign*1e-6*du,resistance_degree=1,velocity_degree=1).prepare(b.batch.queries,b.batch.supports,neighbors=b.batch.neighbors,**options);values.append(float(loss(perturbed,u,m,L,bars,gb,bb)))
        dot=float((saved[0]*torch.tensor(dr,device=DEVICE)).sum()+(saved[1]*torch.tensor(du,device=DEVICE)).sum());assert abs((values[0]-values[1])/2e-6-dot)<1e-7*(1+abs(dot))

@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('affine',[False,True])
def test_degree_nine_control_products(monkeypatch,d,affine):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb,R,U,_=make(('analytic',d,'float64','host'),affine,rd=3,ud=3);out=run(b,u,m,L,bars,gb,bb);ref=polynomial_reference(b,R,U,b.batch._transpose_storage[2].detach().double().cpu())
    for actual,target in zip(out,ref):torch.testing.assert_close(actual.cpu(),target,atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize('d',[2,3])
def test_zero_skeleton_full_support_fem_mass_identity(monkeypatch,d):
    monkeypatch.setattr(wp,'launch',reject);D=np.eye(d)*2+.2;g=Geometry([np.vstack((np.zeros(d),8*np.eye(d)))],d);model=ResistanceMaterial(g,[[D]],np.zeros((1,d+1,d)));q=np.ones((1,d));h=.2;static=model.prepare(q,h,device=DEVICE);b=model.prepare_control_vjp(q,h,device=DEVICE);assert static.batch.owner.field.degree==1 and len(b.batch.owner.alphas)==comb(2+d,d);assert len(static.batch.owner.alphas)==d+1
    t=lambda a:torch.tensor(np.asarray(a),device=DEVICE,dtype=torch.float64);u=t([np.arange(d)+.3]);m=t([.7]);fb=t([np.arange(d)-.2]);rb=t(np.arange((d+1)*d).reshape(1,d+1,d)/7);pb=t([.4]);out=b.control_vjp_device(u,m,fb,rb,pb)
    N=np.r_[1-d/8,np.ones(d)/8];grad=np.vstack((-np.ones(d)/8,np.eye(d)/8));polynomial=[1,0,-10,20,-15,4];moment=lambda n:sum((Fraction(c,n+k) for k,c in enumerate(polynomial)),Fraction());variance=float(moment(d+2)/moment(d)/d)*h*h;M=np.outer(N,N)+variance*grad@grad.T
    uv=u.cpu().numpy()[0];fv=fb.cpu().numpy()[0];rv=rb.cpu().numpy()[0];expectedU=.7*(N[:,None]*(fv@D)-M.T@(rv@D)-2*.4*N[:,None]*(D@uv));expectedR=.7*(-np.outer(fv,uv)+np.outer(N@rv,uv)+.4*np.outer(uv,uv));expectedR=(expectedR+expectedR.T)*.5
    np.testing.assert_allclose(out.skeleton.cpu().numpy()[0],expectedU,atol=1e-10,rtol=1e-10);np.testing.assert_allclose(out.resistance.cpu().numpy()[0,0],expectedR,atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize('affine',[False,True])
def test_hot_control_storage_and_guards(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb,*_=make(('analytic',2,'float64','host'),affine);out=run(b,u,m,L,bars,gb,bb);saved=[v.clone() for v in out];before=b.bytes
    with monkeypatch.context() as guard:
        for name in ('empty','empty_like','zeros','zeros_like','tensor'):guard.setattr(torch,name,reject)
        guard.setattr(torch.Tensor,'cpu',reject);guard.setattr(torch.Tensor,'item',reject);guard.setattr(type(b.batch),'launch',reject);again=run(b,u,m,L,bars,gb,bb)
    assert b.bytes==before
    for actual,target in zip(again,saved):torch.testing.assert_close(actual,target,atol=0,rtol=0)
    with pytest.raises(NotImplementedError):run(b,u.clone().requires_grad_(),m,L,bars,gb,bb)
    with pytest.raises(ValueError):run(b,u[:,0],m,L,bars,gb,bb)
    for degree in (-1,0,10,1.2,True):
        with pytest.raises(ValueError):FieldEvaluator(b.material.field,polynomial_degree=degree,device=DEVICE)
    b.batch.owner.coefficients.add_(.1)
    with pytest.raises(RuntimeError,match='fixed nominal'):run(b,u,m,L,bars,gb,bb)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='Actual original-control CUDA graph')
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_control_cuda_graph(monkeypatch,affine,d,precision):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb,*_=make(('analytic',d,precision,'host'),affine,zero=True);out=run(b,u,m,L,bars,gb,bb);graph=torch.cuda.CUDAGraph();torch.cuda.synchronize()
    with torch.cuda.graph(graph):run(b,u,m,L,bars,gb,bb)
    u.add_(.2);m.mul_(.7);bars[0].mul_(2);bars[1].add_(.1);bars[2].mul_(.3)
    if affine:L.mul_(.4);gb.add_(.1);bb.mul_(2)
    graph.replay();saved=[v.clone() for v in out];expected=run(b,u,m,L,bars,gb,bb)
    for actual,target in zip(saved,expected):torch.testing.assert_close(actual,target,atol=0,rtol=0)

@pytest.mark.parametrize('affine',[False,True])
def test_empty_periodic_resource_and_alias_contract(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject);b,u,m,L,bars,gb,bb,_,_,options=make(('analytic',2,'float64','host'),affine);out=run(b,u,m,L,bars,gb,bb)
    with pytest.raises(ValueError):run(b,out.skeleton.reshape(-1)[:u.numel()].reshape(u.shape),m,L,bars,gb,bb)
    empty=b.material.prepare_control_vjp(np.empty((0,2)),np.empty(0),**options);z=torch.empty((0,2),device=DEVICE,dtype=u.dtype);zm=torch.empty(0,device=DEVICE,dtype=u.dtype);zl=torch.empty((0,2,2),device=DEVICE,dtype=u.dtype) if affine else None
    empty_out=empty.control_vjp_device(z,zm,z,torch.zeros_like(empty.reaction),zm,zl)
    for value in empty_out:assert not value.any()
    first=b.material.prepare_control_vjp([[.2,.2]],.7,**options);second=b.material.prepare_control_vjp([[.2,.2],[4.2,4.2]],.7,periods=(4.,4.),**options)
    result=[]
    for stage,n in ((first,1),(second,2)):
        expand=lambda v:v[:1].expand((n,)+v.shape[1:]).contiguous();result.append([v.clone() for v in run(stage,expand(u),expand(m),expand(L) if affine else None,[expand(bars[0]),bars[1],expand(bars[2])],expand(gb) if affine else None,expand(bb) if affine else None)])
    for a,z in zip(*result):torch.testing.assert_close(z,2*a,atol=1e-10,rtol=1e-10)
    fresh,*args=make(('analytic',2,'float64','host'),affine);uv,mv,lv,bv,gv,bbv=args[:6];fresh.coefficient_vjp_device(uv,mv,*bv,lv,gradient_bar=gv,forcing_bar=bbv)
    import warpSPHBoundaries.native.search as search;monkeypatch.setattr(search,'MAX_BYTES',fresh.bytes)
    with pytest.raises(ValueError):run(fresh,uv,mv,lv,bv,gv,bbv)

def test_cold_original_control_vjp_without_warp_or_core():
    import subprocess,sys
    code='''import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,NoWarp())
import numpy as np,torch
from warpSPHBoundaries.native import ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.fluxbridge import Geometry
for factory in (ResistanceMaterial,AffineResistanceMaterial):
 b=factory(Geometry([[[0,0],[2,0],[0,2]]],2),[[np.eye(2)]],np.zeros((1,3,2))).prepare_control_vjp([[.2,.2]],1.)
 u=torch.ones_like(b.force);m=torch.ones_like(b.power);L=torch.zeros_like(b.gradient_load) if b.affine else None
 out=b.control_vjp_device(u,m,torch.ones_like(u),torch.ones_like(b.reaction),torch.ones_like(m),L);assert all(x.isfinite().all() for x in out)
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',TORCH_EXTENSIONS_DIR=env['TORCH_EXTENSIONS_DIR']+'-import');subprocess.run([sys.executable,'-c',code],check=True,env=env)
