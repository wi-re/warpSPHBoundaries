"""Local native solid VJPs: independent moment identities and linear transposes."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native import SolidEvaluator,PolygonEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native solid VJP launched Warp')
def tensors(q,h,precision):return torch.tensor(q,device=DEVICE,dtype=getattr(torch,precision)),torch.tensor(h,device=DEVICE,dtype=getattr(torch,precision))
def fixture_cases(d,kernel):
    root=Path(__file__).parents[1]/'fixtures';names=['fluxbridge-v1.json']+(['fluxbridge-tetquad-v1.json','fluxbridge-nearplane-v1.json'] if d==3 else [])
    return [c for name in names for c in json.loads((root/name).read_text())['cases'] if c.get('dimension',3)==d and c.get('measure','volume')=='volume' and c['kernel']==kernel and np.shape(c['vertices'])==(d+1,d)]
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('kernel',['w2','w4'])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_density_vjp_independent_primal_derivative_identities(monkeypatch,d,kernel,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    for c in fixture_cases(d,kernel):
        owner=SolidEvaluator([c['vertices']],device=DEVICE,kernel=kernel,precision=precision,bundle='lean');q=np.asarray([c['query']],dtype=float);h=np.asarray([c['h']],dtype=float);x,r=tensors(q,h,precision);stage=owner.simulation(1,1).update(x,r);stage.check();bar=torch.tensor([.7],device=DEVICE,dtype=owner.dtype);vjp=stage.density_vjp(bar)
        t={(tuple(k['alpha']),tuple(k['derivative'])):float(v) for k,v in zip(c['requests'],c['values'])};z=(0,)*d
        expected_x=np.array([t[z,(a,)] for a in range(d)])*float(bar.item());trace=sum(t[tuple(int(k==a) for k in range(d)),(a,)] for a in range(d));expected_h=float(bar.item())*(trace-d*t[z,()])/float(r.item())
        actual_x=vjp.positions.cpu().numpy()[0];actual_h=float(vjp.supports.item())
        assert np.max(abs(actual_x-expected_x)/(1+abs(expected_x)))<tol
        assert abs(actual_h-expected_h)/(1+abs(expected_h))<tol
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('kernel',['w2','w4'])
def test_density_vjp_directional_finite_difference_and_periodic(monkeypatch,d,kernel):
    monkeypatch.setattr(wp,'launch',reject);v=np.vstack([np.zeros(d),np.eye(d)*1.4]);e=SolidEvaluator([v],device=DEVICE,kernel=kernel,bundle='lean');q=np.vstack([np.full(d,.17),np.full(d,.4),np.full(d,3.)]);h=np.array([.7,.8,.6]);x,r=tensors(q,h,'float64');s=e.simulation(3,32,periods=(4.,)*d).update(x,r);s.check();bar=torch.tensor([.7,-.3,1.2],device=DEVICE,dtype=e.dtype);b=s.density_vjp(bar);rng=np.random.default_rng(971);dx=rng.normal(size=q.shape);dh=rng.normal(size=h.shape)*.1;eps=2e-6
    def objective(sign):
        a=e.simulation(3,32,periods=(4.,)*d).update(*tensors(q+sign*eps*dx,h+sign*eps*dh,'float64'));a.check();return float((a.aggregate[0]*bar).sum())
    finite=(objective(1)-objective(-1))/(2*eps);expected=float((b.positions*torch.tensor(dx,device=DEVICE)).sum()+(b.supports*torch.tensor(dh,device=DEVICE)).sum());assert abs(finite-expected)<2e-7*(1+abs(expected))
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision,tol',[('float64',1e-12),('float32',1e-5)])
@pytest.mark.parametrize('bundle',['pressure','lean'])
def test_cached_contract_vjp_against_torch_and_dot_products(monkeypatch,d,precision,tol,bundle):
    monkeypatch.setattr(wp,'launch',reject);v=np.vstack([np.zeros(d),np.eye(d)*2]);e=SolidEvaluator([v],device=DEVICE,precision=precision,bundle=bundle);rng=np.random.default_rng(88);q=rng.uniform(-.2,.5,(7,d));x,h=tensors(q,np.full(7,.8),precision);s=e.simulation(7,7).update(x,h);s.check();c=torch.tensor(rng.normal(size=7),device=DEVICE,dtype=e.dtype);g=torch.tensor(rng.normal(size=(7,d)),device=DEVICE,dtype=e.dtype);cot=torch.tensor(rng.normal(size=(7,d)),device=DEVICE,dtype=e.dtype);gradient=g if bundle=='lean' else None;force=s.contract(c,gradient).clone();b=s.contract_vjp(cot,c,gradient)
    a=s.aggregate.detach().clone().double().requires_grad_();cc=c.detach().double().clone().requires_grad_();gg=g.detach().double().clone().requires_grad_();result=cc[:,None]*a[1:1+d].T
    if bundle=='lean':
        index=1+d
        for axis in range(d):
            for other in range(axis,d):
                term=a[index];basis=torch.zeros((7,d),device=DEVICE,dtype=torch.float64);basis[:,axis]=gg[:,other]
                if axis!=other:basis[:,other]=gg[:,axis]
                result=result+term[:,None]*basis;index+=1
        reference=torch.autograd.grad((result*cot.double()).sum(),(cc,gg,a))
    else:
        dc,da=torch.autograd.grad((result*cot.double()).sum(),(cc,a));reference=(dc,None,da)
    for actual,expected in zip((b.coefficients,b.gradients,b.moments),reference):
        if expected is None:assert actual is None
        else:torch.testing.assert_close(actual.double(),expected,atol=tol,rtol=tol)
    dot=float((force.double()*cot.double()).sum());inputs=float((c.double()*b.coefficients.double()).sum())+(float((g.double()*b.gradients.double()).sum()) if gradient is not None else 0.);cache=float((s.aggregate.double()*b.moments.double()).sum());assert abs(inputs-dot)<tol*(1+abs(dot)) and abs(cache-dot)<tol*(1+abs(dot))
    if bundle=='lean':
        omitted=s.contract_vjp(cot,c);assert omitted.gradients is None;np.testing.assert_array_equal(omitted.moments[1+d:].cpu(),0.)
@pytest.mark.parametrize('precision,tol',[('float64',2e-7),('float32',1e-5)])
def test_polygon_cache_density_and_contraction_vjp(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject);e=PolygonEvaluator.box([0,0],[2,2],solid='outside',device=DEVICE,precision=precision);x,h=tensors([[.1,.2],[1,1],[3,3]],[.7,.7,.7],precision);s=e.simulation(3,12).update(x,h);s.check();bar=torch.ones(3,device=DEVICE,dtype=e.dtype);b=s.density_vjp(bar);expected_x=s.aggregate[1:3].T;expected_h=(s.aggregate[3]+s.aggregate[5]-2*s.aggregate[0])/h;torch.testing.assert_close(b.positions,expected_x,atol=tol,rtol=tol);torch.testing.assert_close(b.supports,expected_h,atol=tol,rtol=tol);cot=torch.ones_like(x);c=torch.ones_like(h);grad=torch.ones_like(x);v=s.contract_vjp(cot,c,grad);force=s.contract(c,grad);assert abs(float((force*cot).sum()-(v.coefficients*c).sum()-(v.gradients*grad).sum()))<tol*10

def test_failure_zeroing_recovery_empty_aliases_and_first_order_guards(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);e=SolidEvaluator([[[0,0],[2,0],[0,2]]],device=DEVICE,bundle='lean');x,h=tensors([[.2,.2]],[5.],'float64');s=e.simulation(1,1,periods=(4.,4.)).update(x,h)
    with pytest.raises(OverflowError):s.check()
    cot=torch.ones_like(x);c=torch.ones_like(h);g=torch.ones_like(x);density=s.density_vjp(c);contract=s.contract_vjp(cot,c,g)
    for value in (*density,*contract):np.testing.assert_array_equal(value.cpu(),0.)
    h.fill_(.3);s.update(x,h);s.check();s.density_vjp(c);s.contract_vjp(cot,c,g)
    with pytest.raises(ValueError,match='alias'):s.contract_vjp(contract.gradients,c,g)
    with pytest.raises(ValueError,match='alias'):s.density_vjp(density.supports)
    with pytest.raises(NotImplementedError):s.density_vjp(c.clone().requires_grad_())
    with pytest.raises(ValueError):s.density_vjp(torch.ones((1,1),device=DEVICE,dtype=e.dtype))
    with pytest.raises(RuntimeError):e.simulation(1,1).density_vjp(c)
    small=SolidEvaluator([[[0,0],[2,0],[0,2]]],device=DEVICE,bundle='density').simulation(1,1).update(x,h)
    with pytest.raises(ValueError,match='G and Cov'):small.density_vjp(c)
    with pytest.raises(ValueError,match='needs G'):small.contract_vjp(cot,c)
    empty=e.simulation(0,0).update(*tensors(np.empty((0,2)),np.empty(0),'float64'));assert empty.check()==0;a=empty.density_vjp(torch.empty(0,device=DEVICE,dtype=e.dtype));assert a.positions.shape==(0,2) and a.supports.shape==(0,)
    with monkeypatch.context() as m:
        m.setattr(torch,'empty',reject);m.setattr(torch,'empty_like',reject);m.setattr(torch,'zeros',reject);m.setattr(torch.Tensor,'item',reject);m.setattr(torch.Tensor,'cpu',reject);s.density_vjp(c);s.contract_vjp(cot,c,g)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA local backward graphs')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('precision',['float64','float32'])
def test_actual_vjp_capture_movement_and_overflow(monkeypatch,d,precision):
    monkeypatch.setattr(wp,'launch',reject);v=np.vstack([np.zeros(d),np.eye(d)*2]);e=SolidEvaluator([v],device=DEVICE,precision=precision,bundle='lean');x,h=tensors([[.2]*d],[.7],precision);s=e.simulation(1,1,periods=(4.,)*d);c=torch.ones(1,device=DEVICE,dtype=e.dtype);g=torch.ones_like(x);cot=torch.ones_like(x);s.update(x,h);db=s.density_vjp(c);cb=s.contract_vjp(cot,c,g);expected=[v.clone() for v in (*db,*cb)];graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):s.update(x,h);s.density_vjp(c);s.contract_vjp(cot,c,g)
    x.fill_(3.);h.fill_(.1);graph.replay();s.check();assert not db.positions.any() and not db.supports.any() and not cb.coefficients.any() and not cb.gradients.any()
    x.fill_(.2);h.fill_(5.);graph.replay()
    with pytest.raises(OverflowError):s.check()
    for v in (*db,*cb):np.testing.assert_array_equal(v.cpu(),0.)
    h.fill_(.7);graph.replay();s.check()
    for a,b in zip((*db,*cb),expected):torch.testing.assert_close(a,b,atol=0,rtol=0)

def test_fresh_vjp_execution_without_warp_imports():
    script='''import importlib.abc,sys
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,Reject())
from warpSPHBoundaries.native import SolidEvaluator
import torch
s=SolidEvaluator([[[0,0],[2,0],[0,2]]],bundle='lean').simulation(1,1)
x=torch.tensor([[.2,.2]],dtype=torch.float64);h=torch.tensor([.7],dtype=torch.float64);s.update(x,h);s.check()
a=s.density_vjp(torch.ones_like(h));b=s.contract_vjp(torch.ones_like(x),torch.ones_like(h),torch.ones_like(x))
assert all(v.isfinite().all() for v in (*a,*b))
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
'''
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='';env['WARPSPHBOUNDARIES_NATIVE_BUILD']='cpu';env['TORCH_EXTENSIONS_DIR']=env['TORCH_EXTENSIONS_DIR']+'-import';subprocess.run([sys.executable,'-c',script],env=env,check=True)
