"""Conditioned raw-FP32/FP64 polygon, planar, field and material primal gates."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Request,baseline
from warpSPHBoundaries.native import Evaluator,FieldEvaluator,PolynomialField,ResistanceMaterial,AffineResistanceMaterial
from warpSPHBoundaries.native.planar import PlanarEvaluator
from warpSPHBoundaries.native.boxes import BoxEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing():
    spec=importlib.util.spec_from_file_location('_native_conditioned_cases',Path(__file__).parents[1]/'fluxbridge/test_conditioned2d.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for name in ('Evaluator','FieldEvaluator','PolynomialField','ResistanceMaterial','AffineResistanceMaterial','PlanarEvaluator','BoxEvaluator'):setattr(module,name,globals()[name])
    return module

def reject(*a,**kw):raise AssertionError('Native conditioned path launched Warp')

@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32',1e-5)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('family',['v1','diskbox-v1','planar-v1'])
def test_independent_full_weighted_contract(monkeypatch,precision,budget,kernel,family):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_frozen_full_weighted_contract(DEVICE,precision,budget,kernel,family)

@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_rule_refinement_complete_derivatives_and_units(monkeypatch,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_convergence_complete_derivatives_and_units(DEVICE,kernel)

@pytest.mark.parametrize('degree',range(4))
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_field_primals_periodicity_and_streaming(monkeypatch,degree,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    geo=Geometry([np.array([[0,0],[2,0],[0,2]])+[4*i,0] for i in range(20)],2)
    f=PolynomialField.basis(geo,degree);q=np.array([[.2,.2],[100,.2],[4.2,.2]])
    e=FieldEvaluator(f,kernel='w6',precision=precision,method='conditioned_boundary',device=DEVICE,search='device')
    b=e.prepare(q,1.);b.launch();ref=FieldEvaluator(f,kernel='w6',device=DEVICE).evaluate(q,1.)
    np.testing.assert_allclose(b.numpy(),ref,atol=tol,rtol=tol)
    full=e.prepare(q,1.,exhaustive=True);full.launch();np.testing.assert_allclose(b.numpy(),full.numpy(),atol=tol,rtol=tol)
    np.testing.assert_allclose(e.evaluate_streamed(q,1.,chunk_size=2),b.numpy(),atol=tol,rtol=tol)
    transfer=b.transpose(np.ones_like(ref),np.ones(3));assert abs(float(np.sum(b.numpy()))-float(np.sum(e.host_plan.coefficients*transfer)))<tol*(1+abs(float(np.sum(b.numpy()))))
    tile=Geometry([[[0,0],[1,0],[1,1],[0,1]]],2);ev=Evaluator(tile,baseline(2),precision=precision,method='conditioned_boundary',device=DEVICE,search='device')
    value=ev.evaluate([[.1,.2],[3.1,-4.8]],1.5,periods=(1,1));np.testing.assert_allclose(value[0],value[1],atol=tol,rtol=tol);np.testing.assert_allclose(value[:,0],1.,atol=tol,rtol=tol)

@pytest.mark.parametrize('affine',[False,True])
def test_cubic_material_forward_common_work(monkeypatch,affine):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_cubic_material_degree_nine_common_work(DEVICE,affine)

def test_contacts_nonconvexity_disjoint_rows(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_supported_contacts_nonconvexity_and_disjoint_polynomial_rows(DEVICE)

def test_explicit_limits_empty_and_storage(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject)
    geo=Geometry([[[0,0],[1,0],[0,1]]],2)
    for options in ({'precision':'float32_compensated'},{'nodes':7},{'nodes':65},{'preparation':'device'}):
        with pytest.raises(ValueError):Evaluator(geo,baseline(2),method='conditioned_boundary',**options)
    with pytest.raises(ValueError):Evaluator(Geometry([np.vstack((np.zeros(3),np.eye(3)))],3),baseline(3),method='conditioned_boundary')
    with pytest.raises(ValueError):PlanarEvaluator('plane',3,method='conditioned_boundary')
    for p in ('float64','float32'):
        assert Evaluator(Geometry([],2),baseline(2),precision=p,method='conditioned_boundary',device=DEVICE).evaluate([[0,0]],1.).sum()==0
        assert Evaluator(geo,[],precision=p,method='conditioned_boundary',device=DEVICE).evaluate([[0,0]],1.).shape==(1,0)
    with pytest.raises(ValueError,match='support scaling'):Evaluator(geo,baseline(2),precision='float32',method='conditioned_boundary').evaluate([[100,100]],1e-30)
    with pytest.raises(NotImplementedError):Evaluator(geo,baseline(2),method='conditioned_boundary').prepare(torch.ones((1,2),requires_grad=True),1.)

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_reference_geometry_field_parity(monkeypatch,precision,tol):
    from warpSPHBoundaries.fluxbridge import Evaluator as Reference,FieldEvaluator as ReferenceField
    g=Geometry([[[0,0],[2,0],[0,2]]],2);f=PolynomialField.basis(g,3)
    for kernel in ('w2','w4','w6','cubic'):
        options=dict(kernel=kernel,precision=precision,method='conditioned_boundary',device=DEVICE)
        expected=Reference(g,baseline(2),**options).evaluate([[.2,.2],[0,0],[4,4]],1.,exhaustive=True)
        expected_f=ReferenceField(f,**options).evaluate([[.2,.2],[0,0],[4,4]],1.,exhaustive=True)
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject)
            observed=Evaluator(g,baseline(2),**options).evaluate([[.2,.2],[0,0],[4,4]],1.,exhaustive=True)
            observed_f=FieldEvaluator(f,**options).evaluate([[.2,.2],[0,0],[4,4]],1.,exhaustive=True)
        np.testing.assert_allclose(observed,expected,atol=tol,rtol=tol);np.testing.assert_allclose(observed_f,expected_f,atol=tol,rtol=tol)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph and streams')
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
@pytest.mark.parametrize('kind',['general','field','plane','band'])
def test_complete_graphs_and_stale_work(monkeypatch,precision,tol,kind):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([[[0,0],[2,0],[0,2]]],2)
    options=dict(precision=precision,method='conditioned_boundary',device=DEVICE)
    if kind in ('plane','band'):
        ev=PlanarEvaluator('plane' if kind=='plane' else 'strip',2,**options);b=ev.prepare([0,.1,2.],[0,1],1.,**({} if kind=='plane' else dict(half_widths=.2)))
    else:
        ev=Evaluator(g,baseline(2),**options) if kind=='general' else FieldEvaluator(PolynomialField.basis(g,3),**options)
        b=ev.prepare([[.2,.2],[0,0],[4,4]],1.,exhaustive=True)
    b.launch();expected=b.numpy();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):b.work.fill_(123.);b.values.fill_(456.);graph.replay()
    stream.synchronize();np.testing.assert_allclose(b.numpy(),expected,atol=tol,rtol=tol)

def test_fresh_without_warp_imports():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
import numpy as np
from warpSPHBoundaries.native import Evaluator,FieldEvaluator,PolynomialField,ResistanceMaterial
from warpSPHBoundaries.native.planar import PlanarEvaluator
from warpSPHBoundaries.native.boxes import BoxEvaluator
from warpSPHBoundaries.fluxbridge import Geometry,baseline
g=Geometry([[[0,0],[2,0],[0,2]]],2)
for p in ('float64','float32'):
    options=dict(precision=p,method='conditioned_boundary',device=DEVICE)
    assert Evaluator(g,baseline(2),search='device',**options).evaluate([[.2,.2]],1.)[0,0]>0
    assert FieldEvaluator(PolynomialField.basis(g,2),**options).evaluate([[.2,.2]],1.).shape==(1,6)
    assert PlanarEvaluator('strip',2,**options).evaluate(0.,[0,1],1.,half_widths=.2)[0,0]>0
    assert BoxEvaluator([0,0],[1,1],**options).evaluate([[.2,.2]],1.)[0,0]>0
    material=ResistanceMaterial(g,[[np.eye(2)]],np.zeros((1,3,2)))
    assert material.prepare([[.2,.2]],1.,**options).apply([[1,2]],[1.]).dissipation>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA conditioned material mutable inputs')
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('affine',[False,True])
def test_conditioned_material_mutable_input_graph(monkeypatch,precision,affine):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([[[0,0],[2,0],[0,2]]],2)
    factory=AffineResistanceMaterial if affine else ResistanceMaterial
    owner=factory(g,[[np.eye(2)]],np.zeros((1,3,2))).compile(method='conditioned_boundary',precision=precision,device=DEVICE)
    b=owner.prepare([[.2,.2],[.3,.2]],1.);dtype=b.batch.evaluator.dtype
    u=torch.ones((2,2),device=DEVICE,dtype=dtype);m=torch.ones(2,device=DEVICE,dtype=dtype);L=torch.zeros((2,2,2),device=DEVICE,dtype=dtype)
    apply=lambda batch:batch.apply_device(u,m,L) if affine else batch.apply_device(u,m)
    apply(b);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=apply(b)
    u.mul_(.7);m.mul_(.4);L.add_(.1);graph.replay();observed=[x.clone() for x in out]
    expected=apply(owner.prepare([[.2,.2],[.3,.2]],1.))
    for got,want in zip(observed,expected):assert torch.equal(got,want)
