"""Native generated panels, independent accuracy, resource and stream gates."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,Request,baseline
from warpSPHBoundaries.native import Evaluator,FieldEvaluator,PolynomialField,AffineResistanceMaterial
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing():
    spec=importlib.util.spec_from_file_location('_native_device_panel_cases',Path(__file__).parents[1]/'fluxbridge/test_device_panels.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for name in ('Evaluator','FieldEvaluator','PolynomialField','AffineResistanceMaterial'):setattr(module,name,globals()[name])
    return module

def tetra():return Geometry([np.vstack((np.zeros(3),2*np.eye(3)))],3)
def reject(*a,**kw):raise AssertionError('Native device panels launched Warp')

@pytest.mark.parametrize('precision,budget',[('float64',1e-14),('float32',1e-5)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_generated_rule_independent_fixtures(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_device_preparation_against_frozen_reference(DEVICE,precision,budget,kernel)

@pytest.mark.parametrize('precision,tol',[('float64',1e-12),('float32',1e-5)])
def test_batches_fields_periodicity_and_reuse(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject);g=tetra();q=np.array([[.2,.2,.2],[0,0,0],[3,3,3]])
    options=dict(kernel='w6',method='tet_quadrature',precision=precision,device=DEVICE)
    ev=Evaluator(g,baseline(3),preparation='device',search='device',**options);b=ev.prepare(q,1.,exhaustive=True);b.launch();expected=b.numpy()
    np.testing.assert_allclose(expected,Evaluator(g,baseline(3),**options).evaluate(q,1.,exhaustive=True),atol=tol,rtol=tol)
    b.integration_plan.profiles.fill_(float('nan'));b.work.fill_(123.);b.launch();np.testing.assert_array_equal(b.numpy(),expected);np.testing.assert_array_equal(expected[-1],0.)
    assert ev.prepare([],1.).numpy().shape==(0,28)
    empty=Evaluator(g,[],preparation='device',**options).prepare(q,1.);empty.launch();assert empty.numpy().shape==(3,0)
    periodic=ev.evaluate([[.1,.1,.1],[2.1,-1.9,4.1]],.3,periods=(2,2,2));np.testing.assert_allclose(periodic[0],periodic[1],atol=tol,rtol=tol)
    field=PolynomialField.basis(g,3);fe=FieldEvaluator(field,preparation='device',**options);fb=fe.prepare(q,1.);fb.launch()
    np.testing.assert_allclose(fb.numpy(),FieldEvaluator(field,**options).evaluate(q,1.),atol=tol,rtol=tol)
    np.testing.assert_allclose(fe.evaluate_streamed(q,1.,chunk_size=2),fb.numpy(),atol=tol,rtol=tol)
    transfer=fb.transpose(np.ones_like(fb.numpy()),np.ones(3));np.testing.assert_allclose(np.sum(fb.numpy()),np.sum(fe.host_plan.coefficients*transfer),atol=tol,rtol=tol)

@pytest.mark.parametrize('precision,tol',[('float64',1e-12),('float32',1e-5)])
def test_material_forward_work(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject);g=tetra();rng=np.random.default_rng(52);f=rng.normal(size=(1,20,3,3));controls=rng.normal(size=(1,20,3))
    m=AffineResistanceMaterial(g,f@f.swapaxes(-1,-2)+np.eye(3)*.2,controls,resistance_degree=3,velocity_degree=3)
    q=np.array([[.2,.2,.2],[.21,.19,.18]]);u=rng.normal(size=q.shape);L=rng.normal(size=(len(q),3,3));mass=np.full(len(q),.3);options=dict(kernel='w6',method='tet_quadrature',precision=precision,device=DEVICE)
    b=m.prepare(q,1.,preparation='device',**options);result=b.apply(u,mass,L);reference=m.prepare(q,1.,**options).apply(u,mass,L)
    for name in ('fluid_force','gradient_load','reaction','dissipation'):np.testing.assert_allclose(getattr(result,name),getattr(reference,name),atol=tol,rtol=tol)
    work=np.sum(result.fluid_force*u)+np.sum(result.gradient_load*L)+np.sum(result.reaction*controls)
    assert abs(work+result.dissipation)/(1+abs(result.dissipation))<tol and result.dissipation>=0

def test_explicit_resource_rejection(monkeypatch):
    from warpSPHBoundaries.native import device_panels
    monkeypatch.setattr(wp,'launch',reject)
    with pytest.raises(NotImplementedError):Evaluator(tetra(),baseline(3),preparation='device')
    e=Evaluator(tetra(),baseline(3),method='tet_quadrature',preparation='device',device=DEVICE)
    monkeypatch.setattr(device_panels,'MAX_RULE_BYTES',1)
    with pytest.raises(ValueError,match='storage exceeds'):e.prepare([[.2]*3],1.)

@pytest.mark.parametrize('precision,tol',[('float64',1e-14),('float32',1e-5)])
def test_same_device_rule_reference_parity(monkeypatch,precision,tol):
    from warpSPHBoundaries.fluxbridge import Evaluator as Reference
    req=[Request((0,0,0)),Request((3,3,3)),Request((2,2,2),(0,2))]
    for kernel in ('w2','w4','w6','cubic'):
        options=dict(kernel=kernel,precision=precision,method='tet_quadrature',preparation='device',device=DEVICE)
        expected=Reference(tetra(),req,**options).prepare([[.2]*3],1.);expected.launch()
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject);observed=Evaluator(tetra(),req,**options).prepare([[.2]*3],1.);observed.launch()
        np.testing.assert_allclose(observed.numpy(),expected.numpy(),atol=tol,rtol=tol)
        for key in ('nodes','samples','cached_radii','promotions'):assert observed.quadrature[key]==expected.quadrature[key]
        for name in ('node_offsets','profile_offsets','profile_index','profile_kind','tile_offsets','tile_rows'):
            np.testing.assert_array_equal(getattr(observed.integration_plan,name).cpu().numpy(),getattr(expected.integration_plan,name).numpy())

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA device-prepared frozen replay')
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('field',[False,True])
def test_complete_graph_and_streams(monkeypatch,precision,field):
    monkeypatch.setattr(wp,'launch',reject);g=tetra();options=dict(method='tet_quadrature',preparation='device',precision=precision,device=DEVICE)
    e=FieldEvaluator(PolynomialField.basis(g,3),**options) if field else Evaluator(g,baseline(3),**options)
    b=e.prepare([[.2]*3,[3]*3],1.,exhaustive=True);b.launch();expected=b.numpy();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):b.integration_plan.profiles.fill_(float('nan'));b.work.fill_(123.);graph.replay()
    stream.synchronize();np.testing.assert_array_equal(b.numpy(),expected)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA prepared material mutable inputs')
@pytest.mark.parametrize('precision',['float32','float64'])
def test_mutable_material_graph(monkeypatch,precision):
    monkeypatch.setattr(wp,'launch',reject);g=tetra();rng=np.random.default_rng(52);f=rng.normal(size=(1,20,3,3));controls=rng.normal(size=(1,20,3))
    owner=AffineResistanceMaterial(g,f@f.swapaxes(-1,-2)+np.eye(3)*.2,controls,resistance_degree=3,velocity_degree=3).compile(method='tet_quadrature',preparation='device',precision=precision,device=DEVICE)
    b=owner.prepare([[.2]*3],1.);dtype=b.batch.evaluator.dtype;u=torch.ones((1,3),device=DEVICE,dtype=dtype);mass=torch.ones(1,device=DEVICE,dtype=dtype);L=torch.zeros((1,3,3),device=DEVICE,dtype=dtype)
    b.apply_device(u,mass,L);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=b.apply_device(u,mass,L)
    u.mul_(.7);mass.mul_(.4);L.add_(.1);graph.replay();observed=[x.clone() for x in out];expected=owner.prepare([[.2]*3],1.).apply_device(u,mass,L)
    for got,want in zip(observed,expected):assert torch.equal(got,want)

def test_fresh_execution_without_warp():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
import numpy as np
from warpSPHBoundaries.native import Evaluator,FieldEvaluator,PolynomialField,AffineResistanceMaterial
from warpSPHBoundaries.fluxbridge import Geometry,baseline
g=Geometry([np.vstack((np.zeros(3),2*np.eye(3)))],3)
for p in ('float32','float64'):
    options=dict(method='tet_quadrature',preparation='device',precision=p,device=DEVICE)
    assert Evaluator(g,baseline(3),search='device',**options).evaluate([[.2]*3],1.)[0,0]>0
    assert FieldEvaluator(PolynomialField.basis(g,2),**options).evaluate([[.2]*3],1.).shape==(1,10)
    m=AffineResistanceMaterial(g,[[np.eye(3)]],np.zeros((1,4,3)))
    assert m.prepare([[.2]*3],1.,**options).apply([[1,2,3]],[1.],np.zeros((1,3,3))).dissipation>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
