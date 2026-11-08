"""Native host-prepared tetrahedral quadrature at original independent budgets."""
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
    spec=importlib.util.spec_from_file_location('_native_tet_cases',Path(__file__).parents[1]/'fluxbridge/test_tet_quadrature.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for name in ('Evaluator','FieldEvaluator','PolynomialField','AffineResistanceMaterial'):setattr(module,name,globals()[name])
    return module

def tetra():return Geometry([np.vstack((np.zeros(3),2*np.eye(3)))],3)
def reject(*a,**kw):raise AssertionError('Native tetrahedral quadrature launched Warp')

@pytest.mark.parametrize('precision,budget',[('float64',1e-14),('float32',1e-5)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_frozen_degree_nine_and_adversarial(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_frozen_full_degree_nine_and_adversarial_cases(DEVICE,precision,budget,kernel)

@pytest.mark.parametrize('precision,tol',[('float64',1e-12),('float32',1e-5)])
def test_reuse_units_subsets_empty_bound_queries_and_radius_cache(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject);geo=tetra();req=baseline(3)
    e=Evaluator(geo,req,kernel='w6',precision=precision,method='tet_quadrature',device=DEVICE)
    q=np.array([[.2,.2,.2],[0,0,0],[1,0,0],[3,3,3]])
    b=e.prepare(q,1.,exhaustive=True);b.work.fill_(123.);b.launch();expected=b.numpy();b.integration_plan.profiles.fill_(float('nan'));b.launch();np.testing.assert_array_equal(b.numpy(),expected)
    other=e.prepare([[.3]*3],1.);other.launch();b.launch();np.testing.assert_array_equal(b.numpy(),expected)
    scaled=Evaluator(Geometry([geo.elements[0]*3],3),req,kernel='w6',precision=precision,method='tet_quadrature',device=DEVICE).evaluate(q*3,3.,exhaustive=True)
    np.testing.assert_allclose(scaled,expected*np.array([3.**r.scale for r in req]),atol=tol,rtol=tol)
    indices=[-1,0,4,-1];s=Evaluator(geo,[req[i] for i in indices],kernel='w6',precision=precision,method='tet_quadrature',device=DEVICE)
    np.testing.assert_allclose(s.evaluate(q,1.,exhaustive=True),expected[:,indices],atol=tol,rtol=tol)
    assert e.evaluate([],1.).shape==(0,28)
    assert Evaluator(geo,[],method='tet_quadrature',device=DEVICE).evaluate(q,1.).shape==(4,0)
    np.testing.assert_array_equal(Evaluator(Geometry([],3),req,method='tet_quadrature',device=DEVICE).evaluate(q,1.),0.)
    assert b.quadrature['unique_profile_arguments']<b.quadrature['samples']/3
    plan=b.integration_plan;offsets=plan.profile_offsets.cpu().numpy();ids=plan.profile_index.cpu().numpy();nodes=plan.node_offsets.cpu().numpy()
    for row in range(b.count):
        if nodes[row]!=nodes[row+1]:assert ids[nodes[row]:nodes[row+1]].min()>=offsets[row] and ids[nodes[row]:nodes[row+1]].max()<offsets[row+1]
    b.evaluation_queries.fill_(9.);b.launch();assert np.isnan(b.numpy()).all()

@pytest.mark.parametrize('degree',range(4))
def test_field_primal_locality_and_disjoint_translation(monkeypatch,degree):
    monkeypatch.setattr(wp,'launch',reject)
    geo=Geometry([np.vstack((np.zeros(3),2*np.eye(3)))+[4*i,0,0] for i in range(4)],3)
    f=PolynomialField.basis(geo,degree);q=np.array([[.2,.2,.2],[4.2,.2,.2],[100,100,100]])
    e=FieldEvaluator(f,kernel='w6',method='tet_quadrature',device=DEVICE);b=e.prepare(q,1.);b.launch();expected=b.numpy();full=e.prepare(q,1.,exhaustive=True);full.launch()
    np.testing.assert_allclose(full.numpy(),expected,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(expected,FieldEvaluator(f,kernel='w6',device=DEVICE).evaluate(q,1.),atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(e.evaluate_streamed(q,1.,chunk_size=2),expected,atol=1e-12,rtol=1e-12)
    np.testing.assert_array_equal(expected[-1],0.)
    with pytest.raises(NotImplementedError):b.transpose(np.ones_like(expected),np.ones(3))
    remote=FieldEvaluator(PolynomialField(tetra(),[{(9,0,0):np.array(1.)}]),method='tet_quadrature',device=DEVICE).evaluate([[1e100]*3],1.,exhaustive=True)
    np.testing.assert_array_equal(remote,0.)

def test_periodic_and_complete_query_derivatives(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_periodic_images_and_complete_derivatives(DEVICE)

@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32',1e-5)])
def test_degree_nine_affine_material_work_and_torque(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    existing().test_real_degree_nine_affine_material_work_and_torque(DEVICE,precision,tol)

def test_promotion_rejection_and_domains(monkeypatch):
    from warpSPHBoundaries.fluxbridge import tet_plan
    monkeypatch.setattr(wp,'launch',reject)
    e=Evaluator(tetra(),baseline(3),kernel='w6',method='tet_quadrature',nodes=8,device=DEVICE)
    b=e.prepare([[.2]*3],1.);assert b.quadrature['promotions']>0
    def bad_rule(facets,query,h,kernel,nodes):return np.array([[0.,0.,1.]]),np.array([1.]),np.array([1.+.1/nodes])
    monkeypatch.setattr(tet_plan,'angular_samples',bad_rule)
    with pytest.raises(ValueError,match='did not converge'):Evaluator(tetra(),[Request((0,0,0))],method='tet_quadrature',device=DEVICE).prepare([[.2]*3],1.)
    existing().test_unsupported_contracts()
    with pytest.raises(NotImplementedError):Evaluator(tetra(),baseline(3),method='tet_quadrature',preparation='device')

@pytest.mark.parametrize('precision,tol',[('float64',1e-14),('float32',1e-5)])
def test_reference_rule_and_cache_parity(monkeypatch,precision,tol):
    from warpSPHBoundaries.fluxbridge import Evaluator as Reference
    req=[Request((0,0,0)),Request((3,3,3)),Request((2,2,2),(0,2))]
    for kernel in ('w2','w4','w6','cubic'):
        options=dict(kernel=kernel,precision=precision,method='tet_quadrature',device=DEVICE)
        reference=Reference(tetra(),req,**options).prepare([[.2]*3],1.);reference.launch()
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject);native=Evaluator(tetra(),req,**options).prepare([[.2]*3],1.);native.launch()
        np.testing.assert_allclose(native.numpy(),reference.numpy(),atol=tol,rtol=tol)
        for key in ('nodes','samples','cached_radii','promotions'):assert native.quadrature[key]==reference.quadrature[key]

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA prepared tetrahedral graph')
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('field',[False,True])
def test_frozen_graphs_and_current_stream(monkeypatch,precision,field):
    monkeypatch.setattr(wp,'launch',reject);g=tetra()
    ev=FieldEvaluator(PolynomialField.basis(g,3),method='tet_quadrature',precision=precision,device=DEVICE) if field else Evaluator(g,baseline(3),method='tet_quadrature',precision=precision,device=DEVICE)
    b=ev.prepare([[.2]*3,[3]*3],1.,exhaustive=True);b.launch();expected=b.numpy();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):b.integration_plan.profiles.fill_(float('nan'));b.work.fill_(123.);graph.replay()
    stream.synchronize();np.testing.assert_array_equal(b.numpy(),expected)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA tetrahedral affine material graph')
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('nodes',[8,16])
def test_material_mutable_particle_graph(monkeypatch,precision,nodes):
    monkeypatch.setattr(wp,'launch',reject);g=tetra();rng=np.random.default_rng(52);f=rng.normal(size=(1,20,3,3));controls=rng.normal(size=(1,20,3))
    model=AffineResistanceMaterial(g,f@f.swapaxes(-1,-2)+np.eye(3)*.2,controls,resistance_degree=3,velocity_degree=3)
    owner=model.compile(precision=precision,method='tet_quadrature',device=DEVICE,nodes=nodes);b=owner.prepare([[.2]*3],1.);dtype=b.batch.evaluator.dtype
    u=torch.ones((1,3),device=DEVICE,dtype=dtype);mass=torch.ones(1,device=DEVICE,dtype=dtype);L=torch.zeros((1,3,3),device=DEVICE,dtype=dtype)
    b.apply_device(u,mass,L);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=b.apply_device(u,mass,L)
    u.mul_(.7);mass.mul_(.4);L.add_(.1);graph.replay();observed=[x.clone() for x in out];expected=owner.prepare([[.2]*3],1.).apply_device(u,mass,L)
    for got,want in zip(observed,expected):assert torch.equal(got,want)

def test_fresh_without_warp_imports():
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
    options=dict(method='tet_quadrature',precision=p,device=DEVICE)
    assert Evaluator(g,baseline(3),**options).evaluate([[.2]*3],1.)[0,0]>0
    assert FieldEvaluator(PolynomialField.basis(g,2),**options).evaluate([[.2]*3],1.).shape==(1,10)
    m=AffineResistanceMaterial(g,[[np.eye(3)]],np.zeros((1,4,3)))
    assert m.prepare([[.2]*3],1.,**options).apply([[1,2,3]],[1.],np.zeros((1,3,3))).dissipation>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
