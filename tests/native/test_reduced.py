"""Reduced native primals: original independent budgets and Cartesian identities."""
import importlib.util,json,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.reduced import RadialEvaluator,CircleEvaluator,CylinderEvaluator,DiskQuadratureEvaluator
from warpSPHBoundaries.fluxbridge.contract import baseline,Request

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
ROOT=Path(__file__).parents[1]
PRECISIONS=[('float64',1e-10),('float32',1e-5),('float32_compensated',1e-5)]

@lru_cache(None)
def existing(name):
    # Reuse acceptance identities and their tolerances, replacing execution only.
    spec=importlib.util.spec_from_file_location('_native_reduced_'+name,ROOT/'fluxbridge'/('test_'+name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for cls in (RadialEvaluator,CircleEvaluator,CylinderEvaluator,DiskQuadratureEvaluator):
        setattr(module,cls.__name__,cls)
    return module

def reject_warp(*a,**kw):raise AssertionError('Native reduced evaluator launched Warp')

@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_reduced_fixtures(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject_warp)
    radial=existing('radial');rounds=existing('round');disk=existing('diskbox')
    for kind in ('plane','sphere'):
        radial.test_independent_radial_fixtures(DEVICE,kind,kernel,precision,budget)
    rounds.test_circle_independent_volume_fixtures(DEVICE,precision,budget,kernel)
    disk.test_independent_disk_fixtures(DEVICE,precision,budget,kernel)
    cases=[c for c in rounds.CYLINDERS if c['kernel']==kernel]
    b=CylinderEvaluator(kernel=kernel,precision=precision,device=DEVICE).prepare(
        [c['distance'] for c in cases],[1.,0.,0.],1.,radii=[c['radius'] for c in cases],axes=[0.,0.,1.])
    b.work.fill_(12345.);b.launch();ref=np.array([c['invariants'] for c in cases])
    error=abs(b.work.cpu().numpy()-ref)/(1+abs(ref))
    assert np.isfinite(error).all() and error.max()<=budget
    cols={r:i for i,r in enumerate(baseline(3))};v=b.numpy()
    np.testing.assert_allclose(v[:,cols[Request((0,0,1),(2,))]],v[:,0],atol=budget,rtol=budget)
    np.testing.assert_array_equal(v[:,cols[Request((0,0,0),(2,2))]],0.)

@pytest.mark.parametrize('precision,tol',PRECISIONS)
def test_scaling_subsets_complements_reuse(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject_warp)
    existing('radial').test_radial_scaling_subset_empty_and_reuse(DEVICE,precision,tol)
    for cls in (CircleEvaluator,CylinderEvaluator):
        existing('round').test_scaling_complement_subsets_centres_and_reuse(cls,DEVICE,precision,tol)
    existing('diskbox').test_disk_scaling_subset_limits_empty_and_reuse(DEVICE,precision,tol)

@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_cartesian_derivatives_and_refinement(monkeypatch,kernel):
    monkeypatch.setattr(wp,'launch',reject_warp)
    existing('radial').test_complete_derivatives_fixed_sphere_and_plane(kernel,DEVICE)
    existing('round').test_cylinder_rotated_complete_derivatives_and_axis_invariance(kernel,DEVICE)
    existing('round').test_fixed_rule_refinement_across_scales(DEVICE,kernel)
    # The disk Cartesian identity uses the same nine channels as the radial case.
    ev=DiskQuadratureEvaluator(kernel=kernel,device=DEVICE);req=baseline(2);cols={r:i for i,r in enumerate(req)}
    def value(q):
        length=np.linalg.norm(q);return ev.evaluate(length-.7,q/length,1.,radii=.7)[0]
    q=np.array([.3,.6]);v=value(q);eps=2e-5
    for j in range(2):
        delta=np.eye(2)[j]*eps;diff=(value(q+delta)-value(q-delta))/(2*eps)
        np.testing.assert_allclose(diff[0],v[cols[Request((0,0),(j,))]],rtol=2e-7,atol=2e-8)
        for i in range(2):
            alpha=tuple(int(k==i) for k in range(2))
            np.testing.assert_allclose(diff[cols[Request(alpha)]],v[cols[Request(alpha,(j,))]]-(v[0] if i==j else 0.),rtol=2e-7,atol=2e-8)
            np.testing.assert_allclose(diff[cols[Request((0,0),(i,))]],v[cols[Request((0,0),tuple(sorted((i,j))))]],rtol=2e-7,atol=2e-8)

@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_raw_radial_random_independent_shells(monkeypatch,kernel):
    from warpSPHBoundaries.mesh3d.radial import axisymmetric
    monkeypatch.setattr(wp,'launch',reject_warp);rng=np.random.default_rng(20261022)
    d=np.r_[rng.uniform(-1,1,120),0.,1.,-1.,1.-1e-6,-1.+1e-6]
    for kind,radii in (('plane',[None]),('sphere',np.geomspace(.01,1e4,13))):
        for r in radii:
            distance=d if r is None else np.maximum(d,-r)
            b=RadialEvaluator(kind,kernel=kernel,precision='float32',device=DEVICE).prepare(distance,[0,0,1],1,**({} if r is None else dict(radii=r)))
            b.launch();ref=axisymmetric(distance,kernel,**({} if r is None else dict(radius=r)))
            work=b.work.cpu().numpy();assert np.isfinite(work).all()
            assert np.max(abs(work-ref)/(1+abs(ref)))<1e-5

def test_original_input_policies_and_ad(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject_warp)
    existing('radial').test_explicit_radial_domains();existing('round').test_input_contracts()
    for cls,kwargs,n in ((RadialEvaluator,{'kind':'sphere'},[0,0,1]),(CircleEvaluator,{},[1,0]),(CylinderEvaluator,{},[1,0,0]),(DiskQuadratureEvaluator,{},[1,0])):
        ev=cls(**kwargs,device=DEVICE)
        with pytest.raises(NotImplementedError,match='backwards'):
            ev.prepare(torch.tensor([.1],requires_grad=True),n,1.,radii=1.)

@pytest.mark.parametrize('precision,budget',PRECISIONS)
def test_warp_reference_parity(monkeypatch,precision,budget):
    from warpSPHBoundaries.fluxbridge.radial import RadialEvaluator as WarpRadial
    from warpSPHBoundaries.fluxbridge.round import CircleEvaluator as WarpCircle,CylinderEvaluator as WarpCylinder
    from warpSPHBoundaries.fluxbridge.disk import DiskQuadratureEvaluator as WarpDisk
    for cls,ref,kind in ((RadialEvaluator,WarpRadial,'plane'),(RadialEvaluator,WarpRadial,'sphere'),(CircleEvaluator,WarpCircle,'circle'),(CylinderEvaluator,WarpCylinder,'cylinder'),(DiskQuadratureEvaluator,WarpDisk,'disk')):
        n=[.6,.8] if kind in ('circle','disk') else [2/3,-1/3,2/3]
        kw={} if kind=='plane' else {'radii':np.array([.01,.2,.7,1.,10.])}
        if kind=='cylinder':kw['axes']=[1/np.sqrt(5),2/np.sqrt(5),0.]
        args=(kind,) if cls is RadialEvaluator else ()
        for kernel in ('w2','w4','w6','cubic'):
            d=np.array([-.01,-.1,0.,.3,1.]);ev=ref(*args,kernel=kernel,precision=precision,device=DEVICE)
            expected=ev.evaluate(d,n,1.,**kw)
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',reject_warp)
                actual=cls(*args,kernel=kernel,precision=precision,device=DEVICE).evaluate(d,n,1.,**kw)
            np.testing.assert_allclose(actual,expected,rtol=budget,atol=budget)

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graph and streams')
@pytest.mark.parametrize('precision,budget',PRECISIONS)
@pytest.mark.parametrize('kind',['plane','sphere','circle','cylinder','disk'])
def test_frozen_graph_mutable_inputs(monkeypatch,precision,budget,kind):
    monkeypatch.setattr(wp,'launch',reject_warp)
    cls={'plane':RadialEvaluator,'sphere':RadialEvaluator,'circle':CircleEvaluator,'cylinder':CylinderEvaluator,'disk':DiskQuadratureEvaluator}[kind]
    n=[1,0] if kind in ('circle','disk') else [1,0,0]
    kw={} if kind=='plane' else {'radii':1.}
    if kind=='cylinder':kw['axes']=[0,0,1]
    args=(kind,) if cls is RadialEvaluator else ()
    ev=cls(*args,kernel='cubic',precision=precision,device=DEVICE);b=ev.prepare([-.2,0,.2],n,1.,**kw)
    stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    with torch.cuda.stream(stream):
        b.distances.add_(.03);b.work.fill_(12345.);graph.replay();actual=b.values.clone()
    stream.synchronize();expected=ev.evaluate([-.17,.03,.23],n,1.,**kw)
    np.testing.assert_allclose(actual.cpu().numpy(),expected,rtol=budget,atol=budget)

def test_fresh_native_reduced_without_warp():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native import RadialEvaluator,CircleEvaluator,CylinderEvaluator,DiskQuadratureEvaluator
for p in ('float64','float32','float32_compensated'):
    for kind in ('plane','sphere'):
        a=RadialEvaluator(kind,precision=p,device=DEVICE).evaluate(.2,[0,0,1],1.,**({} if kind=='plane' else dict(radii=1.)))
        assert a.shape==(1,28)
    for cls,n,kw in ((CircleEvaluator,[1,0],{}),(DiskQuadratureEvaluator,[1,0],{}),(CylinderEvaluator,[1,0,0],dict(axes=[0,0,1]))):
        a=cls(precision=p,device=DEVICE).evaluate(.2,n,1.,radii=1.,**kw);assert a[0,0]>0
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
