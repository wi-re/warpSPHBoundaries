"""Independent native weighted sphere/plane-shell primal gates."""
import importlib.util,os,subprocess,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.native.shell import SphereShellEvaluator,PlanarShellEvaluator
from warpSPHBoundaries.native.reduced import RadialEvaluator
from warpSPHBoundaries.fluxbridge.contract import Request,baseline
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@lru_cache(None)
def existing(name):
    path=Path(__file__).parents[1]/'fluxbridge'/('test_'+name+'.py');spec=importlib.util.spec_from_file_location('_native_'+name+'_cases',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.SphereShellEvaluator=SphereShellEvaluator;module.RadialEvaluator=RadialEvaluator
    def planar(kind,dimension,requests=None,*,method='analytic',**options):
        assert dimension==3 and method=='shell_quadrature'
        return PlanarShellEvaluator(kind,requests,**options)
    module.PlanarEvaluator=planar;return module

def reject(*a,**kw):raise AssertionError('Native shell launched Warp')

@pytest.mark.parametrize('precision,budget',[('float32',1e-5),('float64',1e-14)])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_independent_degree_nine_caps_planes_bands(monkeypatch,precision,budget,kernel):
    monkeypatch.setattr(wp,'launch',reject)
    existing('sphere_shell').test_degree_nine_and_second_derivatives_against_independent_caps(DEVICE,precision,budget,kernel)
    existing('planar_shell').test_all_degree_nine_jets_against_frozen_reference(DEVICE,kernel,precision,budget)

@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
def test_units_subset_empty_limits_reuse(monkeypatch,precision,tol):
    monkeypatch.setattr(wp,'launch',reject)
    existing('sphere_shell').test_baseline_units_centre_subsets_empty_and_polynomial_work(DEVICE,precision,tol)
    n=[2/3,-1/3,2/3];d=np.array([-.5,0,1e-18,-1e-18,.2,1.,2.,-2.])
    for kind in ('plane','strip'):
        e=PlanarShellEvaluator(kind,precision=precision,device=DEVICE);kw={} if kind=='plane' else dict(half_widths=.2)
        b=e.prepare(d,n,1.,**kw);b.work.fill_(123);b.facets.fill_(456);b.launch();value=b.numpy();b.launch();np.testing.assert_array_equal(b.numpy(),value)
        scaled=e.evaluate(d*3,n,3.,**({} if kind=='plane' else dict(half_widths=.6)))
        np.testing.assert_allclose(scaled,value*np.array([3.**r.scale for r in e.requests]),atol=tol,rtol=tol)
        np.testing.assert_array_equal(value[-2],0.)
        req=[e.requests[-1],e.requests[0],e.requests[4],e.requests[-1]]
        subset=PlanarShellEvaluator(kind,req,precision=precision,device=DEVICE)
        np.testing.assert_allclose(subset.evaluate(d,n,1.,**kw),value[:,[-1,0,4,-1]],atol=tol,rtol=tol)
        assert e.evaluate([],n,1.,**kw).shape==(0,28)
        assert PlanarShellEvaluator(kind,[],device=DEVICE).evaluate(d,n,1.,**kw).shape==(len(d),0)

def test_complete_query_and_weighted_derivatives(monkeypatch):
    monkeypatch.setattr(wp,'launch',reject);q=np.array([.4,-.2,.3]);eps=1e-5;alpha=(3,2,1)
    lower=[tuple(a-(i==j) for i,a in enumerate(alpha)) for j in range(3)]
    requests=[Request(alpha),*[Request(alpha,(j,)) for j in range(3)],*[Request(a) for a in lower]]
    for req in (baseline(3),requests):
        e=SphereShellEvaluator(req,device=DEVICE);ids={r:i for i,r in enumerate(req)}
        def moments(p):
            length=np.linalg.norm(p);return e.evaluate(length-.35,p/length,1.,radii=.35)[0]
        v=moments(q)
        for j in range(3):
            delta=np.eye(3)[j]*eps;diff=(moments(q+delta)-moments(q-delta))/(2*eps)
            if req==requests:np.testing.assert_allclose(diff[0],v[1+j]-alpha[j]*v[4+j],atol=1e-10,rtol=2e-7)
            else:np.testing.assert_allclose(diff[0],v[ids[Request((0,0,0),(j,))]],atol=2e-8,rtol=2e-7)
    e=PlanarShellEvaluator('strip',kernel='w6',device=DEVICE);n=np.array([2/3,-1/3,2/3]);v=e.evaluate(.1,n,1.,half_widths=.2)[0];ids={r:i for i,r in enumerate(e.requests)}
    for j in range(3):
        diff=(e.evaluate(.1+2e-5*n[j],n,1.,half_widths=.2)-e.evaluate(.1-2e-5*n[j],n,1.,half_widths=.2))[0]/4e-5
        np.testing.assert_allclose(diff[0],v[ids[Request((0,0,0),(j,))]],atol=1e-8,rtol=1e-7)

@pytest.mark.parametrize('precision,h',[('float64',1e-154),('float32',7e-20)])
def test_physical_overflow(monkeypatch,precision,h):
    monkeypatch.setattr(wp,'launch',reject)
    existing('sphere_shell').test_finite_normalized_values_cannot_hide_physical_overflow(DEVICE,precision,h)

def test_domains_resources_and_ad(monkeypatch):
    from warpSPHBoundaries.native import shell
    monkeypatch.setattr(wp,'launch',reject)
    for factory,args in ((SphereShellEvaluator,()),(PlanarShellEvaluator,('plane',))):
        for kw in ({'precision':'float32_compensated'},{'nodes':7},{'nodes':65},{'kernel':'bad'},{'requests':[Request((0,0))]}):
            with pytest.raises(ValueError):factory(*args,**kw)
        ev=factory(*args,device=DEVICE)
        with pytest.raises(NotImplementedError):ev.prepare(torch.tensor([0.],requires_grad=True),[0,0,1],1.,**(dict(radii=.5) if not args else {}))
    ev=SphereShellEvaluator(device=DEVICE)
    for d,n,h,r in ((-1,[0,0,1],1,.5),(0,[0,0,2],1,.5),(0,[0,0,1],0,.5),(0,[0,0,1],1,-1)):
        with pytest.raises(ValueError):ev.prepare(d,n,h,radii=r)
    monkeypatch.setattr(shell,'MAX_BATCH_BYTES',1)
    with pytest.raises(ValueError,match='budget'):ev.prepare(0,[0,0,1],1.,radii=.5)

@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
def test_same_rule_reference_parity(monkeypatch,precision,tol):
    from warpSPHBoundaries.fluxbridge.sphere_shell import SphereShellEvaluator as ReferenceSphere
    from warpSPHBoundaries.fluxbridge.planar import PlanarEvaluator as ReferencePlanar
    req=[Request((0,0,0)),Request((9,0,0)),Request((2,3,4),(0,2))];n=[2/3,-1/3,2/3]
    for kernel in ('w2','w4','w6','cubic'):
        for kind in ('sphere','plane','strip'):
            options=dict(kernel=kernel,precision=precision,device=DEVICE);kw=dict(radii=.5) if kind=='sphere' else (dict(half_widths=.2) if kind=='strip' else {})
            expected=ReferenceSphere(req,**options).prepare([-.2,0,.2],n,1.,**kw) if kind=='sphere' else ReferencePlanar(kind,3,req,method='shell_quadrature',**options).prepare([-.2,0,.2],n,1.,**kw)
            expected.launch()
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',reject)
                observed=SphereShellEvaluator(req,**options).prepare([-.2,0,.2],n,1.,**kw) if kind=='sphere' else PlanarShellEvaluator(kind,req,**options).prepare([-.2,0,.2],n,1.,**kw)
                observed.launch();np.testing.assert_allclose(observed.numpy(),expected.numpy(),atol=tol,rtol=tol)
                if kind=='sphere':assert observed.quadrature['nodes']==expected.quadrature['nodes']

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA graphs and streams')
@pytest.mark.parametrize('precision,tol',[('float32',1e-5),('float64',1e-14)])
@pytest.mark.parametrize('kind',['sphere','plane','strip'])
def test_graph_mutable_geometry_and_stale_scratch(monkeypatch,precision,tol,kind):
    monkeypatch.setattr(wp,'launch',reject);kw=dict(radii=.5) if kind=='sphere' else (dict(half_widths=.2) if kind=='strip' else {})
    ev=SphereShellEvaluator(precision=precision,device=DEVICE) if kind=='sphere' else PlanarShellEvaluator(kind,precision=precision,device=DEVICE)
    b=ev.prepare([0.,.1,2.],[0,0,1],1.,**kw);b.launch();stream=torch.cuda.Stream();graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):b.launch()
    stream.synchronize()
    with torch.cuda.graph(graph,stream=stream):b.launch()
    expected=ev.prepare([.1,.2,.3],[0,0,1],1.,**kw);expected.launch()
    with torch.cuda.stream(stream):
        b.lower.copy_(expected.lower);b.upper.copy_(expected.upper);b.facets.fill_(456.);b.work.fill_(123.);graph.replay()
    stream.synchronize();np.testing.assert_allclose(b.numpy(),expected.numpy(),atol=tol,rtol=tol)

def test_fresh_no_warp_import():
    code="""
import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warpSPHCore_config':raise ModuleNotFoundError(name)
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,Guard())
from warpSPHBoundaries.native.shell import SphereShellEvaluator,PlanarShellEvaluator
for p in ('float32','float64'):
    assert SphereShellEvaluator(precision=p,device=DEVICE).evaluate(0.,[0,0,1],1.,radii=.5).shape==(1,28)
    for kind in ('plane','strip'):
        assert PlanarShellEvaluator(kind,precision=p,device=DEVICE).evaluate(0.,[0,0,1],1.,**({} if kind=='plane' else dict(half_widths=.2))).shape==(1,28)
assert not any(n=='warp' or n.startswith('warp.') or n.startswith('warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    r=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert r.returncode==0,r.stdout+r.stderr
