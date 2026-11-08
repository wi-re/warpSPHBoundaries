"""Native frozen search consumers, error policies and import isolation."""
import os,subprocess,sys
import numpy as np
import pytest
from warpSPHBoundaries.native.device_search import DeviceSearch
from warpSPHBoundaries.native.general import Evaluator
from warpSPHBoundaries.fluxbridge.geometry import Geometry,adjacency
from warpSPHBoundaries.fluxbridge.contract import baseline,Request

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
def test_general_device_search_consumer_matches_host(dimension,precision,budget):
    d=dimension;v=np.vstack((np.zeros(d),2*np.eye(d)))
    g=Geometry([v,v+np.array([4.]+[0.]*(d-1))],d)
    q=np.array([[.2]*d,[4.2]+[.2]*(d-1),[50.]*d]);h=np.array([1.,.7,1.])
    native=Evaluator(g,baseline(d),precision=precision,device=DEVICE,search='device')
    got=native.prepare(q,h);got.launch()
    expected=Evaluator(g,baseline(d),precision=precision,device=DEVICE).evaluate(q,h)
    np.testing.assert_allclose(got.numpy(),expected,rtol=0,atol=0)
    assert native.device_search.last_metrics['interactions']==got.count
    streamed,metrics=native.evaluate_streamed(q,h,chunk_size=2,return_metrics=True)
    np.testing.assert_allclose(streamed,expected,rtol=0,atol=0)
    assert metrics['search']=='device'


def test_frozen_search_errors_empty_and_periodic(monkeypatch):
    import warpSPHBoundaries.native.device_search as module
    g=Geometry([[[0,0],[1,0],[1,1],[0,1]]],2);s=DeviceSearch(g,device=DEVICE)
    assert s.prepare([],1).offsets.tolist()==[0]
    assert DeviceSearch(Geometry([],3),device=DEVICE).prepare([[0,0,0]],1).offsets.tolist()==[0,0]
    with pytest.raises(ValueError,match='periods'):s.prepare([[0,0]],1,periods=(-1,1))
    with pytest.raises(ValueError,match='4096'):s.prepare([[0,0]],100,periods=(1,1))
    with pytest.raises(ValueError,match='integer'):s.prepare([[1e20,0]],1,periods=(1,0))
    with pytest.raises(ValueError,match='box range'):DeviceSearch(Geometry([[[0,0],[1e38,0],[0,1e38]]],2),device=DEVICE)
    q=np.array([[.1,.2],[3.1,-4.8]])
    a=s.prepare(q,1.5,periods=(1,1));ref=adjacency(g,q,1.5,periods=(1,1))
    tuples=lambda csr:set(zip(csr.query,csr.element,map(tuple,csr.shift)))
    assert tuples(ref)<=tuples(a)
    for qi,ei,shift in tuples(a)-tuples(ref):
        delta=np.maximum(np.maximum(g.bounds[ei,0]-(q[qi]-shift),(q[qi]-shift)-g.bounds[ei,1]),0)/1.5
        assert abs(np.dot(delta,delta)-1)<2e-14
    out=Evaluator(g,[Request((0,0))],device=DEVICE,search='device').evaluate(q,1.5,periods=(1,1))
    np.testing.assert_allclose(out,1.,rtol=0,atol=1e-10)
    monkeypatch.setattr(module,'MAX_SEARCH_BYTES',1)
    with pytest.raises(ValueError,match='storage exceeds'):s.prepare([[0,0]],1)
    g.revision='changed'
    with pytest.raises(ValueError,match='stale'):s.prepare([[0,0]],1)


def test_native_device_search_import_without_warp():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.native.device_search import DeviceSearch
from warpSPHBoundaries.native.general import Evaluator
from warpSPHBoundaries.fluxbridge.geometry import Geometry
from warpSPHBoundaries.fluxbridge.contract import baseline
g=Geometry([[[0,0],[1,0],[0,1]]],2)
a=DeviceSearch(g,device=DEVICE).prepare([[.2,.1]],1.)
assert a.query.tolist()==[0] and not a.query.flags.writeable
v=Evaluator(g,baseline(2),device=DEVICE,search='device').evaluate([[.2,.1]],1.)
assert v[0,0]>0
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr
