"""Native polynomial field primals against qualified Warp and independent identities."""
import os,subprocess,sys
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge.geometry import Geometry
from warpSPHBoundaries.fluxbridge.field_plan import PolynomialField
from warpSPHBoundaries.fluxbridge.contract import Request
from warpSPHBoundaries.fluxbridge.fields import FieldEvaluator as WarpFieldEvaluator
from warpSPHBoundaries.native.fields import FieldEvaluator,differential
from warpSPHBoundaries.native.general import Evaluator

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('degree',[0,1,2,3])
@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
def test_native_fem_primal_parity_partition_and_derivatives(monkeypatch,dimension,degree,precision,budget):
    d=dimension;g=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d);field=PolynomialField.basis(g,degree)
    q=np.array([[.2]*d,[.3]*d]);h=[1.,.8]
    for kernel in ('w2','w4','w6','cubic'):
        for ds in ((),(0,),(0,1)):
            expected=WarpFieldEvaluator(field,kernel=kernel,derivative=ds,precision=precision,device=DEVICE).evaluate(q,h)
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Native field launched Warp')))
                ev=FieldEvaluator(field,kernel=kernel,derivative=ds,precision=precision,device=DEVICE)
                batch=ev.prepare(q,h);pointers=[t.data_ptr() for t in batch.tensors];batch.launch();actual=batch.numpy()
                np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget)
                mass=Evaluator(g,[Request((0,)*d,ds)],kernel=kernel,precision=precision,device=DEVICE).evaluate(q,h)[:,0]
                np.testing.assert_allclose(actual.sum(1),mass,atol=budget,rtol=budget)
                batch.launch();assert pointers==[t.data_ptr() for t in batch.tensors] and np.array_equal(batch.numpy(),actual)

@pytest.mark.parametrize('dimension',[2,3])
def test_field_degree_nine_and_discontinuous_traces(monkeypatch,dimension):
    from math import comb
    d=dimension;g=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d)
    cubic=PolynomialField(g,[{(3,)+(0,)*(d-1):np.array(1.)}]);field=cubic.product(cubic).product(cubic)
    q=np.full((1,d),.2)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp field product')))
    moments=Evaluator(g,[Request((k,)+(0,)*(d-1)) for k in range(10)],device=DEVICE).evaluate(q,1.)[0]
    reference=sum(comb(9,k)*.2**(9-k)*moments[k] for k in range(10))
    value=FieldEvaluator(field,device=DEVICE).evaluate(q,1.)[0]
    np.testing.assert_allclose(value,reference,atol=1e-10,rtol=1e-10)
    delta=np.zeros_like(q);delta[0,0]=1e-5
    finite=(FieldEvaluator(field,device=DEVICE).evaluate(q+delta,1.)-FieldEvaluator(field,device=DEVICE).evaluate(q-delta,1.))/(2e-5)
    gradient=FieldEvaluator(field,derivative=(0,),device=DEVICE).evaluate(q,1.)
    np.testing.assert_allclose(gradient,finite,atol=1e-9,rtol=1e-7)
    if d==2:
        g=Geometry([[[0,0],[1,0],[0,1]],[[1,1],[0,1],[1,0]]],2);field=PolynomialField.constant(g,[1.,3.]);q=[[.5,.5],[.2,.3]]
        actual=FieldEvaluator(field,device=DEVICE,search='device').evaluate(q,1.)
        first=Evaluator(Geometry([g.elements[0]],2),[Request((0,0))],device=DEVICE).evaluate(q,1.)[:,0]
        second=Evaluator(Geometry([g.elements[1]],2),[Request((0,0))],device=DEVICE).evaluate(q,1.)[:,0]
        np.testing.assert_allclose(actual,first+3*second,atol=1e-10)

@pytest.mark.parametrize('precision,budget',[('float64',1e-10),('float32_compensated',1e-5)])
def test_surface_fields_streaming_and_differential(precision,budget,monkeypatch):
    g=Geometry([[[0.,0.,.25],[2.,0.,.25],[0.,2.,.25]]],3,'surface');field=PolynomialField.constant(g,[[1.,2.,3.]])
    q=np.array([[.2,.2,0.],[.3,.1,.1],[3.,3.,0.]])
    reference=WarpFieldEvaluator(field,precision=precision,device=DEVICE).evaluate(q,1.)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp surface field')))
    ev=FieldEvaluator(field,precision=precision,device=DEVICE,search='device')
    np.testing.assert_allclose(ev.evaluate(q,1.),reference,rtol=budget,atol=budget)
    np.testing.assert_allclose(ev.evaluate_streamed(q,1.,chunk_size=2),reference,rtol=budget,atol=budget)
    result=differential(field,q,1.,hessian=True,precision=precision,device=DEVICE,search='device')
    scalar=differential(PolynomialField.constant(g,[1.]),q,1.,hessian=True,precision=precision,device=DEVICE)
    np.testing.assert_allclose(result['gradient'],np.arange(1.,4.)[None,:,None]*scalar['gradient'][:,None,:],rtol=budget,atol=budget)
    np.testing.assert_allclose(result['laplacian'],np.arange(1.,4.)[None,:]*scalar['laplacian'][:,None],rtol=budget,atol=budget)


def test_field_no_warp_core_import_and_analytic_transpose():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.native.fields import FieldEvaluator
for precision in ('float64','float32_compensated'):
    g=Geometry([[[0,0],[1,0],[0,1]]],2)
    b=FieldEvaluator(PolynomialField.basis(g,2),precision=precision,device=DEVICE,search='device').prepare([[.2,.1]],1.)
    b.launch();assert b.numpy().shape==(1,6) and b.numpy().sum()>0
    result=b.transpose([[1.]*6],[1.]);assert result.shape==(1,6,6)
    assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA frozen field graph')
@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_field_graph_replay(dimension,precision,monkeypatch):
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp field graph')))
    g=Geometry([np.vstack((np.zeros(dimension),2*np.eye(dimension)))],dimension);field=PolynomialField.basis(g,2)
    b=FieldEvaluator(field,precision=precision,device=DEVICE).prepare([[.2]*dimension,[.3]*dimension],1.)
    b.launch();expected=b.numpy();torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):b.launch()
    graph.replay();np.testing.assert_array_equal(b.numpy(),expected)
