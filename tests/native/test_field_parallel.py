"""Wide-field scheduling: threshold, sparse coefficients and mutable graphs."""
import os
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField
from warpSPHBoundaries.fluxbridge.fields import FieldEvaluator as WarpField
from warpSPHBoundaries.native import FieldEvaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
def reject(*a,**kw):raise AssertionError('Native wide fields launched Warp')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('components',[63,64,80])
@pytest.mark.parametrize('precision,tol',[('float64',1e-10),('float32_compensated',1e-5)])
def test_wide_tensor_fields_and_transpose_at_dispatch_boundary(monkeypatch,d,components,precision,tol):
    g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);rng=np.random.default_rng(145);coefficients={tuple(int(i==0) for i in range(d)):rng.normal(size=components), (0,)*d:rng.normal(size=components), (2,)+(0,)*(d-1):rng.normal(size=components)};coefficients[(0,)*d][::3]=0;field=PolynomialField(g,[coefficients]);q=np.array([[.2]*d,[.3]*d,[3.]*d])
    for kernel in ('w2','w4'):
        expected=WarpField(field,precision=precision,device=DEVICE,kernel=kernel).evaluate(q,1.)
        with monkeypatch.context() as guard:
            guard.setattr(wp,'launch',reject);owner=FieldEvaluator(field,precision=precision,device=DEVICE,kernel=kernel);b=owner.prepare(q,1.);b.launch();np.testing.assert_allclose(b.numpy(),expected,atol=tol,rtol=tol)
            loads=np.random.default_rng(133).normal(size=(3,components));vol=np.array([.4,.7,.1]);bar=b.transpose(loads,vol);left=np.sum(b.numpy()*loads*vol[:,None]);right=np.sum(owner.host_plan.coefficients*bar);assert abs(left-right)<tol*(1+abs(left))
@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA wide-field coefficient graph')
@pytest.mark.parametrize('d',[2,3])
@pytest.mark.parametrize('components',[63,64,80])
def test_actual_graph_replay_changes_coefficient_sparsity(monkeypatch,d,components):
    monkeypatch.setattr(wp,'launch',reject);g=Geometry([np.vstack([np.zeros(d),2*np.eye(d)])],d);values=np.linspace(-.7,.9,components);field=PolynomialField(g,[{(0,)*d:values,(2,)+(0,)*(d-1):values*.3}]);owner=FieldEvaluator(field,precision='float32_compensated',device=DEVICE);b=owner.prepare([[.2]*d,[.3]*d],1.);b.launch();saved=b.values.clone();coefficients=owner.coefficients.clone();torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):b.launch()
    owner.coefficients.zero_();graph.replay();assert not b.values.any();owner.coefficients.copy_(coefficients);graph.replay();torch.testing.assert_close(b.values,saved,atol=0,rtol=0)
    owner.coefficients.add_(.01);graph.replay();observed=b.values.clone();b.launch();torch.testing.assert_close(observed,b.values,atol=0,rtol=0)
