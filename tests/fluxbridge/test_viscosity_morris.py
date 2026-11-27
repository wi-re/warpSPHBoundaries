"""Regularized physical Morris law; independent area integration is oracle only."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Request,Evaluator,monomials
from warpSPHBoundaries.validation.power5 import fixtures,_oracle_samples
from test_triangle_primals import geometry,inputs
from test_resident_search import DEVICES,TYPES,block
from test_polygon_domain import prepare,edges


def oracle(v,q,kernel,order):
    nodes,weights=_oracle_samples(tuple(map(tuple,v)),tuple(q),order,kernel,'viscosity_morris')
    return np.array([np.sum(weights[0]*nodes[0]**a*nodes[1]**b) for a,b in monomials(2,2)],float)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_morris_regularized_moments(device,precision,budget,kernel):
    req=tuple(Request(a,profile='viscosity_morris') for a in monomials(2,2))
    for label,v,q in fixtures(precision):
        expected=oracle(v,q,kernel,192)
        assert max(abs(expected-oracle(v,q,kernel,128))/(1+abs(expected)))<1e-11,(label,kernel)
        g=geometry([v],precision,device);s,x,h,_=inputs(g,[q],1.)
        b=Evaluator(g,req,kernel=kernel,precision=precision,device=device,search=s).prepare_device(x,h,pair_capacity=1)
        b.launch();b.check();got=b.numpy()[0]
        assert b.work_storage.capacity==0
        assert max(abs(got-expected)/(1+abs(expected)))<=budget,(label,kernel,precision,got,expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_morris_polygon_complement_scaling_residency(device,precision,budget,monkeypatch):
    req=tuple(Request(a,profile='viscosity_morris') for a in monomials(2,2))
    from warpSPHBoundaries.fluxbridge._device_polygon import full_moment
    v=np.array([[-2.,-.2],[2.,-.2],[0.,2.]])
    q=np.array([[0.,0.],[0.,-.2],[0.,.9]])
    for h in (1.,.7):
        a,*_=prepare(edges(v*h),q*h,np.full(3,h),req,precision,device)
        b,*_=prepare(edges(v*h),q*h,np.full(3,h),req,precision,device,solid='outside')
        a.launch();b.launch();a.check();b.check()
        np.testing.assert_allclose(a.numpy()+b.numpy(),np.tile([full_moment(r,'w2')*h**r.scale for r in req],(3,1)),rtol=budget,atol=budget)
        before=a.numpy().copy()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            a.launch();b.launch()
        np.testing.assert_array_equal(a.numpy(),before)


@pytest.mark.parametrize('alpha,derivative',[((3,0),()),((0,0),(0,)),((0,0,0),())])
def test_morris_rejects_other_contracts(alpha,derivative):
    with pytest.raises(ValueError):Request(alpha,derivative,profile='viscosity_morris')


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_triangle_morris_and_shifting_reuse_query_output(device, precision, budget):
    from warpSPHBoundaries.validation.power5 import scalar_oracle

    corners = np.array([[-.25,-.25], [.25,-.25], [.25,.25], [-.25,.25]])
    mesh = geometry(corners[[[0,1,2], [0,2,3]]], precision, device)
    support = .1875
    positions = np.array([[.3125,.28125], [-.3125,.03125], [.625,-.125]])
    search, queries, supports, grid = inputs(mesh, positions, support)
    morris = Request((0,0), profile='viscosity_morris')
    requests = (Request((0,0),(1,),profile='kernel_power5'), morris,
                Request((1,0),(0,)), morris)
    evaluator = Evaluator(mesh, requests, precision=precision, device=device, search=search)
    batch = evaluator.prepare_device(queries, supports, pair_capacity=6)
    collected = evaluator.prepare_device(queries, supports, pair_capacity=6, transpose=True)
    assert batch.work_storage.capacity == batch.pairs.capacity == 0
    output = batch.values.ptr
    for sites in (positions, positions[::-1].copy()):
        grid.update(sites, np.full(len(sites), support))
        queries.assign(wp.array(np.pad(sites, ((0,0),(0,1))), dtype=queries.dtype, device=device))
        search.rebuild_device()
        batch.update_device(queries, supports)
        batch.values.fill_(wp.nan)
        batch.launch()
        batch.check()
        assert batch.values.ptr == output
        actual = batch.numpy() * [support**(-r.scale) for r in requests]
        expected = [[scalar_oracle(corners/support, site/support, order=128, profile=r.profile,
                                   derivative=r.derivative, alpha=r.alpha) for r in requests] for site in sites]
        np.testing.assert_allclose(actual, expected, rtol=budget, atol=budget)

        collected.update_device(queries, supports)
        collected.pairs.fill_(wp.nan)
        collected.launch()
        collected.check()
        assert collected.retains_pair_results and np.isfinite(collected.pairs.numpy()).all()
        np.testing.assert_allclose(collected.numpy() * [support**(-r.scale) for r in requests],
                                   expected, rtol=budget, atol=budget)
