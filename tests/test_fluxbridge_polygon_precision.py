"""Independent topology/execution storage policy for native compact polygons."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from warpSPHBoundaries.fluxbridge import PolygonEvaluator

DEVICE = os.environ.get('BOUNDARIES_TEST_DEVICE', 'cpu')
POINTS = np.array([[-.5, -.4], [.5, -.4], [.5, .4], [-.5, .4]])
QUERIES = np.array([[.4, .08], [-.39, .1], [.36, .31], [0., 0.], [.8, .8]])


def workspace(kernel='w2', solid='inside', *, precision='float32', topology_precision='float64',
              points=POINTS, queries=QUERIES, capacity=None, activity=True):
    e = PolygonEvaluator(points, solid=solid, precision=precision, topology_precision=topology_precision,
                         kernel=kernel, bundle='wcsph_extended', laplacian_activity=activity,
                         cover_mode='gradient', device=DEVICE)
    x = torch.tensor(queries, dtype=e.input_dtype, device=DEVICE)
    h = torch.full((len(x),), .35, dtype=e.input_dtype, device=DEVICE)
    s = e.simulation(len(x), len(x) * len(points) if capacity is None else capacity)
    s.update(x, h)
    return s, x, h


def test_precise_geometry_and_queries_are_not_quantized_before_topology():
    delta = 2.**-26
    p = np.array([[0., 0.], [1., 0.], [1., 1.+delta], [0., 1.+delta]])
    q = np.array([[.5, 1.+delta/2]])
    mixed, x, h = workspace(points=p, queries=q)
    control, _, _ = workspace(points=p, queries=q, precision='float64')
    rounded, _, _ = workspace(points=p, queries=q, topology_precision='float32')
    for s in (mixed, control, rounded):s.check()
    e = mixed.evaluator
    assert e.precision == 'float32' and e.topology_precision == 'float64'
    assert e.execution_dtype == mixed.pairs.dtype == torch.float32
    assert e.input_dtype == e.topology_dtype == e.output_dtype == mixed.aggregate.dtype == torch.float64
    np.testing.assert_array_equal(e.loops[0], p)
    torch.testing.assert_close(mixed.adjacency.positions[:, :2], x, atol=0, rtol=0)
    assert mixed.adjacency.indicator.item() == control.adjacency.indicator.item() == 1.
    assert rounded.adjacency.indicator.item() == .5
    torch.testing.assert_close(mixed.adjacency.offsets, control.adjacency.offsets, atol=0, rtol=0)
    torch.testing.assert_close(mixed.aggregate, control.aggregate, atol=2e-4, rtol=2e-5)
    # The input contract is declared, rather than inferred or silently cast.
    with pytest.raises(ValueError, match='dtype'):
        mixed.update(x.float(), h.float())


@pytest.mark.parametrize('kernel', ['w2', 'w4'])
@pytest.mark.parametrize('solid', ['inside', 'outside'])
def test_pairs_remain_fp32_and_row_outputs_keep_the_existing_fp64_sum(kernel, solid):
    s, x, h = workspace(kernel, solid)
    s.check()
    expected = torch.zeros_like(s.aggregate)
    a = s.adjacency
    for q in range(len(x)):
        correction = s.evaluator.background if a.contained[q] else a.indicator[q]
        expected[[0, 3, 5], q] = correction
        for pair in range(int(a.offsets[q]), int(a.offsets[q+1])):
            expected[:, q] += s.pairs[:, pair].double()
    torch.testing.assert_close(s.aggregate, expected, atol=0, rtol=0)
    assert torch.any(s.aggregate != s.aggregate.float().double())
    control, _, _ = workspace(kernel, solid, precision='float64')
    control.check()
    torch.testing.assert_close(s.aggregate, control.aggregate, atol=3e-4, rtol=2e-5)
    assert s.laplacian_activity().dtype == torch.float64
    c = torch.ones_like(h)
    gradient = torch.full_like(x, .03)
    result = s.contract(c, gradient).clone()
    assert result.dtype == torch.float64
    expected = torch.stack((s.aggregate[1]+.03*(s.aggregate[3]+s.aggregate[4]),
                            s.aggregate[2]+.03*(s.aggregate[4]+s.aggregate[5])), dim=1)
    torch.testing.assert_close(result, expected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize('bundle', ['density', 'pressure', 'lean', 'wcsph', 'wcsph_extended'])
def test_all_primal_bundles_and_base_storage_estimates(bundle):
    states = []
    for precision in ('float32', 'float64'):
        e = PolygonEvaluator(POINTS, precision=precision, topology_precision='float64',
                             bundle=bundle, device=DEVICE)
        x = torch.tensor(QUERIES, dtype=e.input_dtype, device=DEVICE)
        h = torch.full((len(x),), .35, dtype=e.input_dtype, device=DEVICE)
        s = e.simulation(len(x), 4*len(x)).update(x, h);s.check()
        assert s.array_bytes == e.simulation_bytes(len(x), 4*len(x))
        assert s.pairs.dtype == e.execution_dtype and s.aggregate.dtype == torch.float64
        states.append(s.aggregate.clone())
    torch.testing.assert_close(*states, atol=3e-4, rtol=2e-5)


@pytest.mark.parametrize('kernel', ['w2', 'w4'])
def test_w_laplacian_extra_products_match_differences_and_transposes(kernel):
    s, x, h = workspace(kernel)
    s.check()
    jac = torch.cat((s.moment_jacobian().clone(), s.laplacian_jacobian()[None].clone(),
                     s.extra_jacobian().clone()))
    assert jac.dtype == torch.float64
    control, xx, hh = workspace(kernel, precision='float64')
    eps = 2e-6
    for axis in range(3):
        xp, xm, hp, hm = xx.clone(), xx.clone(), hh.clone(), hh.clone()
        if axis < 2:
            xp[:, axis] += eps
            xm[:, axis] -= eps
        else:
            hp += eps
            hm -= eps
        control.update(xp, hp);control.check();plus = control.aggregate.clone()
        control.update(xm, hm);control.check();minus = control.aggregate.clone()
        torch.testing.assert_close(jac[:, :, axis], (plus-minus)/(2*eps), atol=3e-4, rtol=2e-5)
    dx, dh = torch.full_like(x, .03), torch.full_like(h, -.02)
    for channels, vjp, jvp in ((6, s.moments_vjp, s.moments_jvp),
                                (1, s.laplacian_vjp, s.laplacian_jvp),
                                (4, s.extra_vjp, s.extra_jvp)):
        load = torch.linspace(.1, .9, channels*len(x), device=x.device, dtype=x.dtype)
        load = load.reshape(len(x)) if channels == 1 else load.reshape(channels, len(x))
        product = vjp(load)
        vx, vh = product.positions.clone(), product.supports.clone()
        tangent = jvp(dx, dh).clone()
        torch.testing.assert_close((load*tangent).sum(), (vx*dx).sum()+(vh*dh).sum(), atol=1e-12, rtol=1e-12)
        assert vx.dtype == vh.dtype == tangent.dtype == torch.float64
    # Coefficient contraction derivatives retain the output-storage contract.
    c = torch.ones_like(h)
    bars = s.contract_vjp(torch.ones_like(x), c)
    assert bars.coefficients.dtype == bars.moments.dtype == torch.float64
    # Owned density backward consumes the FP64 snapshot and returns input dtype.
    u, r = x.clone().requires_grad_(), h.clone().requires_grad_()
    density = s.density_autograd(u, r)
    gradients = torch.autograd.grad(density.sum(), (u, r))
    assert density.dtype == torch.float64 and all(g.dtype == torch.float64 and g.isfinite().all() for g in gradients)


def test_defaults_validation_storage_budget_failure_and_recovery(monkeypatch):
    import warpSPHBoundaries.native.polygon as module
    for precision in ('float32', 'float64'):
        default = PolygonEvaluator(POINTS, precision=precision, device=DEVICE)
        explicit = PolygonEvaluator(POINTS, precision=precision, topology_precision=precision, device=DEVICE)
        assert default.api is explicit.api
        for a, b in zip((*default.static, default.data, default.low), (*explicit.static, explicit.data, explicit.low)):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    with np.errstate(over='ignore'):
        with pytest.raises(ValueError, match='execution storage'):
            PolygonEvaluator(POINTS*1e30+1e39, precision='float32', topology_precision='float64')
    with pytest.raises(ValueError, match='FP64 topology'):
        PolygonEvaluator(POINTS, precision='float64', topology_precision='float32')
    with pytest.raises(ValueError, match='FP64 topology'):
        PolygonEvaluator(POINTS, topology_precision='auto')
    s, x, h = workspace()
    assert s.evaluator.simulation_bytes(len(x), s.pair_capacity) == s.array_bytes
    expected = s.aggregate.clone()
    pointers = [a.data_ptr() for a in (s.aggregate, s.pairs, s.adjacency.positions)]
    s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    bad = x.clone();bad[0, 0] = 1e39
    s.update(bad, h)
    with pytest.raises(ValueError, match='finite positions'):s.check_status()
    assert not s.aggregate.any() and not s.laplacian_activity().any()
    assert not s.moment_jacobian().any() and not s.laplacian_jacobian().any() and not s.extra_jacobian().any()
    bad_h = h.clone();bad_h[0] = 1e-60
    s.update(x, bad_h)
    with pytest.raises(ValueError):s.check_status()
    s.update(x, h);s.check()
    torch.testing.assert_close(s.aggregate, expected, atol=0, rtol=0)
    assert pointers == [a.data_ptr() for a in (s.aggregate, s.pairs, s.adjacency.positions)]
    # Once warmed, update/products keep the existing allocation/readback contract.
    s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    def forbidden(*args, **kwargs):raise AssertionError('warm mixed update allocated or read back')
    with monkeypatch.context() as guard:
        for name in ('empty', 'zeros', 'tensor'):guard.setattr(torch, name, forbidden)
        guard.setattr(torch.Tensor, 'item', forbidden)
        guard.setattr(torch.Tensor, 'cpu', forbidden)
        s.update(x, h);s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    overflow, _, _ = workspace(capacity=0)
    with pytest.raises(OverflowError):overflow.check()
    assert not overflow.aggregate.any()
    empty, _, _ = workspace(queries=np.empty((0, 2)))
    assert empty.check() == 0
    monkeypatch.setattr(module, 'MAX_BYTES', s.evaluator.simulation_bytes(len(x), s.pair_capacity)-1)
    with pytest.raises(ValueError, match='workspace exceeds'):
        s.evaluator.simulation(len(x), s.pair_capacity)


def test_mixed_contract_without_warp_or_core_runtime_imports():
    code = '''
import sys, importlib.abc
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('warp', 'warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0, Reject())
import torch
from warpSPHBoundaries.fluxbridge import PolygonEvaluator
e=PolygonEvaluator.box([0.,0.],[1.,1.],precision='float32',topology_precision='float64')
s=e.simulation(1,4).update(torch.tensor([[.1,.2]],dtype=torch.float64),torch.ones(1,dtype=torch.float64))
s.check()
assert s.pairs.dtype==torch.float32 and s.aggregate.dtype==s.moment_jacobian().dtype==torch.float64
'''
    env = os.environ | dict(WARPSPHBOUNDARIES_NATIVE_BUILD='cpu', CUDA_VISIBLE_DEVICES='')
    result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout+result.stderr


def test_surface_component_matches_retained_fp32_execution_fp64_storage():
    code = '''
import sys, importlib.abc
class RejectWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0]=='warp':raise AssertionError(name)
sys.meta_path.insert(0,RejectWarp())
import torch
from warpSPHCore import ParticleState,KernelFunctions
from warpSPHBoundaries.scene import Scene,Body,SurfaceRep
from warpSPHBoundaries.fluxbridge import SceneBoundary,PolygonEvaluator
p=[[-.5,-.4],[.5,-.4],[.5,.4],[-.5,.4]]
x=torch.tensor([[.4,.08],[-.39,.1],[.36,.31],[0.,0.],[.8,.8]],dtype=torch.float64)
h=torch.full((len(x),),.35,dtype=x.dtype)
state=ParticleState(positions=x,supports=h,masses=torch.ones_like(h),densities=torch.ones_like(h),kinds=torch.zeros(len(x),dtype=torch.int32))
scene=Scene([Body(bodyId=0,reps=[SurfaceRep.polygon(p,conditioned=False)])],'cpu')
provider=SceneBoundary(scene)
assert provider.execution_dtype==torch.float32 and provider.compute_dtype(state)==torch.float64
for kernel,name in ((KernelFunctions.Wendland2,'w2'),(KernelFunctions.Wendland4,'w4')):
    old=provider.aggregate(state,.35,kernel,lean=True).out
    e=PolygonEvaluator(p,precision='float32',topology_precision='float64',kernel=name)
    s=e.simulation(len(x),len(x)*4).update(x,h);s.check()
    actual=s.aggregate
    expected=torch.stack([old['lam'][0],old['G'][0,:,0],old['G'][0,:,1],old['Cov'][0,:,0,0],old['Cov'][0,:,0,1],old['Cov'][0,:,1,1]])
    torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-5)
'''
    env = os.environ | dict(WARPSPHBOUNDARIES_NATIVE_BUILD='cpu', CUDA_VISIBLE_DEVICES='',
                            WARPSPHBOUNDARIES_BACKEND='native', WARPSPHCORE_BACKEND='native',
                            WARPSPHCORE_OPERATORS='native', warpSPHCore_PRECISION='float32')
    result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout+result.stderr


@pytest.mark.skipif(not DEVICE.startswith('cuda'), reason='CUDA driver required for actual graph/stream qualification')
def test_changed_query_support_graph_failure_recovery_and_stream():
    s, x, h = workspace()
    s.check();s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s.update(x, h);s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    x.add_(.017);h.mul_(.9);graph.replay()
    saved = [s.aggregate.clone(), s.moment_jacobian().clone(), s.laplacian_jacobian().clone(), s.extra_jacobian().clone()]
    s.update(x, h);s.check()
    for actual, expected in zip((s.aggregate, s.moment_jacobian(), s.laplacian_jacobian(), s.extra_jacobian()), saved):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    valid = x.clone()
    x[0, 0] = 1e39;graph.replay()
    with pytest.raises(ValueError):s.check_status()
    assert not s.aggregate.any() and not s.moment_jacobian().any() and not s.laplacian_jacobian().any()
    x.copy_(valid);graph.replay();s.check()
    torch.testing.assert_close(s.aggregate, saved[0], atol=0, rtol=0)
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):
        other = s.evaluator.simulation(len(x), s.pair_capacity).update(x, h)
    stream.synchronize();other.check()
    torch.testing.assert_close(other.aggregate, s.aggregate, atol=0, rtol=0)
