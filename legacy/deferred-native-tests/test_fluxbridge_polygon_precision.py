"""Uniform native polygon precision, instruction audit and real lifecycle checks."""
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from warpSPHBoundaries.native.polygon import PolygonEvaluator

DEVICE = os.environ.get('BOUNDARIES_TEST_DEVICE', 'cpu')
POINTS = np.array([[-.5, -.4], [.5, -.4], [.5, .4], [-.5, .4]])
QUERIES = np.array([[.4, .08], [-.39, .1], [.36, .31], [0., 0.], [.8, .8]])


def workspace(precision='float32', kernel='w2', capacity=20):
    e = PolygonEvaluator(POINTS, precision=precision, kernel=kernel, bundle='wcsph_extended',
                         cover_mode='gradient', laplacian_activity=True, device=DEVICE)
    x = torch.tensor(QUERIES, dtype=e.dtype, device=DEVICE)
    h = torch.full((len(x),), .35, dtype=e.dtype, device=DEVICE)
    return e.simulation(len(x), capacity).update(x, h), x, h


@pytest.mark.parametrize('precision', ['float32', 'float64'])
@pytest.mark.parametrize('kernel', ['w2', 'w4'])
def test_entire_evaluation_products_and_owned_ad_use_selected_precision(precision, kernel):
    s, x, h = workspace(precision, kernel);s.check()
    e = s.evaluator
    assert e.dtype == e.execution_dtype == e.topology_dtype == e.input_dtype == e.output_dtype == x.dtype
    assert s.array_bytes == e.simulation_bytes(len(x), s.pair_capacity)
    outputs = [s.moment_jacobian(), s.laplacian_jacobian(), s.extra_jacobian(),
               s.contract(torch.ones_like(h)), s.laplacian_activity()]
    for owner in (e, s, s.adjacency):
        for value in vars(owner).values():
            for tensor in value if isinstance(value, tuple) else (value,):
                if isinstance(tensor, torch.Tensor) and tensor.is_floating_point():
                    assert tensor.dtype == e.dtype
    for value in outputs:assert value.dtype == e.dtype and value.isfinite().all()
    assert e.low.numel() == 0  # No high/low geometry representation.
    # Row reduction is performed in the selected type, including the correction.
    expected = torch.zeros_like(s.aggregate)
    for q in range(len(x)):
        a = s.adjacency
        expected[[0,3,5], q] = e.background if a.contained[q] else a.indicator[q]
        for j in range(int(a.offsets[q]), int(a.offsets[q+1])):expected[:,q] += s.pairs[:,j]
    torch.testing.assert_close(s.aggregate, expected, atol=0, rtol=0)
    u, r = x.clone().requires_grad_(), h.clone().requires_grad_()
    density = s.density_autograd(u, r)
    bars = torch.autograd.grad(density.sum(), (u, r))
    assert density.dtype == e.dtype and all(bar.dtype == e.dtype and bar.isfinite().all() for bar in bars)
    with pytest.raises(ValueError, match='dtype'):s.update(x.to(torch.float64 if precision=='float32' else torch.float32), h)
    with pytest.raises(ValueError, match='dtype'):s.update(x, h, indicator=s.adjacency.indicator.to(torch.float64 if precision=='float32' else torch.float32))


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_mixed_precision_rejected_and_declared_geometry_resolution(precision):
    other = 'float64' if precision=='float32' else 'float32'
    with pytest.raises(TypeError, match='topology_precision'):
        PolygonEvaluator(POINTS, precision=precision, topology_precision=other)
    delta = 2.**-26
    p = np.array([[0.,0.],[1.,0.],[1.,1.+delta],[0.,1.+delta]])
    e = PolygonEvaluator(p, precision=precision, device=DEVICE)
    x = torch.tensor([[.5,1.+delta/2]], dtype=e.dtype, device=DEVICE)
    h = torch.ones(1, dtype=e.dtype, device=DEVICE)
    a = e.adjacency(1,4).update(x,h);a.check()
    assert a.indicator.item() == (.5 if precision=='float32' else 1.)
    default = PolygonEvaluator(POINTS, precision=precision, device=DEVICE)
    assert default.topology_precision==precision


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_failures_products_recovery_and_warmed_allocation_contract(precision, monkeypatch):
    s, x, h = workspace(precision);s.check()
    s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    expected = s.aggregate.clone()
    bad = x.clone();bad[0,0] = float('nan')
    s.update(bad,h)
    with pytest.raises(ValueError):s.check_status()
    for output in (s.aggregate,s.moment_jacobian(),s.laplacian_jacobian(),s.extra_jacobian(),s.laplacian_activity()):
        assert not output.any()
    s.update(x,h);s.check();torch.testing.assert_close(s.aggregate, expected, atol=0, rtol=0)
    def forbidden(*args, **kwargs):raise AssertionError('warm evaluation allocated or read back')
    with monkeypatch.context() as guard:
        for name in ('empty','zeros','tensor'):guard.setattr(torch,name,forbidden)
        guard.setattr(torch.Tensor,'item',forbidden);guard.setattr(torch.Tensor,'cpu',forbidden)
        s.update(x,h);s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    overflow, _, _ = workspace(precision, capacity=0)
    with pytest.raises(OverflowError):overflow.check()
    assert not overflow.aggregate.any() and not overflow.moment_jacobian().any()


@pytest.mark.skipif(platform.machine().lower() not in ('x86_64','amd64') or not shutil.which('c++'),
                    reason='x86 C++ instruction audit')
@pytest.mark.parametrize('kernel', ['w2','w4'])
@pytest.mark.parametrize('product', [False,True,'laplacian','extras'])
def test_compiled_fp32_arithmetic_has_no_fp64_instructions_or_two_word_values(tmp_path, kernel, product):
    from warpSPHBoundaries.native._polygon_code import polygon_source
    from warpSPHBoundaries.native._compiler import host_flags
    import warpSPHBoundaries.native.polygon as module
    bundle = 'lean' if product is True else 'wcsph' if product=='laplacian' else 'wcsph_extended'
    code = polygon_source(kernel,bundle,'float32',derivatives=product)
    assert 'Pair' not in code and 'double' not in code
    code = code.replace('#define LD(...) (*wp::address(__VA_ARGS__))','#define LD(...) native_at(__VA_ARGS__)')
    source = '#include "polygon.h"\nnamespace boundary_polygon {\n'
    source += 'inline float element(Vector3<float> x,float h,int64_t tet,int side,int unsplit,Matrix<float> output,int64_t row,Geometry<float> g){\n'+code+'}\n}\n'
    source += '''extern "C" void probe(boundary_polygon::Args<float> a,int64_t i,int mode){
 if(mode==0)a.count(i);else if(mode==1)a.fill(i);else if(mode==2)a.classify(i,false);else if(mode==3)a.assemble(i);
 else boundary_polygon::element({a.x[3*i],a.x[3*i+1],0.f},a.h[i],0,1,0,{a.pairs,a.k},i,{{a.data,4},{a.low,4},nullptr});
}\n'''
    cpp, assembly = tmp_path/'probe.cpp', tmp_path/'probe.s'
    cpp.write_text(source)
    result = subprocess.run(['c++',*host_flags(),'-std=c++17','-fno-tree-vectorize','-S',str(cpp),
                              '-I'+str(Path(module.__file__).parent/'csrc'),'-o',str(assembly)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    text = assembly.read_text()
    assert not re.search(r'\b(?:v?(?:add|sub|mul|div|sqrt)(?:sd|pd)|v?cvtss2sd|v?cvtsd2ss)\b',text)
    assert not re.search(r'\b(?:log|sqrt|atan2|nextafter)@',text)
    assert re.search(r'\b(?:v?(?:add|sub|mul|div)(?:ss|ps))\b',text), 'audit did not contain the computation'


def test_uniform_contract_without_warp_or_core_runtime_imports():
    code = '''
import sys,importlib.abc
class Reject(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('warp','warpSPHCore'):raise AssertionError(name)
sys.meta_path.insert(0,Reject())
import torch
from warpSPHBoundaries.native.polygon import PolygonEvaluator
for precision in ('float32','float64'):
 e=PolygonEvaluator.box([0.,0.],[1.,1.],precision=precision)
 s=e.simulation(1,4).update(torch.tensor([[.1,.2]],dtype=e.dtype),torch.ones(1,dtype=e.dtype));s.check()
 assert s.pairs.dtype==s.aggregate.dtype==s.adjacency.positions.dtype==s.moment_jacobian().dtype==e.dtype
'''
    result = subprocess.run([sys.executable,'-c',code],env=os.environ|dict(WARPSPHBOUNDARIES_NATIVE_BUILD='cpu',CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,timeout=180)
    assert result.returncode==0,result.stdout+result.stderr


@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA driver required for graph and stream qualification')
@pytest.mark.parametrize('precision', ['float32','float64'])
def test_changed_query_support_graph_failure_recovery_and_stream(precision):
    s, x, h = workspace(precision);s.check()
    s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        s.update(x,h);s.moment_jacobian();s.laplacian_jacobian();s.extra_jacobian()
    x.add_(.017);h.mul_(.9);graph.replay();s.check()
    saved = [s.aggregate.clone(),s.moment_jacobian().clone(),s.laplacian_jacobian().clone(),s.extra_jacobian().clone()]
    s.update(x,h);s.check()
    for actual,expected in zip((s.aggregate,s.moment_jacobian(),s.laplacian_jacobian(),s.extra_jacobian()),saved):
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    valid = x.clone();x[0,0] = float('nan');graph.replay()
    with pytest.raises(ValueError):s.check_status()
    assert not s.aggregate.any() and not s.moment_jacobian().any()
    x.copy_(valid);graph.replay();s.check()
    torch.testing.assert_close(s.aggregate,saved[0],atol=0,rtol=0)
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):other = s.evaluator.simulation(len(x),s.pair_capacity).update(x,h)
    stream.synchronize();other.check();torch.testing.assert_close(other.aggregate,s.aggregate,atol=0,rtol=0)
