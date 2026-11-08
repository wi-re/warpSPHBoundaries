"""Native edge channels reuse the repository's independent 40-digit fixtures.

CPU/CUDA and precision are separate processes. This is a standalone operator
port; it does not qualify production scene dispatch or derivatives.
"""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import EdgePlan, edge_channels, indicator_vector

DEVICE = os.environ.get('BOUNDARIES_TEST_DEVICE', 'cpu')
PRECISION = os.environ.get('BOUNDARIES_TEST_PRECISION', 'float64')
DTYPE = getattr(torch, PRECISION)
NP_TYPE = getattr(np, PRECISION)
DATA = json.loads((Path(__file__).parents[1]/'fixtures/edge2d_golden.json').read_text())


def polygon(case):
    v = np.array([[float(Fraction(n)) for n in row] for row in case['polygon']])
    area = np.sum(v[:, 0]*np.roll(v[:, 1], -1)-v[:, 1]*np.roll(v[:, 0], -1))
    if area < 0:
        v = v[::-1].copy()
    x = np.array([float(Fraction(n)) for n in case['x']])
    h = float(Fraction(case['h']))
    edges = np.column_stack((np.arange(len(v)), np.roll(np.arange(len(v)), -1)))
    return v, x, h, edges


def rounded_indicator(v, x, h):
    # SurfaceRep's half-open winding rule, using the SAME rounded relative
    # coordinates/products as the edge jumps. np2d.Geo's older divided-ray
    # test can round a crossing to x=0 and miss an inside FP32 boundary point.
    p = (v.astype(NP_TYPE)-x.astype(NP_TYPE))/NP_TYPE(h)
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]
    dot = (p*q).sum(1)
    if ((cross == 0) & (dot <= 0)).any():
        return float(np.where(cross == 0, NP_TYPE(0), np.arctan2(cross, dot)).sum()/NP_TYPE(2*np.pi))
    up = (p[:, 1] <= 0) & (q[:, 1] > 0) & (cross > 0)
    down = (q[:, 1] <= 0) & (p[:, 1] > 0) & (cross < 0)
    return float(up.sum()-down.sum())


@pytest.mark.parametrize('kernel', ['cubic', 'w2', 'w4', 'w6'])
@pytest.mark.parametrize('stable', [None, (16, 8)])
def test_existing_golden_nine_channels(kernel, stable):
    plan = EdgePlan(kernel, device=DEVICE, precision=PRECISION, stable=stable)
    worst = np.zeros(9)
    count = 0
    for case in DATA['cases']:
        if case['kind'] != 'element':
            continue
        v, x, h, ed = polygon(case)
        value = edge_channels(np.zeros(len(ed), dtype=np.int64), np.arange(len(ed)),
            x[None], [h], v, ed, kernel, device=DEVICE, plan=plan).cpu().numpy().sum(0)
        ind = rounded_indicator(v, x, h)
        value += ind * indicator_vector(kernel)
        gold = case['kernels'][kernel]
        lam = float(gold['value']); mg = gold['moment_grad']
        expected = np.array([lam, float(gold['moments']['1,0'])/h, float(gold['moments']['0,1'])/h,
            *[float(z)*h for z in gold['grad']], float(mg['1,0'][0])+lam,
            float(mg['1,0'][1]), float(mg['0,1'][0]), float(mg['0,1'][1])+lam])
        tolerance = np.array([5e-7, 2e-7, 2e-7, 2e-6, 2e-6, 2e-6, 2e-6, 2e-6, 2e-6]) if PRECISION == 'float32' else np.array([1e-12]*3+[1e-11]*6)
        assert np.isfinite(value).all(), (case['id'], kernel)
        error = np.abs(value-expected)
        assert (error <= tolerance).all(), (case['id'], kernel, stable, error, value, expected)
        worst = np.maximum(worst, error); count += 1
    print(json.dumps(dict(device=DEVICE, precision=PRECISION, kernel=kernel, stable=stable,
                         fixtures=count, worst_absolute=worst.tolist())), flush=True)


@pytest.mark.parametrize('stable', [False, (8, 6), (16, 8)])
@pytest.mark.parametrize('kernel', ['w2', 'w4', 'quintic', 'b7'])
def test_warp_reference_pair_channels(monkeypatch, stable, kernel):
    import warp as wp
    from warpSPHBoundaries.edge import warpbc
    assert warpbc.torch_real == DTYPE
    rng = np.random.default_rng(413)
    x = rng.uniform(-1, 1, (12, 2)); h = rng.uniform(.3, 1.2, len(x))
    v = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    ed = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 0]])
    q = np.arange(len(x)).repeat(len(ed)); e = np.tile(np.arange(len(ed)), len(x))
    q[-1], e[-1] = -999, -1  # inactive pair does not read query geometry
    # Warp serial and term-parallel routes have slightly different contraction.
    monkeypatch.setattr(warpbc, 'TERM_PARALLEL', False)
    expected = warpbc.edge_channels(q, e, x, h, v, ed, kernel, device=DEVICE, stable=stable)
    def reject(*a, **k):
        pytest.fail('Native edge execution launched Warp')
    monkeypatch.setattr(wp, 'launch', reject)
    monkeypatch.setattr(wp, 'capture_launch', reject)
    monkeypatch.setattr(wp.Launch, 'launch', reject)
    actual = edge_channels(q, e, x, h, v, ed, kernel, device=DEVICE, precision=PRECISION, stable=stable)
    assert actual.dtype == torch.float64
    torch.testing.assert_close(actual, expected, rtol=4e-5 if PRECISION == 'float32' else 5e-10,
                               atol=4e-5 if PRECISION == 'float32' else 5e-10)


def test_channels_strides_inactive_and_errors():
    v = torch.tensor([[0., -.5], [0., .5]], device=DEVICE, dtype=DTYPE)
    ed = torch.tensor([[0, 1]], device=DEVICE)
    x = torch.tensor([[.1, .2], [.2, -.1]], device=DEVICE, dtype=DTYPE)
    h = torch.ones(2, device=DEVICE, dtype=DTYPE)
    q = torch.tensor([0, 1, -999], device=DEVICE); e = torch.tensor([0, 0, -1], device=DEVICE)
    full = edge_channels(q, e, x, h, v, ed, 'w2', device=DEVICE, precision=PRECISION)
    selected = edge_channels(q.repeat_interleave(2)[::2], e, x.repeat_interleave(2, dim=1)[:, ::2], h,
        v, ed, 'w2', device=DEVICE, precision=PRECISION, channels=(0, 3, 8))
    assert not selected[-1].count_nonzero()
    for k in range(9):
        torch.testing.assert_close(selected[:, k], full[:, k] if k in (0, 3, 8) else torch.zeros_like(full[:, k]), rtol=0, atol=0)
    assert edge_channels([], [], x, h, v, ed, 'w2', device=DEVICE, precision=PRECISION).shape == (0, 9)
    with pytest.raises(ValueError, match='out of range'):
        edge_channels([0], [1], x, h, v, ed, 'w2', device=DEVICE, precision=PRECISION)
    with pytest.raises(ValueError, match='positive'):
        edge_channels([0], [0], x, h*0, v, ed, 'w2', device=DEVICE, precision=PRECISION)
    with pytest.raises(NotImplementedError, match='derivatives'):
        edge_channels([0], [0], x.requires_grad_(), h, v, ed, 'w2', device=DEVICE, precision=PRECISION)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x.detach(), torch.ones_like(x))
        with pytest.raises(NotImplementedError, match='derivatives'):
            edge_channels([0], [0], dual, h, v, ed, 'w2', device=DEVICE, precision=PRECISION)


def test_fresh_process_native_import_and_execution_without_warp():
    code = r"""
import importlib.abc, sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == 'warp' or name.startswith('warp.'):
            raise ImportError('Warp imports forbidden: '+name)
sys.meta_path.insert(0, NoWarp())
from warpSPHBoundaries.native import edge_channels
out = edge_channels([0], [0], [[.1,.2]], [1.], [[0.,-.5],[0.,.5]], [[0,1]],
                    'w2', device=DEVICE, precision=PRECISION)
assert out.shape == (1,9) and out.isfinite().all() and out.abs().max()>0
assert not any(k == 'warp' or k.startswith('warp.') for k in sys.modules)
""".replace('device=DEVICE', 'device='+repr(DEVICE)).replace('precision=PRECISION', 'precision='+repr(PRECISION))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=os.environ)
    assert result.returncode == 0, result.stdout+result.stderr


def test_live_registry_and_explicit_plan_precedence(monkeypatch):
    import importlib
    module = importlib.import_module('warpSPHBoundaries.native.edge')
    args = ([0], [0], [[.1,.2]], [1.], [[0.,-.5],[0.,.5]], [[0,1]], 'w2')
    pinned = EdgePlan('w2', device=DEVICE, precision=PRECISION, stable=False)
    mono = edge_channels(*args, device=DEVICE, precision=PRECISION, stable=False)
    monkeypatch.setitem(module.STABLE_KERNELS, 'w2', False)
    torch.testing.assert_close(edge_channels(*args, device=DEVICE, precision=PRECISION), mono, rtol=0, atol=0)
    monkeypatch.setitem(module.STABLE_KERNELS, 'w2', (16,8))
    automatic = edge_channels(*args, device=DEVICE, precision=PRECISION)
    explicit = edge_channels(*args, device=DEVICE, precision=PRECISION, stable=(16,8))
    torch.testing.assert_close(automatic, explicit, rtol=0, atol=0)
    torch.testing.assert_close(edge_channels(*args, device=DEVICE, plan=pinned), mono, rtol=0, atol=0)


def test_current_cuda_stream():
    if not DEVICE.startswith('cuda'):
        pytest.skip('CUDA stream gate')
    stream = torch.cuda.Stream(device=DEVICE)
    with torch.cuda.stream(stream):
        x = torch.arange(32, device=DEVICE, dtype=DTYPE).sin().reshape(-1,2)*.2
        h = torch.ones(len(x), device=DEVICE, dtype=DTYPE)
        q = torch.arange(len(x), device=DEVICE); e = torch.zeros_like(q)
        v = torch.tensor([[0.,-.5],[0.,.5]], device=DEVICE, dtype=DTYPE)
        ed = torch.tensor([[0,1]], device=DEVICE)
        actual = edge_channels(q,e,x,h,v,ed,'w2',device=DEVICE,precision=PRECISION)
    torch.cuda.current_stream(DEVICE).wait_stream(stream)
    expected = edge_channels(q.cpu(),e.cpu(),x.cpu(),h.cpu(),v.cpu(),ed.cpu(),'w2',precision=PRECISION)
    torch.testing.assert_close(actual.cpu(),expected,rtol=4e-5 if PRECISION=='float32' else 5e-10,atol=4e-5 if PRECISION=='float32' else 5e-10)
