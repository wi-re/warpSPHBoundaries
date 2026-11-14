"""Scene import freedom is distinct from dispatch and no-Warp installation."""
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_current_native_scene_without_warp_preserves_state(tmp_path, precision):
    states = {}
    for runtime in ('warp', 'native'):
        output = tmp_path / (runtime + '.pt')
        env = os.environ | dict(WARPSPHCORE_BACKEND=runtime,
            WARPSPHCORE_OPERATORS='native', WARPSPHBOUNDARIES_BACKEND='native',
            WARPSPHBOUNDARIES_NATIVE_BUILD='cpu', warpSPHCore_PRECISION=precision,
            CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1')
        result = subprocess.run([sys.executable,
            str(Path(__file__).with_name('scene_import_probe.py')), '--output', str(output)],
            env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        states[runtime] = torch.load(output, weights_only=True)
    assert states['native'].keys() == states['warp'].keys()
    for key, value in states['native'].items():
        reference = states['warp'][key]
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, reference, rtol=0, atol=0, msg=key)
        else:
            assert value == reference, key


def test_fused_disk_native_fp32_reports_existing_accuracy_limit():
    # The runtime-native import deliberately has no warpdisk alias. This
    # consumer must reach the native disk accuracy guard, not a NameError.
    import os, subprocess, sys
    code = """
from types import SimpleNamespace as S
import torch
from warpSPHBoundaries.scene.fused import FusedWall
fw = S(dev='cpu', groups=(S(kernel='w2'),))
rep = S(centres=torch.zeros(1,2), radii=torch.tensor([.2]))
ba = S(lpos=torch.tensor([[.3,0.]]), lsup=torch.tensor([.6]))
topo = S(qi=torch.tensor([0],dtype=torch.int32), e=torch.tensor([0],dtype=torch.int32))
try:
    FusedWall._add_disks(fw,0,ba,rep,topo)
except NotImplementedError as error:
    assert 'FP32 disk tables are not qualified' in str(error)
else:
    raise AssertionError('Unqualified FP32 legacy disk table was accepted')
"""
    env = os.environ | dict(WARPSPHCORE_BACKEND='native',
        WARPSPHCORE_OPERATORS='native', WARPSPHBOUNDARIES_BACKEND='native',
        warpSPHCore_PRECISION='float32', CUDA_VISIBLE_DEVICES='')
    p = subprocess.run([sys.executable, '-c', code], env=env,
                       text=True, capture_output=True)
    assert p.returncode == 0, p.stdout + p.stderr
