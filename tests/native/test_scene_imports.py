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
