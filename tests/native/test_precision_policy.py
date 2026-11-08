"""Default native dtype follows an already locked Core, without loading Warp."""
import os
import subprocess
import sys


def test_native_precision_follows_first_import_lock():
    code = r"""
import importlib.abc, sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == 'warp' or name.startswith('warp.'):
            raise ImportError('Warp imports forbidden: '+name)
sys.meta_path.insert(0, NoWarp())
import warpSPHCore as core
assert str(core.get_torch_precision()) == 'torch.float32'
from warpSPHBoundaries.native import EdgePlan
assert EdgePlan('w2').dtype == core.get_torch_precision()
assert EdgePlan('w2', precision='float64').dtype != core.get_torch_precision()
assert not any(k == 'warp' or k.startswith('warp.') for k in sys.modules)
"""
    env = os.environ | dict(WARPSPHCORE_BACKEND='native', WARPSPHCORE_OPERATORS='native', CUDA_VISIBLE_DEVICES='')
    env.pop('warpSPHCore_PRECISION', None)
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout+result.stderr
