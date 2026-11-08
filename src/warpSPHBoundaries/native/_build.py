"""Lazy, standalone Torch extension loader; no Warp or core runtime imports."""
import os
from pathlib import Path
from threading import Lock

_lock = Lock()
_loaded = False


def build():
    global _loaded
    import torch
    with _lock:
        if not _loaded:
            from torch.utils.cpp_extension import load
            selected = os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD', 'auto')
            if selected not in ('auto', 'cpu', 'cuda'):
                raise ValueError('WARPSPHBOUNDARIES_NATIVE_BUILD must be auto, cpu or cuda')
            cuda = torch.cuda.is_available() if selected == 'auto' else selected == 'cuda'
            source = Path(__file__).parent / 'csrc'
            files = [str(source / 'edge.cpp')]
            if cuda:
                files.append(str(source / 'edge.cu'))
            load(name='warpsph_boundaries_native_' + ('cuda' if cuda else 'cpu'),
                 sources=files, extra_cflags=['-O2', '-ffp-contract=off'] + (['-DWITH_CUDA'] if cuda else []),
                 extra_cuda_cflags=['-O2', '--fmad=false'], with_cuda=cuda,
                 is_python_module=False)
            _loaded = True
    return torch.ops.warpsph_boundaries_native
