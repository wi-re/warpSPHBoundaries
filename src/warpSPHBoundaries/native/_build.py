"""Lazy per-family Torch extensions; no Warp or Core runtime dependency."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
from threading import Lock
from ._compiler import host_flags

_lock=Lock()
_selected=None
_FAMILIES={'frame':'frame','box_distance':'box_distance','edge':'edge','fused_edge':'fused_edge','box':'box','wall':'wall','search':'search','stage':'solid_step','fixed':'fixed','triangle':'triangle','contact':'contact','disk':'disk','disk_contact':'disk_contact','material':'material','material_vjp':'material_vjp','material_coefficient_vjp':'material_coefficient_vjp','material_control_vjp':'material_control_vjp','affine':'affine','reduce':'reduce'}

@lru_cache(maxsize=None)
def build(family='edge'):
    global _selected
    import torch
    if family not in _FAMILIES:raise ValueError('Unknown native boundary family')
    with _lock:
        from torch.utils.cpp_extension import load
        requested=os.environ.get('WARPSPHBOUNDARIES_NATIVE_BUILD','auto')
        if requested not in ('auto','cpu','cuda'):raise ValueError('WARPSPHBOUNDARIES_NATIVE_BUILD must be auto, cpu or cuda')
        cuda=torch.cuda.is_available() if requested=='auto' else requested=='cuda'
        if _selected is not None and _selected!=cuda:raise RuntimeError('Native build mode is locked; use a fresh interpreter')
        _selected=cuda
        source=Path(__file__).parent/'csrc';stem=_FAMILIES[family]
        files=[str(source/(stem+'.cpp'))]+([str(source/(stem+'.cu'))] if cuda else [])
        # Match the qualified reference: strict host arithmetic, fused CUDA
        # arithmetic for disk contact and base material forward actions.
        fused=family in ('disk_contact','material')
        flags=list(host_flags())+(['-DWITH_CUDA'] if cuda else [])
        cuda_flags=['-O2','--fmad=true' if fused else '--fmad=false','--diag-error=20011,20014']
        identity=hashlib.sha256((repr(flags)+('fused-cuda-v1' if fused and cuda else '')).encode()).hexdigest()[:8]
        load(name='warpsph_boundaries_'+family+'_'+('cuda_' if cuda else 'cpu_')+identity,
             sources=files,extra_cflags=flags,extra_cuda_cflags=cuda_flags,
             with_cuda=cuda,is_python_module=False)
    return torch.ops.warpsph_boundaries_native
