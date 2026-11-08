"""Explicit native 2D edge-local moment/gradient channels.

Plans retain the reference's exact rational compiler and precision-specific
monomial/stable defaults. Computation is C++/CUDA; plan creation is host work.
The public API is forward-only and eager; the internal fixed-topology Scene
route supports warmed capture. Broader FEM and no-Warp packaging remain later gates.
"""
import os
import sys
from functools import lru_cache
import numpy as np
import torch
from ..edge.channel_plan import build_plan, build_cheb_plan, _channel_rows
from ._build import build

STABLE_KERNELS = {}


def _precision(value):
    if value is None:
        active = sys.modules.get('warpSPHCore.type_config')
        if active is not None:
            value = str(active.get_torch_precision()).removeprefix('torch.')
        else:
            try:
                import warpSPHCore_config as config
                value = config.precision
            except ModuleNotFoundError:
                value = None
            value = value or os.environ.get('warpSPHCore_PRECISION', 'float64')
    aliases = {'single': 'float32', 'double': 'float64'}
    value = aliases.get(value, value)
    if value not in ('float32', 'float64'):
        raise ValueError('Native boundary kernels require float32 or float64')
    return getattr(torch, value)


class EdgePlan:
    """Reusable device constants, with explicit precision and integration route."""
    @staticmethod
    def compile(kernel, stable):
        return (build_cheb_plan if stable else build_plan)(kernel)

    def __init__(self, kernel, *, device='cpu', precision=None, stable=None, channels=None):
        self.device, self.dtype = torch.device(device), _precision(precision)
        if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Warm native edge plans before CUDA graph capture')
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Native boundary kernels support CPU/CUDA')
        if self.device.type == 'cuda' and self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        if stable is None:
            stable = STABLE_KERNELS.get(kernel, (8, 6) if self.dtype == torch.float32 else False)
        if stable is not False and (not isinstance(stable, tuple) or len(stable) != 2 or
                any(type(x) is not int or x < 1 for x in stable)):
            raise ValueError('stable must be False or a positive (nodes, panels) tuple')
        if channels is not None:
            channels = tuple(channels)
            if any(type(c) is not int or not 0 <= c < 9 for c in channels):
                raise ValueError('channels must be integers in 0..8')
        self.kernel, self.stable, self.channels = kernel, stable, channels
        pb, _ = self.compile(kernel, bool(stable))
        edges, values = _channel_rows(pb, channels)
        real = lambda data: torch.tensor(data, device=self.device, dtype=self.dtype)
        integer = lambda data, width: torch.tensor(data, device=self.device, dtype=torch.int32).reshape(-1, width)
        nodes, weights = np.polynomial.legendre.leggauss(stable[0]) if stable else ([], [])
        self.arrays = [real(pb.radii), integer(edges, 9), integer([row[:6] for row in values], 6),
            real([row[6] for row in values]), torch.tensor(pb.cn, device=self.device, dtype=torch.int32),
            real(pb.cc), real(nodes), real(weights)]
        self.panels = stable[1] if stable else 0
        self.ready = None
        if self.device.type == 'cuda':
            self.ready = torch.cuda.Event(external=True)
            self.ready.record(torch.cuda.current_stream(self.device))


@lru_cache(maxsize=128)
def _plan(kernel, device, precision, stable, channels):
    return EdgePlan(kernel, device=device, precision=precision, stable=stable, channels=channels)


def indicator_vector(kernel):
    pb, _ = build_plan(kernel)
    out = np.zeros(9)
    for row in pb.V:
        if row[2] != 1 and row[3] != 2:
            out[row[0]] += 2.0 * row[6]
    return out


def edge_channels(pair_q, pair_e, positions, supports, vertices, edges, kernel,
                  device='cpu', plan=None, as_torch=True, stable=None, channels=None, *, precision=None):
    """Dimensionless [P,9] edge contributions; returned dtype is float64.

    Negative edge IDs are inactive, matching the reference. Plans and inputs
    must be on CPU/CUDA; invalid live topology and supports fail explicitly.
    No Warp fallback, shape/geometry derivative or captured execution is used.
    """
    device = torch.device(device)
    if device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
        raise NotImplementedError('Native edge eager validation cannot run during capture')
    for value in (pair_q, pair_e, positions, supports, vertices, edges):
        if isinstance(value, torch.Tensor) and (value.requires_grad or
                torch.autograd.forward_ad.unpack_dual(value).tangent is not None):
            raise NotImplementedError('Native edge derivatives are not implemented')
    if plan is None:
        dtype = _precision(precision)
        route = STABLE_KERNELS.get(kernel, (8, 6) if dtype == torch.float32 else False) if stable is None else stable
        plan = _plan(kernel, str(device), str(dtype).removeprefix('torch.'),
                     route, None if channels is None else tuple(channels))
    elif not isinstance(plan, EdgePlan):
        raise TypeError('plan must be a native EdgePlan')
    elif plan.kernel != kernel or (precision is not None and _precision(precision) != plan.dtype):
        raise ValueError('Plan kernel/precision differs from the request')
    if device.type != plan.device.type or (device.index is not None and device.index != plan.device.index):
        raise ValueError('Plan device differs from the request')
    if channels is not None and tuple(channels) != plan.channels:
        raise ValueError('Plan channels differ from the request')
    if stable is not None and stable != plan.stable:
        raise ValueError('Plan integration route differs from the request')
    def integer(value):
        value = torch.as_tensor(value, device=plan.device)
        if value.dtype not in (torch.int32, torch.int64) and value.numel():
            raise ValueError('Topology must use integer indices')
        return value.to(torch.int64).contiguous()
    q, e, ed = map(integer, (pair_q, pair_e, edges))
    x, h, v = [torch.as_tensor(value, device=plan.device, dtype=plan.dtype).contiguous()
               for value in (positions, supports, vertices)]
    if q.ndim != 1 or e.shape != q.shape or x.ndim != 2 or x.shape[1] != 2 or h.shape != (len(x),):
        raise ValueError('Expected pair vectors, positions [N,2] and supports [N]')
    if v.ndim != 2 or v.shape[1] != 2 or ed.ndim != 2 or ed.shape[1] != 2:
        raise ValueError('Expected vertices [V,2] and edges [E,2]')
    live = e >= 0
    if bool((e[live] >= len(ed)).any()) or bool(((q[live] < 0) | (q[live] >= len(x))).any()):
        raise ValueError('Live pair index is out of range')
    if bool(((ed < 0) | (ed >= len(v))).any()):
        raise ValueError('Edge vertex index is out of range')
    if bool((~torch.isfinite(h) | (h <= 0)).any()) or not bool(torch.isfinite(x).all() & torch.isfinite(v).all()):
        raise ValueError('Geometry must be finite and supports positive')
    if plan.ready is not None:
        stream = torch.cuda.current_stream(plan.device)
        stream.wait_event(plan.ready)
        # Cache eviction must not recycle constants while another stream reads
        # them. Input conversions already allocate on the caller's stream.
        for array in plan.arrays:
            array.record_stream(stream)
    out = build().edge_channels(q, e, x, h, v, ed, plan.arrays, bool(plan.stable), plan.panels).double()
    return out if as_torch else out.cpu().numpy()


@lru_cache(maxsize=None)
def _second_builder(kernel,stable):
    from ..edge.channel_plan import _ChebBuilder, _PlanBuilder
    pb=(_ChebBuilder if stable else _PlanBuilder)(kernel)
    for ch,alpha in enumerate(((2,0),(1,1),(0,2))):pb.moment_plan(ch,alpha,1.,0)
    return pb,None


class SecondPlan(EdgePlan):
    compile=staticmethod(_second_builder)


@lru_cache(maxsize=128)
def _second_plan(kernel,device,precision,stable):
    return SecondPlan(kernel,device=device,precision=precision,stable=stable)


def second_channels(pair_q,pair_e,positions,supports,vertices,edges,kernel,device='cpu',stable=None,*,precision=None):
    dtype=_precision(precision)
    if stable is None:stable=STABLE_KERNELS.get(kernel,(16,8) if dtype==torch.float32 else False)
    plan=_second_plan(kernel,str(device),str(dtype).removeprefix('torch.'),stable)
    return edge_channels(pair_q,pair_e,positions,supports,vertices,edges,kernel,device=device,plan=plan)[:,:3]


def _fixed_channels(topology,positions,supports,vertices,edges,kernel,*,stable=None,channels=None,precision=None,second=False):
    """Internal Scene path: topology was produced by the bounded fixed-slot index.

    Public eager topology/finite-value validation remains unchanged. This path
    consumes device-produced slots and static Scene geometry without a host read.
    Warm plans before capture; shape and dtype checks remain in the native op.
    """
    from ..scene.fixedadj import FixedTopology
    if not isinstance(topology,FixedTopology):raise TypeError('Native fixed edge path requires FixedTopology')
    dtype=_precision(precision);device=positions.device
    for t in (positions,supports,vertices,edges,topology.qi,topology.e):
        if t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None:
            raise NotImplementedError('Native edge derivatives are not implemented')
    if stable is None:stable=STABLE_KERNELS.get(kernel,(16,8) if second and dtype==torch.float32 else (8,6) if dtype==torch.float32 else False)
    if second:plan=_second_plan(kernel,str(device),str(dtype).removeprefix('torch.'),stable)
    else:plan=_plan(kernel,str(device),str(dtype).removeprefix('torch.'),stable,channels)
    q,e,ed=[t.to(device=device,dtype=torch.int64).contiguous() for t in (topology.qi,topology.e,edges)]
    x,h,v=[t.to(device=device,dtype=dtype).contiguous() for t in (positions,supports,vertices)]
    if plan.ready is not None:
        stream=torch.cuda.current_stream(device);stream.wait_event(plan.ready)
        for a in plan.arrays:a.record_stream(stream)
    out=build().edge_channels(q,e,x,h,v,ed,plan.arrays,bool(plan.stable),plan.panels).double()
    return out[:,:3] if second else out


def fixed_fused_channels(topology,positions,supports,vertices,edges,groups):
    from ..edge.precision import torch_real
    values=[]
    for group in groups:
        g=group.resolved();route=(g.nodes,g.panels) if g.route=='cheb' else False
        channels=None if g.channels is None else tuple(c for c in g.channels if c<9)
        values.append(_fixed_channels(topology,positions,supports,vertices,edges,g.kernel,stable=route,channels=channels,precision=str(torch_real).removeprefix('torch.')))
    return (torch.cat(values,dim=1) if values else torch.empty((len(topology.e),0),device=positions.device,dtype=torch.float64)).to(torch_real)
