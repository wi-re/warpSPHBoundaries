"""Term-parallel native groups, with the single-edge channel reduction order.

Plans contain only discrete metadata and exact-compiler constants. Continuous
query, support and vertex tensors enter each evaluation without preparation.
"""
from functools import lru_cache
import numpy as np
import torch
from ..edge.channel_plan import build_plan, build_cheb_plan, _channel_rows
from .edge import _precision


class FusedEdgePlan:
    def __init__(self, groups, device, precision):
        self.dtype, self.device = _precision(precision), torch.device(device)
        if self.device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Warm native fused edge plans before CUDA graph capture')
        radii, cn, cc, mr, rows, gx, gw = [], [], [], [], [], [], []
        self.groups = groups
        self.raw_fp32 = False
        for group, g in enumerate(groups):
            cheb = g.route == 'cheb'
            self.raw_fp32 |= self.dtype == torch.float32 and not cheb
            pb, _ = (build_cheb_plan if cheb else build_plan)(g.kernel)
            channels = None if g.channels is None else tuple(c for c in g.channels if c < 9)
            E, V = _channel_rows(pb, channels)
            rbase, cbase, gbase = len(radii), len(cc), len(gx)
            radii.extend(pb.radii); cc.extend(pb.cc)
            cn.extend([0]*len(pb.cc) if cheb else pb.cn)
            if cheb:
                nodes, weights = np.polynomial.legendre.leggauss(g.nodes)
                gx.extend(nodes); gw.extend(weights)
            route = (int(cheb), g.nodes or 0, g.panels or 0, gbase)
            for ch, i, a, b, R, var, gate, c0, c1 in E:
                if var != 1 and gate != 2:
                    rows.append((0,9*group+ch,i,a,b,rbase+R,cbase+c0,cbase+c1,*route));mr.append(0.)
            for ch, R, var, gate, c0, c1, mass in V:
                if var != 1 and gate != 2:
                    rows.append((1,9*group+ch,0,0,0,rbase+R,cbase+c0,cbase+c1,*route));mr.append(mass)
        start, ids = [0], []
        for ch in range(9*len(groups)):
            ids.extend(i for i, r in enumerate(rows) if r[1] == ch)
            start.append(len(ids))
        real = lambda data: torch.tensor(data, device=self.device, dtype=self.dtype)
        integer = lambda data: torch.tensor(data, device=self.device, dtype=torch.int32)
        # High-degree stable profiles dominate the actual tensile-group cost.
        # Bound shared storage and retain the serial route for other plans.
        cooperative = [i for i,r in enumerate(rows)
                       if r[8] and r[9] >= 16 and r[7]-r[6] >= 16
                       and 2*(r[10]+1)*r[9] <= 512]
        self.quadrature_size = max((2*(rows[i][10]+1)*rows[i][9] for i in cooperative),default=0)
        self.arrays = [real(radii),integer(rows).reshape(-1,12),integer(cn),real(cc),real(mr),
                       real(gx),real(gw),integer(start),integer(ids),integer(cooperative)]
        self.ready = None
        if self.device.type == 'cuda':
            self.ready = torch.cuda.Event(external=True)
            self.ready.record(torch.cuda.current_stream(self.device))


@lru_cache(maxsize=128)
def fused_plan(groups, device, precision):
    return FusedEdgePlan(groups, device, precision)


def channels(topology, positions, supports, vertices, edges, groups):
    from ..scene.fixedadj import FixedTopology
    if not isinstance(topology, FixedTopology):
        raise TypeError('Native fixed edge path requires FixedTopology')
    dtype, device = _precision(None), positions.device
    plan = fused_plan(tuple(g.resolved() for g in groups), str(device), str(dtype).removeprefix('torch.'))
    q, e, ed = [t.to(device=device,dtype=torch.int64).contiguous() for t in (topology.qi,topology.e,edges)]
    x, h, v = [t.to(device=device,dtype=dtype).contiguous() for t in (positions,supports,vertices)]
    if plan.ready is not None:
        stream = torch.cuda.current_stream(device); stream.wait_event(plan.ready)
        for array in plan.arrays: array.record_stream(stream)
    from ._edge_autograd import evaluate_fused
    return evaluate_fused(q,e,x,h,v,ed,plan)
