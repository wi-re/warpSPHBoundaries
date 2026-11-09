"""Pure fused-group metadata shared by reference and native scene execution."""
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class FusedGroup:
    """one kernel of the fused launch: `kernel` (registered name), `channels` (None = all nine), the route and its Chebyshev resolution (None: chosen as `edge_channels` does)."""
    kernel: str
    channels: Optional[tuple] = None
    route: Optional[str] = None          # "mono" | "cheb"
    nodes: Optional[int] = None
    panels: Optional[int] = None

    def resolved(self):
        from ..native.backend import native_runtime
        if native_runtime():
            import torch
            from ..native.edge import _precision, STABLE_KERNELS
            dtype = _precision(None)
            IS_F32, IS_F64 = dtype == torch.float32, dtype == torch.float64
            precision_name = str(dtype).removeprefix('torch.')
        else:
            from . import warpbc
            from .precision import IS_F32, IS_F64, real
            STABLE_KERNELS = warpbc.STABLE_KERNELS
            precision_name = real.__name__
        route, nodes, panels = self.route, self.nodes, self.panels
        if route is None:
            reg = STABLE_KERNELS.get(self.kernel)
            if reg is not None:
                route, (nodes, panels) = "cheb", reg
            elif IS_F32:
                route, nodes, panels = "cheb", 8, 6
            else:
                route = "mono"
        if route == "cheb" and nodes is None:
            nodes, panels = 8, 6
        if route == "mono" and not IS_F64:
            raise NotImplementedError("the monomial plan is float64 only (active precision %s): use the Chebyshev route" % precision_name)
        return FusedGroup(self.kernel, None if self.channels is None else tuple(sorted(set(int(c) for c in self.channels))), route, nodes, panels)

