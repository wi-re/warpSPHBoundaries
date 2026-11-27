"""Implicit primitive geometry only; no tier/model selection or integration."""
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch

@dataclass
class TierPolicy:
    """hard thresholds (units of the particle's own h), from docs/tier-selection-2d.md:  R/h <= tier4MaxRadius -> series, R/h >= tier3MinRadius -> curvature expansion,
    else exact elements; per particle (adaptive h), no blending."""
    tier4MaxRadius: float = 0.2
    tier3MinRadius: float = 2.0
    maxPolygonEdgeOverH: float = 1.0 / 16.0


def _device_const(obj, name, device):
    """`obj.<name>` as a float64 tensor on `device`, converted once per (value, device)."""
    cache = obj.__dict__.setdefault("_dev", {})
    val = getattr(obj, name)
    key = (name, str(device), tuple(val) if not isinstance(val, torch.Tensor) else None)
    if key not in cache:
        cache[key] = torch.as_tensor(val, dtype=torch.float64, device=device)
    return cache[key]


@dataclass
class DiskBody:
    center: Tuple[float, float]
    radius: float
    solid: str = "inside"           # 'inside': solid disk (obstacle, kappa = +1/R); 'outside': cavity wall (fluid inside the circle, kappa = -1/R)
    bodyId: int = 0

    def signed(self, pos):
        """(d, n, kappa): signed distance (positive in the fluid), unit normal pointing into the fluid, curvature."""
        c = _device_const(self, "center", pos.device)            # cached: a host tensor would be copied (a synchronisation, forbidden while a graph is captured) on every call
        v = pos - c
        r = v.norm(dim=1).clamp(min=1e-300)
        e = v / r[:, None]
        if self.solid == "inside":
            return r - self.radius, e, 1.0 / self.radius
        return self.radius - r, -e, -1.0 / self.radius

    def polygon(self, h_min, policy: TierPolicy):
        """inscribed fan triangulation used by tier 2 (solid disk only; cavities use the complement mesh outside: not supported -> raise)."""
        if self.solid != "inside":
            raise NotImplementedError("tier-2 fallback for cavity walls: supply an explicit BoundaryMesh for the gap regime")
        n = max(24, int(np.ceil(2 * np.pi * self.radius / (policy.maxPolygonEdgeOverH * h_min))))
        # area-preserving radius: polygon area equals the disk area (removes the O(1/N^2) mean bias)
        rN = self.radius * np.sqrt(2 * np.pi / (n * np.sin(2 * np.pi / n)))
        t = 2 * np.pi * np.arange(n) / n
        V = np.vstack([np.array([self.center]), np.stack([self.center[0] + rN * np.cos(t), self.center[1] + rN * np.sin(t)], 1)])
        E = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
        return V, E


@dataclass
class HalfPlaneBody:
    point: Tuple[float, float]
    normal: Tuple[float, float]     # unit normal pointing INTO THE FLUID
    bodyId: int = 0

    def signed(self, pos):
        n = _device_const(self, "normal", pos.device)
        p = _device_const(self, "point", pos.device)
        d = ((pos - p) * n).sum(1)
        return d, n.expand_as(pos), 0.0
