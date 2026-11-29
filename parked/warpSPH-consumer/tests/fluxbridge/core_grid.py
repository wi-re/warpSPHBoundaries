"""Particle grid for FluxBridge wall tests, built with warpSPHCore's compact hash."""
from types import SimpleNamespace

import numpy as np
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots


def core_grid(positions, supports, *, precision, device):
    """Return (grid, cell_width, support_bound) for host test positions and supports."""
    real = getattr(wp, precision)
    q = np.asarray(positions, dtype=precision).reshape(-1, 2)
    h = np.asarray(supports, dtype=precision).reshape(-1)
    pad = 2 * float(h.max())
    lower, upper = q.min(axis=0) - pad, q.max(axis=0) + pad
    domain = SimpleNamespace(dim=2, min=wp.array(lower, dtype=real, device=device),
                             max=wp.array(upper, dtype=real, device=device),
                             periodic=wp.zeros(2, dtype=bool, device=device))
    slots = makeHashMapSlots(len(q), domain, wp.array([h.max()], dtype=real, device=device), device=device)
    grid = slots.update_device(wp.array(q, dtype=real, device=device), wp.array(h, dtype=real, device=device))
    return grid, slots.hCell, slots.radius
