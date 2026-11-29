"""A built element CSR and the snapshots needed to check its lifetime."""

from dataclasses import dataclass

import torch
import warp as wp
from warpSPHCore._models import AdjacencyList
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.dataTypes.domain_t import domainData
from warpSPHCore.wp_type_config import get_torch_precision

from ..adjacency.wp_validity import STALE, bound_element_motion, check_domain, check_particle_margin
from .elements import ElementGroup
from .views import domain_view, query_views


@dataclass(frozen=True, slots=True)
class ElementAdjacency:
    """Core CSR plus the inputs needed for its deferred validity check."""

    csr: AdjacencyList
    status: wp.array
    _group: ElementGroup
    _domain: domainData
    _poses: wp.array
    _ordering_key: int | None

    def stale_flag(self, positions, supports, domain, *, ordering_key=None):
        """A device flag for the caller's existing graph replay decision."""
        if ordering_key is not None and type(ordering_key) is not int:
            raise TypeError("The query ordering key must be a host integer or None.")
        query, reach = query_views(self._group, positions, supports)
        current_domain = domain_view(domain, self._group.device, self._group.dimension)
        device = self._group.device
        with torchWarpStream(device):
            # The frontend records with Torch's graph allocator. As in Core's
            # Verlet check, allocate transient device state through Torch.
            flag_t = wp.to_torch(self.status).clone()
            if query.shape[0] != self.csr.numRows or ordering_key != self._ordering_key:
                return flag_t.bitwise_or_(STALE)
            flag = wp.from_torch(flag_t)
            wp.launch(check_domain, 1, inputs=[current_domain, self._domain, flag], device=device)
            motion = torch.zeros(1, dtype=get_torch_precision(), device=flag_t.device)
            motion_sq = wp.from_torch(motion)
            wp.launch(
                bound_element_motion, len(self._group),
                inputs=[self._group.rest_points, self._group.world_points,
                        self._group.radii, self._group.body_rows,
                        self._group._transforms, self._poses, current_domain, motion_sq, flag],
                device=device,
            )
            if query.shape[0]:
                wp.launch(
                    check_particle_margin, query.shape[0],
                    inputs=[query, reach, wp.from_torch(self.csr.queryPositions, dtype=query.dtype),
                            wp.from_torch(self.csr.querySupports), motion_sq, current_domain, flag],
                    device=device,
                )
        return flag_t
