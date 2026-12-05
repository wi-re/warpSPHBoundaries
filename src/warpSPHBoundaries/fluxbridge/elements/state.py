"""World-space elements indexed by the frontend's rigid-body roster."""

import torch
import warp as wp
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.radiusSearch.csr import validateParticleCounts
from warpSPHCore.wp_type_config import index_t, scalar_t

from ..types.elements import Discretization, ElementGroup, _ELEMENT_LAYOUTS
from ..types.views import array_view
from .wp_placement import _place_elements


class ElementGroups:
    """Fixed roster and topology, with an explicit update from live transforms."""

    def __init__(self, bodies, *, device):
        if scalar_t not in (wp.float32, wp.float64):
            raise NotImplementedError("Element groups require Core to run in FP32 or FP64.")
        self.device = wp.get_device(device)
        grouped = {}
        for row, body in enumerate(bodies):
            descriptor = body.discretization
            if descriptor is None:
                continue
            if not isinstance(descriptor, Discretization):
                raise TypeError("The body discretization must be a Discretization or None.")
            if descriptor.points.device != self.device:
                raise ValueError("All discretizations must be on the element groups' device.")
            if descriptor.points.shape[0]:
                grouped.setdefault(descriptor.kind, []).append((row, descriptor))

        validateParticleCounts(len(bodies), 0)
        self._groups = {}
        self._placed = False
        dimensions = {_ELEMENT_LAYOUTS[kind][1] for kind in grouped}
        if len(dimensions) > 1:
            raise ValueError("All element groups must share the ambient dimension.")
        if not dimensions:
            return

        self._dimension = dimensions.pop()
        transform_size = self._dimension + 1
        transform_type = wp.types.matrix(shape=(transform_size, transform_size), dtype=scalar_t)
        with torchWarpStream(self.device):
            self._transforms = wp.empty(len(bodies), dtype=transform_type, device=self.device)
            for kind, entries in grouped.items():
                count = sum(descriptor.points.shape[0] for _, descriptor in entries)
                validateParticleCounts(0, count)
                point_count = _ELEMENT_LAYOUTS[kind][0]
                point_type = entries[0][1].points.dtype
                rest = wp.empty((count, point_count), dtype=point_type, device=self.device)
                rows = wp.empty(count, dtype=index_t, device=self.device)
                radii = wp.empty(count if kind == "discs" else 0, dtype=scalar_t, device=self.device)
                has_exposure = any(descriptor.exposed_edges is not None for _, descriptor in entries)
                exposed_edges = wp.zeros(count if has_exposure else 0, dtype=wp.uint8, device=self.device)
                start = 0
                counts = [0] * len(bodies)
                for row, descriptor in entries:
                    size = descriptor.points.shape[0]
                    wp.copy(rest, descriptor.points, dest_offset=start * rest.shape[1])
                    rows[start:start + size].fill_(index_t(row))
                    if kind == "discs":
                        wp.copy(radii, descriptor.radii, dest_offset=start)
                    if descriptor.exposed_edges is not None:
                        wp.copy(exposed_edges, descriptor.exposed_edges, dest_offset=start)
                    counts[row] = size
                    start += size
                offsets = [0]
                for size in counts:
                    offsets.append(offsets[-1] + size)
                # The Core segmented reduction takes an index permutation.
                # Element loads already follow body order, so this is the identity.
                indices = torch.arange(count, dtype=torch.int64, device=wp.device_to_torch(self.device))
                self._groups[kind] = ElementGroup(
                    kind, rest, wp.empty_like(rest), rows, radii,
                    wp.array(offsets, dtype=wp.int64, device=self.device), wp.from_torch(indices),
                    self._transforms, exposed_edges,
                )

    def update(self, transforms):
        """Place all groups using the frontend's contiguous homogeneous transforms."""
        if not self._groups:
            self._placed = True
            return
        transform_size = self._dimension + 1
        matrices = array_view(
            transforms, scalar_t, (self._transforms.shape[0], transform_size, transform_size),
            "Body transforms", self.device,
        )
        with torchWarpStream(self.device):
            wp.copy(self._transforms, matrices.view(self._transforms.dtype).flatten())
            for group in self._groups.values():
                wp.launch(
                    _place_elements, len(group),
                    inputs=[group.rest_points, group.body_rows, self._transforms, self._dimension],
                    outputs=[group.world_points], device=self.device,
                )
        self._placed = True

    def __getitem__(self, kind):
        if not self._placed:
            raise RuntimeError("Place the element groups before reading them.")
        return self._groups[kind]

    def __iter__(self):
        return iter(self._groups)
