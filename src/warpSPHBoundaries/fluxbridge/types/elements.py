"""Authored elements and their grouped world-space arrays."""

from dataclasses import dataclass

import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .views import array_view

# Vertices per element and ambient dimension for each supported discretization.
_ELEMENT_LAYOUTS = {"intervals": (2, 1), "triangles": (3, 2), "polygons": (2, 2), "discs": (1, 2)}


@dataclass(frozen=True, slots=True)
class Discretization:
    """One body's rest elements, expressed relative to its centre of mass.

    Points have shape (elements, points per element, dimension). For intervals
    the first endpoint faces the gas and the second bounds the solid depth.
    For discs use
    one centre per element and a separate vector of signed radii. A
    negative radius describes a circular cavity in a nonperiodic domain.
    For triangle surface contact, exposed_edges holds one uint8 bitmask per
    element for the exposed sides AB, BC and CA, in bits 0, 1 and 2.
    """

    kind: str
    points: object
    radii: object = None
    exposed_edges: object = None

    def __post_init__(self):
        if self.kind not in _ELEMENT_LAYOUTS:
            raise ValueError(f"Unknown discretization {self.kind!r}.")
        point_count, dimension = _ELEMENT_LAYOUTS[self.kind]
        if len(self.points.shape) != 3:
            raise ValueError("Rest points must have shape (elements, points per element, dimension).")
        points = array_view(
            self.points, scalar_t,
            (self.points.shape[0], point_count, dimension), "Rest points",
        )
        point_type = wp.types.vector(length=dimension, dtype=scalar_t)
        object.__setattr__(self, "points", points.view(point_type).reshape((points.shape[0], point_count)))
        if self.kind == "discs":
            if self.radii is None:
                raise ValueError("Discs require one radius per element.")
            radii = array_view(self.radii, scalar_t, (points.shape[0],), "Radii", points.device)
            object.__setattr__(self, "radii", radii)
        elif self.radii is not None:
            raise ValueError("Only discs take radii.")
        if self.exposed_edges is not None:
            if self.kind != "triangles":
                raise ValueError("Only filled triangles take exposed-edge flags.")
            object.__setattr__(self, "exposed_edges", array_view(
                self.exposed_edges, wp.uint8, (points.shape[0],), "Exposed edges", points.device,
            ))


@dataclass(frozen=True, slots=True)
class ElementGroup:
    """Device arrays for one kind, with each element's owning roster row.

    A body's elements are contiguous, in roster order. `body_offsets`
    bounds those runs, with empty runs for sampled bodies and other kinds.
    `element_indices` is the identity order used by Core's segmented
    reduction of element loads.
    """

    kind: str
    rest_points: wp.array
    world_points: wp.array
    body_rows: wp.array
    radii: wp.array
    body_offsets: wp.array
    element_indices: wp.array
    _transforms: wp.array
    exposed_edges: wp.array

    @property
    def device(self):
        return self.world_points.device

    @property
    def dimension(self):
        return self.world_points.dtype._shape_[0]

    def __len__(self):
        return self.body_rows.shape[0]
