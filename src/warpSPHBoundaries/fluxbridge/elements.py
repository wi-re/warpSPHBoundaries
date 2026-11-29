"""World-space elements indexed by the frontend's rigid-body roster."""

from dataclasses import dataclass

import warp as wp
from warpSPHCore.autograd.stream import torchWarpStream
from warpSPHCore.radiusSearch.csr import validateParticleCounts
from warpSPHCore.wp_type_config import index_t, scalar_t

vec2 = wp.types.vector(length=2, dtype=scalar_t)
vec3 = wp.types.vector(length=3, dtype=scalar_t)
mat33 = wp.types.matrix(shape=(3, 3), dtype=scalar_t)
_POINT_COUNTS = {"triangles": 3, "polygons": 2, "discs": 1}


def _view(value, dtype, shape, name, device=None):
    wp.init()
    array = value if isinstance(value, wp.array) else wp.from_torch(value)
    if array.dtype != dtype or array.shape != shape or not array.is_contiguous:
        raise ValueError(f"{name} must be contiguous with shape {shape} and dtype {dtype}.")
    if device is not None and array.device != device:
        raise ValueError(f"{name} must be on {device}.")
    return array


@dataclass(frozen=True, slots=True)
class Discretization:
    """One body's rest elements, expressed relative to its centre of mass.

    Points have shape (elements, points per element, 2). For discs use
    one centre per element and a separate vector of constant radii.
    """

    kind: str
    points: object
    radii: object = None

    def __post_init__(self):
        if self.kind not in _POINT_COUNTS:
            raise ValueError(f"Unknown discretization {self.kind!r}.")
        if len(self.points.shape) != 3:
            raise ValueError("Rest points must have shape (elements, points per element, 2).")
        points = _view(
            self.points, scalar_t,
            (self.points.shape[0], _POINT_COUNTS[self.kind], 2), "Rest points",
        )
        object.__setattr__(self, "points", points.view(vec2).reshape(
            (points.shape[0], _POINT_COUNTS[self.kind])
        ))
        if self.kind == "discs":
            if self.radii is None:
                raise ValueError("Discs require one radius per element.")
            radii = _view(self.radii, scalar_t, (points.shape[0],), "Radii", points.device)
            object.__setattr__(self, "radii", radii)
        elif self.radii is not None:
            raise ValueError("Only discs take radii.")


@dataclass(frozen=True, slots=True)
class ElementGroup:
    """Device arrays for one kind, with each element's owning roster row."""

    kind: str
    rest_points: wp.array
    world_points: wp.array
    body_rows: wp.array
    radii: wp.array
    _transforms: wp.array

    @property
    def device(self):
        return self.world_points.device

    def __len__(self):
        return self.body_rows.shape[0]


@wp.func
def place_point(transform: mat33, point: vec2, weight: scalar_t) -> vec2:
    transformed = transform * vec3(point[0], point[1], weight)
    return vec2(transformed[0], transformed[1])


@wp.kernel(enable_backward=False)
def _place_elements(
    rest: wp.array2d(dtype=vec2),
    body_rows: wp.array(dtype=index_t),
    transforms: wp.array(dtype=mat33),
    world: wp.array2d(dtype=vec2),
):
    element = wp.tid()
    transform = transforms[body_rows[element]]
    for point in range(rest.shape[1]):
        world[element, point] = place_point(transform, rest[element, point], scalar_t(1))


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
        self._transforms = wp.empty(len(bodies), dtype=mat33, device=self.device)
        self._groups = {}
        self._placed = False
        with torchWarpStream(self.device):
            for kind, entries in grouped.items():
                count = sum(descriptor.points.shape[0] for _, descriptor in entries)
                validateParticleCounts(0, count)
                rest = wp.empty((count, _POINT_COUNTS[kind]), dtype=vec2, device=self.device)
                rows = wp.empty(count, dtype=index_t, device=self.device)
                radii = wp.empty(count if kind == "discs" else 0, dtype=scalar_t, device=self.device)
                start = 0
                for row, descriptor in entries:
                    size = descriptor.points.shape[0]
                    wp.copy(rest, descriptor.points, dest_offset=start * rest.shape[1])
                    rows[start:start + size].fill_(index_t(row))
                    if kind == "discs":
                        wp.copy(radii, descriptor.radii, dest_offset=start)
                    start += size
                self._groups[kind] = ElementGroup(
                    kind, rest, wp.empty_like(rest), rows, radii, self._transforms,
                )

    def update(self, transforms):
        """Place all groups using the frontend's contiguous (bodies, 3, 3) transforms."""
        matrices = _view(
            transforms, scalar_t, (self._transforms.shape[0], 3, 3),
            "Body transforms", self.device,
        )
        with torchWarpStream(self.device):
            wp.copy(self._transforms, matrices.view(mat33).flatten())
            for group in self._groups.values():
                wp.launch(
                    _place_elements, len(group),
                    inputs=[group.rest_points, group.body_rows, self._transforms],
                    outputs=[group.world_points], device=self.device,
                )
        self._placed = True

    def __getitem__(self, kind):
        if not self._placed:
            raise RuntimeError("Place the element groups before reading them.")
        return self._groups[kind]

    def __iter__(self):
        return iter(self._groups)
