"""Owned typed disc centers, radii and conservative search bounds."""
from functools import lru_cache

import warp as wp

from ._device_lifetime import advance
from .device_buffers import require_array
from .wp_func import functions


@lru_cache(None)
def prepare_kernel(precision):
    api = functions(precision)
    real, vec = api.real, api.vec
    epsilon = 2.0**(-23 if precision == 'float32' else -52)
    minimum_step = 2.0**(-149 if precision == 'float32' else -1074)

    @wp.kernel(module='unique', enable_backward=False)
    def prepare(source_centers: wp.array2d(dtype=real), source_radii: wp.array(dtype=real),
                centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                lower: wp.array(dtype=vec), upper: wp.array(dtype=vec), status: wp.array(dtype=int)):
        e = wp.tid()
        center = vec(source_centers[e, 0], source_centers[e, 1], real(0))
        radius = source_radii[e]
        valid = wp.isfinite(radius) and radius > real(0)
        lo = vec(real(0))
        hi = vec(real(0))
        for axis in range(2):
            left = center[axis] - radius
            right = center[axis] + radius
            valid = valid and wp.isfinite(center[axis]) and wp.isfinite(left) and wp.isfinite(right)
            # The rounded sum can move either bound inward. Expand each
            # by at least one representable step before mapping to cells.
            outer_left = left - wp.max(wp.abs(left)*real(epsilon), real(minimum_step))
            outer_right = right + wp.max(wp.abs(right)*real(epsilon), real(minimum_step))
            lo[axis] = outer_left if wp.isfinite(outer_left) else left
            hi[axis] = outer_right if wp.isfinite(outer_right) else right
        if not valid:
            wp.atomic_max(status, 0, 4)
            lo = vec(real(0))
            hi = lo
        centers[e] = center
        radii[e] = radius
        lower[e] = lo
        upper[e] = hi

    return prepare


def initialize(geometry, centers, radii):
    if (not isinstance(centers, wp.array) or centers.ndim != 2 or centers.shape[1] != 2
            or centers.dtype not in (wp.float32, wp.float64)):
        raise ValueError('disc centers require a scalar float32/float64 Warp array of shape (E,2)')
    count = centers.shape[0]
    if count >= 2**31 - 1:
        raise OverflowError('disc geometry exceeds int32 indexing')
    require_array(centers, (count, 2), centers.dtype, centers.device, 'disc centers')
    require_array(radii, (count,), centers.dtype, centers.device, 'disc radii')
    precision = 'float32' if centers.dtype == wp.float32 else 'float64'
    api = functions(precision)
    kw = dict(device=centers.device)
    geometry.device_resident = True
    geometry.device = centers.device
    geometry.precision = precision
    geometry.dimension = 2
    geometry.measure = 'volume'
    geometry.element_count = count
    geometry.is_discs = True
    geometry.boundary_sides = None
    geometry.periodic_seams = None
    geometry.revision = object()
    geometry.centers = wp.empty(count, dtype=api.vec, **kw)
    geometry.radii = wp.empty(count, dtype=api.real, **kw)
    geometry.lower = wp.empty_like(geometry.centers)
    geometry.upper = wp.empty_like(geometry.centers)
    geometry.status = wp.zeros(1, dtype=wp.int32, **kw)
    geometry.generation = wp.zeros(1, dtype=wp.int64, **kw)
    update(geometry, centers, radii)
    geometry.array_bytes = sum(array.capacity for array in (
        geometry.centers, geometry.radii, geometry.lower, geometry.upper,
        geometry.status, geometry.generation))


def update(geometry, centers, radii):
    count = geometry.element_count
    real, device = geometry.radii.dtype, geometry.device
    require_array(centers, (count, 2), real, device, 'disc centers')
    require_array(radii, (count,), real, device, 'disc radii')
    wp.launch(advance, 1, inputs=[geometry.generation], device=device)
    geometry.status.zero_()
    if count:
        wp.launch(prepare_kernel(geometry.precision), count, inputs=[
            centers, radii, geometry.centers, geometry.radii, geometry.lower,
            geometry.upper, geometry.status], device=device)
