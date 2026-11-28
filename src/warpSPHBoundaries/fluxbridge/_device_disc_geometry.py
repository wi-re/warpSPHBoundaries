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


def initialize(geometry, centers, radii, solid):
    if (not isinstance(centers, wp.array) or centers.ndim != 2 or centers.shape[1] != 2
            or centers.dtype not in (wp.float32, wp.float64)):
        raise ValueError('disc centers require a scalar float32/float64 Warp array of shape (E,2)')
    count = centers.shape[0]
    if solid not in ('inside','outside'):
        raise ValueError("disc solid must be 'inside' or 'outside'")
    if solid == 'outside' and count != 1:
        raise ValueError('an occupied exterior requires exactly one circular cavity')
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
    geometry.solid = solid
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


def cavity_index(frames):
    exterior = [i for i,(geometry,_,_) in enumerate(frames) if getattr(geometry,'solid','inside')=='outside']
    if not exterior:
        return None
    if len(exterior)!=1 or not getattr(frames[exterior[0]][0],'is_discs',False):
        raise NotImplementedError('framed solid groups can contain one circular cavity')
    return exterior[0]


@lru_cache(None)
def cavity_guards(precision):
    from ._disc_circle import circle_functions
    from types import SimpleNamespace
    api = functions(precision)
    real,vec = api.real,api.vec
    contains = circle_functions(precision).contains_support

    @wp.func
    def relative(x:vec,origin:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                 cavity:vec,cavity_origin:wp.array(dtype=real),cavity_rotation:wp.array2d(dtype=real)):
        value = vec(real(0.))
        for j in range(2):
            value[j] = (origin[j]-cavity_origin[j])+(rotation[j,0]*x[0]+rotation[j,1]*x[1])
            value[j] -= cavity_rotation[j,0]*cavity[0]+cavity_rotation[j,1]*cavity[1]
        return value

    @wp.kernel(enable_backward=False)
    def period_flags(periodic:wp.array(dtype=bool),status:wp.array(dtype=int)):
        if periodic[0] or periodic[1]:
            wp.atomic_max(status,0,10)

    @wp.kernel(module='unique',enable_backward=False)
    def vertices(elements:wp.array3d(dtype=real),origin:wp.array(dtype=real),rotation:wp.array2d(dtype=real),
                 cavity:wp.array(dtype=vec),radii:wp.array(dtype=real),cavity_origin:wp.array(dtype=real),
                 cavity_rotation:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        e,i = wp.tid()
        point = vec(elements[e,i,0],elements[e,i,1],real(0.))
        local = relative(point,origin,rotation,cavity[0],cavity_origin,cavity_rotation)
        if not wp.isfinite(local) or not contains(local,vec(real(0.)),radii[0],real(0.)):
            wp.atomic_max(status,0,11)

    @wp.kernel(module='unique',enable_backward=False)
    def discs(centres:wp.array(dtype=vec),radii:wp.array(dtype=real),origin:wp.array(dtype=real),
              rotation:wp.array2d(dtype=real),cavity:wp.array(dtype=vec),cavity_radii:wp.array(dtype=real),
              cavity_origin:wp.array(dtype=real),cavity_rotation:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        e = wp.tid()
        local = relative(centres[e],origin,rotation,cavity[0],cavity_origin,cavity_rotation)
        if not wp.isfinite(local) or not contains(local,vec(real(0.)),cavity_radii[0],radii[e]):
            wp.atomic_max(status,0,11)

    return SimpleNamespace(vertices=vertices,discs=discs,period_flags=period_flags)


def validate_cavity_frames(frames,cavity,status,periodic=None):
    """Admit independently integrated solids only while contained by the cavity."""
    outer,outer_centre,outer_rotation = frames[cavity]
    guards = cavity_guards(outer.precision)
    if periodic is not None:
        wp.launch(guards.period_flags,1,[periodic,status],device=outer.device)
    shell = [outer.centers,outer.radii,outer_centre,outer_rotation,status]
    for i,(geometry,centre,rotation) in enumerate(frames):
        if i==cavity or not geometry.element_count:
            continue
        # A circle is convex. Checking all authored vertices contains every
        # point of an interior polygon or triangle, without sampling edges.
        if getattr(geometry,'is_discs',False):
            wp.launch(guards.discs,geometry.element_count,[geometry.centers,geometry.radii,centre,rotation,*shell],device=outer.device)
        else:
            wp.launch(guards.vertices,geometry.elements.shape[:2],[geometry.elements,centre,rotation,*shell],device=outer.device)
