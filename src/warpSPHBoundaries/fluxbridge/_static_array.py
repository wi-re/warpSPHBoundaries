"""Upload exact compiler tables without NumPy-backed Warp sequence loading.

Not a physical-input loader. Callers supply only symbolic coefficients or exact
integer schedules, never geometry/query/field/material data. Casting constants
to the selected ordinary scalar type is compilation, not precision conversion
of resident inputs. The short-lived CPU staging allocation is explicit.
"""
import warp as wp


def static_array(data, *, dtype, device):
    def layout(values):
        if not isinstance(values, (tuple, list)):
            if type(values) not in (int, float, bool):
                raise TypeError('static tables require Python scalar constants')
            return (), [values]
        shape = None
        flat = []
        for value in values:
            child, items = layout(value)
            if shape is not None and child != shape:
                raise ValueError('static table must be rectangular')
            shape = child
            flat.extend(items)
        return (len(values),) + (shape or ()), flat
    shape, values = layout(data)
    target = wp.get_device(device)
    host = wp.empty(shape, dtype=dtype, device='cpu')
    if values:
        packed = (host.dtype._type_ * len(values)).from_address(host.ptr)
        for i, value in enumerate(values):
            packed[i] = value
    if target.is_cpu:
        return host
    result = wp.empty(shape, dtype=dtype, device=target)
    wp.copy(result, host)
    # wp.copy is stream ordered; Warp's host allocation destructor observes
    # the same source-lifetime rules as its ordinary array(data) uploader.
    return result
