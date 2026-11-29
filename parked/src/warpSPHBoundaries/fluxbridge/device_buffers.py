"""Internal typed buffer contracts; no numerical host preparation.

The dense layout below implements the existing explicit, bounded triangle
candidate lifetime. It is not a spatial search or a sparse-search fallback.
"""
import operator

import warp as wp


def require_array(value, shape, dtype, device, name, *, contiguous=True):
    """Check metadata before allocation, mutation or launching any work."""
    if (not isinstance(value, wp.array) or value.shape != shape or
            not wp.types.types_equal(value.dtype,dtype) or value.device != device or (contiguous and not value.is_contiguous)):
        layout='contiguous ' if contiguous else ''
        raise ValueError(f"{name} must be a {layout}Warp {dtype} array of shape {shape} on {device}")


def array_span(array):
    """Conservative address span from metadata, including noncontiguous views."""
    size=wp.types.type_size_in_bytes(array.dtype)
    if not array.size:return (0,0)
    return (array.ptr+sum(min(0,(n-1)*s) for n,s in zip(array.shape,array.strides)),
            array.ptr+size+sum(max(0,(n-1)*s) for n,s in zip(array.shape,array.strides)))


def dense_capacity(query_count, element_count, capacity):
    try:
        capacity = operator.index(capacity)
    except TypeError:
        raise ValueError("pair_capacity must be a nonnegative integer") from None
    if capacity < 0:
        raise ValueError("pair_capacity must be a nonnegative integer")
    required = query_count * element_count
    if required > 2**31 - 1:
        raise OverflowError("complete triangle candidates exceed int32 indexing")
    if required > capacity:
        raise OverflowError(f"complete triangle candidates need {required} pairs; capacity is {capacity}")
    return required


@wp.kernel(enable_backward=False)
def dense_pairs(elements: int, queries: wp.array(dtype=int), owners: wp.array(dtype=int)):
    row = wp.tid()
    queries[row] = row // elements
    owners[row] = row % elements


@wp.kernel(enable_backward=False)
def dense_offsets(elements: int, offsets: wp.array(dtype=int)):
    i = wp.tid()
    offsets[i] = i * elements


@wp.kernel(enable_backward=False)
def dense_reverse(query_count: int, element_count: int, reverse: wp.array(dtype=int)):
    row = wp.tid()
    # Stable element-major order, with ascending query rows within each element.
    reverse[row] = (row % query_count) * element_count + row // query_count


def reject_output_overlap(out,owners,inputs=()):
    """Reject output aliases using addresses and layout metadata only."""
    arrays=list(inputs)
    for owner in owners:
        if owner is not None:
            names=owner._cls.vars if hasattr(owner,'_cls') else vars(owner)
            arrays.extend(getattr(owner,name) for name in names if isinstance(getattr(owner,name),wp.array))
    lo,hi=array_span(out)
    if out.size and any(lo<end and begin<hi for begin,end in map(array_span,arrays)):
        raise ValueError('output must not overlap inputs or retained field state')
