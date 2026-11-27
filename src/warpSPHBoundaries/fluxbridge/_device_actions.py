"""Device physical-input guards and bounded deterministic scalar reductions."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .wp_func import functions

# Contiguous fixed-order blocks bound both temporary storage and serial work.
SUM_BLOCK = 256


@lru_cache(None)
def kernels(precision):
    real = functions(precision).real

    @wp.kernel(module='unique', enable_backward=False)
    def point_inputs(velocity: wp.array2d(dtype=real), masses: wp.array(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        valid = wp.isfinite(masses[i]) and masses[i] >= real(0.0)
        for j in range(velocity.shape[1]):
            valid = valid and wp.isfinite(velocity[i, j])
        if not valid:
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def affine_inputs(velocity: wp.array2d(dtype=real), masses: wp.array(dtype=real),
                      gradient: wp.array3d(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        valid = wp.isfinite(masses[i]) and masses[i] >= real(0.0)
        for j in range(velocity.shape[1]):
            valid = valid and wp.isfinite(velocity[i, j])
            for k in range(velocity.shape[1]):
                valid = valid and wp.isfinite(gradient[i, j, k])
        if not valid:
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def transpose_inputs(loads: wp.array2d(dtype=real), volumes: wp.array(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        valid = wp.isfinite(volumes[i]) and volumes[i] >= real(0.0)
        for j in range(loads.shape[1]):
            valid = valid and wp.isfinite(loads[i, j])
        if not valid:
            wp.atomic_max(status, 0, 5)

    @wp.kernel(module='unique', enable_backward=False)
    def sum_blocks(source: wp.array(dtype=real), out: wp.array(dtype=real), status: wp.array(dtype=int)):
        block = wp.tid()
        total = real(0.0)
        residual = real(0.0)
        if status[0] == 0:
            for i in range(block * SUM_BLOCK, wp.min((block + 1) * SUM_BLOCK, source.shape[0])):
                value = source[i]
                new = total + value
                if wp.abs(total) >= wp.abs(value):
                    residual = residual + ((total - new) + value)
                else:
                    residual = residual + ((value - new) + total)
                total = new
            out[block] = total + residual
        else:
            out[block] = real(wp.nan)

    return SimpleNamespace(point=point_inputs, affine=affine_inputs,
                           transpose=transpose_inputs, sum=sum_blocks)


class DeviceSum:
    """Retained selected-type hierarchy, including a one-scalar device result.

    Empty inputs still overwrite the result (zero, or NaN for invalid status).
    No floating atomics, readback, precision conversion or per-call allocation.
    """
    def __init__(self, size, precision, device):
        self.kernel = kernels(precision).sum
        self.device = device
        self.levels = []
        real = functions(precision).real
        while True:
            size = max(1, (size + SUM_BLOCK - 1) // SUM_BLOCK)
            self.levels.append(wp.empty(size, dtype=real, device=device))
            if size == 1:
                break
        self.output = self.levels[-1]
        self.array_bytes = sum(a.capacity for a in self.levels)

    def run(self, source, status):
        for out in self.levels:
            wp.launch(self.kernel, out.shape, inputs=[source, out, status], device=self.device)
            source = out


def validate_aliases(batch,inputs):
    """Physical inputs cannot alias storage overwritten by this action."""
    from .device_buffers import array_span
    windows=getattr(batch,'batches',(batch,))
    owners=[batch]
    for window in windows:
        inner=window.batch
        owners.extend((window,inner,inner.neighbors))
    retained=[a for owner in owners for name,a in vars(owner).items()
              if isinstance(a,wp.array) and name not in ('source_queries','source_supports')]
    spans=[array_span(a) for a in retained if a.size]
    for array in inputs:
        lo,hi=array_span(array)
        if array.size and any(lo<end and begin<hi for begin,end in spans):
            raise ValueError('physical inputs must not overlap retained action outputs or workspace')
