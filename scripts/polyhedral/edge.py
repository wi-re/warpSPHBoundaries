"""Measure the existing face primitive on a single normalized directed edge."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers

from .face_traces import edge_layer, vec2, vec3


@wp.kernel(enable_backward=False)
def edge_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
              kernel: int, values: wp.array(dtype=vec2)):
    i = wp.tid()
    q = queries[i]
    # Edge along +x in z=0, outward face conormal along -y.
    a = wp.abs(q[2])
    lo = points[0][0] - q[0]
    hi = points[1][0] - q[0]
    layers = kernel_layers(kernel)
    total = vec2(scalar_t(0))
    for layer in range(layers.count):
        total += edge_layer(a, q[1], lo, hi, layers, layer)
    values[i] = eval_C_d(3, kernel) * total
