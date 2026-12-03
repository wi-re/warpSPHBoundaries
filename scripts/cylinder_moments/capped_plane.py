"""Moving-pressure surface moments on a plane parallel to the solid cylinder axis."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from polyhedral.edge import edge_moments
from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers


@wp.func
def parallel_plane_gradient(radius: scalar_t, center_normal: scalar_t, center_tangent: scalar_t,
                            lower: scalar_t, upper: scalar_t, height: scalar_t,
                            component: int, kernel: int):
    """Integral of y_j K1 on the plane n·y=height; j indexes (normal,tangent,axis)."""
    offset = wp.abs(height-center_normal)
    if radius <= offset or upper <= lower or wp.abs(height) >= scalar_t(1):
        return scalar_t(0)
    half_width = wp.sqrt((radius-offset)*(radius+offset))
    left, right = center_tangent-half_width, center_tangent+half_width
    h2 = height*height
    integral = scalar_t(0)
    if component == 0:
        if height == scalar_t(0):
            return scalar_t(0)
        layers = kernel_layers(kernel)
        for i in range(layers.count):
            integral += (edge_moments(height,-left,lower,upper,layers,i,False)[1]
                         + edge_moments(height,right,lower,upper,layers,i,False)[1]
                         + edge_moments(height,-lower,left,right,layers,i,False)[1]
                         + edge_moments(height,upper,left,right,layers,i,False)[1])
        integral *= height
    elif component == 1:
        integral = (kernel_interval(h2+left*left,lower,upper,kernel)
                    - kernel_interval(h2+right*right,lower,upper,kernel))
    else:
        integral = (kernel_interval(h2+lower*lower,left,right,kernel)
                    - kernel_interval(h2+upper*upper,left,right,kernel))
    return eval_C_d(3,kernel)*integral
