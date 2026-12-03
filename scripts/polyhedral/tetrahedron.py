"""Assemble the ordinary unit-support moment matrix over four faces per tetrahedron."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .face_traces import face_moments, moment_values, vec3


@wp.kernel(enable_backward=False)
def tetrahedron_grid(points: wp.array(dtype=vec3), cells: wp.array(dtype=wp.vec4i),
                     queries: wp.array(dtype=vec3), kernel: int,
                     values: wp.array(dtype=moment_values)):
    i = wp.tid()
    total = moment_values(scalar_t(0))
    for cell in range(cells.shape[0]):
        ids = cells[cell]
        p0,p1,p2,p3 = points[ids[0]],points[ids[1]],points[ids[2]],points[ids[3]]
        reversed_cell = wp.dot(p3-p0,wp.cross(p1-p0,p2-p0)) < scalar_t(0)
        for opposite in range(4):
            # Cyclic remaining vertices alternate winding in a 3-simplex.
            a = points[ids[(opposite+1)%4]]
            b = points[ids[(opposite+2)%4]]
            c = points[ids[(opposite+3)%4]]
            if (opposite%2 == 1) != reversed_cell:
                total += face_moments(a,c,b,queries[i],kernel,True)
            else:
                total += face_moments(a,b,c,queries[i],kernel,True)
    values[i] = total
