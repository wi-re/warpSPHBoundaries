"""Assemble the two face traces on an oriented tetrahedron for slice diagnostics."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .face_traces import face_traces, vec3

vec4 = wp.types.vector(length=4, dtype=scalar_t)


@wp.kernel(enable_backward=False)
def tetrahedron_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
                     kernel: int, values: wp.array(dtype=vec4)):
    i = wp.tid()
    q = queries[i]
    orientation = wp.sign(wp.dot(points[3]-points[0],
                                  wp.cross(points[1]-points[0], points[2]-points[0])))
    gradient = vec3(scalar_t(0))
    laplacian = scalar_t(0)
    for opposite in range(4):
        # Cyclic remaining vertices alternate winding in a 3-simplex.
        a = points[(opposite+1)%4]
        b = points[(opposite+2)%4]
        c = points[(opposite+3)%4]
        normal = wp.normalize(wp.cross(b-a,c-a))*orientation
        if opposite%2 == 1:
            normal = -normal
        traces = face_traces(a,b,c,q,kernel)
        gradient -= normal*traces[0]
        laplacian -= wp.dot(a-q,normal)*traces[1]
    values[i] = vec4(gradient[0],gradient[1],gradient[2],laplacian)
