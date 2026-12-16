"""Unit-support face traces and volume flux shares for the internal 3D diagnostics."""
import warp as wp
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers

from .contact import TriangleContact, occupied_mesh_fraction, triangle_contact
from .edge import edge_moments, edge_values, vec2, vec3

mat33 = wp.types.matrix(shape=(3, 3), dtype=scalar_t)
moment_values = wp.types.vector(length=27, dtype=scalar_t)


@wp.func
def face_moments(p0: vec3, p1: vec3, p2: vec3, q: vec3, kernel: int,
                 inventory: bool, contact: TriangleContact) -> moment_values:
    normal = contact.normal
    a = contact.height
    result = moment_values(scalar_t(0))
    if contact.distance2 >= scalar_t(1):
        return result
    layers = kernel_layers(kernel)
    traces = edge_values(scalar_t(0))
    w_first = vec3(scalar_t(0))
    k1_first = vec3(scalar_t(0))
    k1_second_edge = mat33(scalar_t(0))
    p = p0
    for side in range(3):
        end = p1
        if side == 1:
            end = p2
        elif side == 2:
            end = p0
        tangent = wp.normalize(end-p)
        conormal = wp.cross(tangent, normal)
        w = wp.dot(p-q, conormal)
        lo = wp.dot(p-q, tangent)
        hi = wp.dot(end-q, tangent)
        edge = edge_values(scalar_t(0))
        for layer in range(layers.count):
            edge += edge_moments(a,w,lo,hi,layers,layer,inventory)
        traces += edge
        if inventory:
            w_first += conormal*edge[4]
            k1_first -= conormal*edge[2]
            k1_second_edge -= wp.outer(conormal,tangent*edge[3]+(w*edge[2])*conormal)
        p = end

    if not inventory:
        result[0] = traces[0]
        result[1] = traces[1]
        return eval_C_d(3,kernel)*result

    normal_offset = a*normal
    identity = wp.identity(n=3,dtype=scalar_t)
    w_first += normal_offset*traces[0]
    k1_second = ((identity-wp.outer(normal,normal))*traces[0]
                 + (k1_second_edge+wp.transpose(k1_second_edge))*scalar_t(0.5)
                 + wp.outer(k1_first,normal_offset) + wp.outer(normal_offset,k1_first)
                 + wp.outer(normal_offset,normal_offset)*traces[1])
    k1_first += normal_offset*traces[1]

    mass = traces[6]
    gradient = -normal*traces[0]
    value_first = normal*traces[5]
    affine = identity*mass-wp.outer(normal,w_first)
    l0 = -a*traces[1]
    l1 = -a*k1_first+gradient
    l2 = -a*k1_second-wp.outer(normal,w_first)-wp.outer(w_first,normal)+identity*(scalar_t(2)*mass)
    result[0] = mass
    for j in range(3):
        result[1+j] = gradient[j]
        result[4+j] = value_first[j]
        result[17+j] = l1[j]
        for k in range(3):
            result[7+3*j+k] = affine[j,k]
    result[16] = l0
    result[20] = l2[0,0]
    result[21] = l2[0,1]
    result[22] = l2[0,2]
    result[23] = l2[1,1]
    result[24] = l2[1,2]
    result[25] = l2[2,2]
    result[26] = wp.trace(l2)
    return eval_C_d(3,kernel)*result


@wp.func
def add_occupied_fraction(values: moment_values, fraction: scalar_t) -> moment_values:
    # The kernel integrates to one. The occupancy correction also enters
    # C through I*lambda and L2 through 2*I*lambda.
    values[0] += fraction
    values[7] += fraction
    values[11] += fraction
    values[15] += fraction
    values[20] += scalar_t(2)*fraction
    values[23] += scalar_t(2)*fraction
    values[25] += scalar_t(2)*fraction
    values[26] += scalar_t(6)*fraction
    return values


@wp.kernel(enable_backward=False)
def face_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
              kernel: int, values: wp.array(dtype=vec2)):
    i = wp.tid()
    a,b,c,q = points[0],points[1],points[2],queries[i]
    contact = triangle_contact(a,b,c,q,wp.vec3i(0,1,2))
    traces = face_moments(a,b,c,q,kernel,False,contact)
    values[i] = vec2(traces[0],traces[1])


@wp.kernel(enable_backward=False, module="unique")
def compact_face_grid(points: wp.array(dtype=vec3), queries: wp.array(dtype=vec3),
                      kernel: int, values: wp.array(dtype=moment_values)):
    i = wp.tid()
    a,b,c,q = points[0],points[1],points[2],queries[i]
    contact = triangle_contact(a,b,c,q,wp.vec3i(0,1,2))
    values[i] = face_moments(a,b,c,q,kernel,True,contact)


@wp.kernel(enable_backward=False, module="unique")
def oriented_faces_grid(points: wp.array(dtype=vec3), faces: wp.array(dtype=wp.vec3i),
                        queries: wp.array(dtype=vec3), kernel: int,
                        values: wp.array(dtype=moment_values)):
    i = wp.tid()
    q = queries[i]
    total = moment_values(scalar_t(0))
    closest = TriangleContact()
    closest.distance2 = scalar_t(wp.inf)
    for j in range(faces.shape[0]):
        face = faces[j]
        a,b,c = points[face[0]],points[face[1]],points[face[2]]
        contact = triangle_contact(a,b,c,q,face)
        if contact.distance2 <= scalar_t(1):
            total += face_moments(a,b,c,q,kernel,True,contact)
            if contact.distance2 < closest.distance2:
                closest = contact
    if closest.distance2 <= scalar_t(1):
        total = add_occupied_fraction(total,occupied_mesh_fraction(points,faces,closest))
    values[i] = total
