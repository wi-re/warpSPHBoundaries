"""Assemble compact face moments and tangent-cone occupancy on tetrahedra."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .contact import triangle_contact
from .face_traces import add_occupied_fraction, face_moments, moment_values, vec3


@wp.func
def convex_vertex_fraction(u: vec3, v: vec3, w: vec3) -> scalar_t:
    lu,lv,lw = wp.length(u),wp.length(v),wp.length(w)
    numerator = wp.abs(wp.dot(u,wp.cross(v,w)))
    denominator = lu*lv*lw + wp.dot(u,v)*lw + wp.dot(v,w)*lu + wp.dot(w,u)*lv
    return wp.atan2(numerator,denominator)/(scalar_t(2)*scalar_t(wp.pi))


@wp.kernel(enable_backward=False)
def tetrahedron_grid(points: wp.array(dtype=vec3), cells: wp.array(dtype=wp.vec4i),
                     queries: wp.array(dtype=vec3), kernel: int,
                     values: wp.array(dtype=moment_values)):
    i = wp.tid()
    q = queries[i]
    zero = scalar_t(0)
    half = scalar_t(0.5)
    total = moment_values(zero)
    for cell in range(cells.shape[0]):
        ids = cells[cell]
        p0,p1,p2,p3 = points[ids[0]],points[ids[1]],points[ids[2]],points[ids[3]]
        reversed_cell = wp.dot(p3-p0,wp.cross(p1-p0,p2-p0)) < zero
        inside = bool(True)
        boundary_faces = int(0)
        opposite_vertex = int(0)
        n0,n1 = vec3(zero),vec3(zero)
        for opposite in range(4):
            # Cyclic remaining vertices alternate winding in a 3-simplex.
            x,y,z = ids[(opposite+1)%4],ids[(opposite+2)%4],ids[(opposite+3)%4]
            # Shared faces have one numerical chart. Reverse the moment for
            # inward winding and use the outward height for the cone test.
            outward_sign = scalar_t(1)
            if (opposite%2 == 1) != reversed_cell:
                outward_sign = -outward_sign
            if x > y:
                x,y = y,x
                outward_sign = -outward_sign
            if y > z:
                y,z = z,y
                outward_sign = -outward_sign
            if x > y:
                x,y = y,x
                outward_sign = -outward_sign
            a = points[x]
            b = points[y]
            c = points[z]
            contact = triangle_contact(a,b,c,q,wp.vec3i(x,y,z))
            outward_height = outward_sign*contact.height
            if outward_height < zero:
                inside = False
            elif outward_height == zero:
                boundary_faces += 1
                n0 = n1
                n1 = outward_sign*contact.normal
            else:
                opposite_vertex = opposite
            total += outward_sign*face_moments(a,b,c,q,kernel,True,contact)
        if inside:
            fraction = scalar_t(1)
            if boundary_faces == 1:
                fraction = half
            elif boundary_faces == 2:
                exterior_turn = wp.atan2(wp.length(wp.cross(n0,n1)),wp.dot(n0,n1))
                fraction = half-exterior_turn/(scalar_t(2)*scalar_t(wp.pi))
            elif boundary_faces == 3:
                u = points[ids[(opposite_vertex+1)%4]]-q
                v = points[ids[(opposite_vertex+2)%4]]-q
                w = points[ids[(opposite_vertex+3)%4]]-q
                fraction = convex_vertex_fraction(u,v,w)
            total = add_occupied_fraction(total,fraction)
    values[i] = total
