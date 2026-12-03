"""Support-local closest features and solid angles for oriented 3D diagnostics."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from .edge import vec3


@wp.struct
class TriangleContact:
    normal: vec3
    height: scalar_t
    delta: vec3
    distance2: scalar_t
    feature: wp.vec2i


@wp.func
def same_point(p: vec3, q: vec3) -> bool:
    return p[0] == q[0] and p[1] == q[1] and p[2] == q[2]


@wp.func
def before_point(p: vec3, q: vec3) -> bool:
    return p[0] < q[0] or (p[0] == q[0] and
                           (p[1] < q[1] or (p[1] == q[1] and p[2] < q[2])))


@wp.func
def triangle_contact(p: vec3, b: vec3, c: vec3, q: vec3, ids: wp.vec3i) -> TriangleContact:
    u = p-q
    v = b-q
    w = c-q
    normal = wp.cross(b-p,c-p)
    height_numerator = wp.dot(u,normal)
    zero = scalar_t(0)
    one = scalar_t(1)
    if same_point(b,q) or same_point(c,q):
        height_numerator = zero
    contact = TriangleContact()
    length = wp.length(normal)
    contact.normal = normal / length
    contact.height = height_numerator / length
    contact.delta = contact.normal * contact.height
    contact.distance2 = contact.height * contact.height
    contact.feature = wp.vec2i(-1,-1)
    if contact.distance2 > one:
        return contact

    side0 = wp.dot(wp.cross(u,v),normal)
    side1 = wp.dot(wp.cross(v,w),normal)
    side2 = wp.dot(wp.cross(w,u),normal)
    if wp.min(side0,wp.min(side1,side2)) > zero:
        return contact

    # A feature ID avoids rounding-dependent equality of distances from
    # two faces that share the closest point. Use a common endpoint order.
    contact.distance2 = scalar_t(wp.inf)
    for j in range(3):
        k = (j+1)%3
        lo = ids[j]
        hi = ids[k]
        start = u
        end = v
        if j == 1:
            start,end = v,w
        elif j == 2:
            start,end = w,u
        if before_point(end,start):
            lo,hi = hi,lo
            start,end = end,start
        edge = end-start
        t = wp.clamp(-wp.dot(start,edge)/wp.dot(edge,edge),zero,one)
        delta = start+edge*t
        feature = wp.vec2i(lo,hi)
        if t == zero:
            delta = start
            feature[1] = -1
        elif t == one:
            delta = end
            feature = wp.vec2i(hi,-1)
        distance2 = wp.dot(delta,delta)
        if distance2 < contact.distance2:
            contact.distance2 = distance2
            contact.delta = delta
            contact.feature = feature
    if height_numerator == zero and wp.min(side0,wp.min(side1,side2)) >= zero:
        contact.distance2 = zero
        contact.delta = vec3(zero)
    return contact


@wp.func
def vertex_slot(points: wp.array(dtype=vec3), face: wp.vec3i, vertex: vec3) -> int:
    for j in range(3):
        if same_point(points[face[j]],vertex):
            return j
    return -1


@wp.func
def outward_normal(points: wp.array(dtype=vec3), face: wp.vec3i) -> vec3:
    a,b,c = points[face[0]],points[face[1]],points[face[2]]
    return wp.normalize(wp.cross(b-a,c-a))


@wp.func
def edge_turn(tangent: vec3, first: vec3, second: vec3) -> scalar_t:
    return wp.atan2(wp.dot(tangent,wp.cross(first,second)),wp.dot(first,second))


@wp.func
def occupied_mesh_fraction(points: wp.array(dtype=vec3), faces: wp.array(dtype=wp.vec3i),
                           closest: TriangleContact) -> scalar_t:
    zero = scalar_t(0)
    one = scalar_t(1)
    half = scalar_t(0.5)
    pi = scalar_t(wp.pi)
    if closest.feature[0] < 0:
        if closest.height > zero:
            return one
        if closest.height < zero:
            return zero
        return half

    first = closest.feature[0]
    second = closest.feature[1]
    at = points[first]
    other_end = at
    if second >= 0:
        other_end = points[second]
    on_boundary = closest.distance2 == zero
    angle_sum = zero
    normal_sum = vec3(zero)
    first_normal = vec3(zero)
    first_tangent = vec3(zero)
    anchor = vec3(zero)
    incident = int(0)
    for i in range(faces.shape[0]):
        face = faces[i]
        slot = vertex_slot(points,face,at)
        if slot < 0:
            continue
        outgoing = points[face[(slot+1)%3]]
        incoming = points[face[(slot+2)%3]]
        along_incoming = same_point(other_end,incoming)
        if second >= 0 and not same_point(other_end,outgoing) and not along_incoming:
            continue
        normal = outward_normal(points,face)
        if second >= 0:
            if on_boundary and incident == 0:
                first_normal = normal
                first_tangent = wp.normalize(other_end-at)
                if along_incoming:
                    first_tangent = -first_tangent
            elif on_boundary:
                angle_sum = edge_turn(first_tangent,first_normal,normal)
            normal_sum += normal
        else:
            u = outgoing-at
            v = incoming-at
            if on_boundary:
                u = wp.normalize(u)
                v = wp.normalize(v)
                if incident == 0:
                    # The antipode is in the interior of this link arc.
                    # Its limiting triangle area is 2*pi modulo 4*pi.
                    anchor = -wp.normalize(u+v)
                    angle_sum = scalar_t(2)*pi
                else:
                    # The material link traverses this arc from v to u.
                    determinant = wp.dot(anchor,wp.cross(v,u))
                    denominator = one+wp.dot(anchor,v)+wp.dot(v,u)+wp.dot(u,anchor)
                    angle_sum += scalar_t(2)*wp.atan2(determinant,denominator)
            else:
                angle = wp.atan2(wp.length(wp.cross(u,v)),wp.dot(u,v))
                normal_sum += normal*angle
        incident += 1
    if on_boundary:
        if second >= 0:
            return half-angle_sum/(scalar_t(2)*pi)
        sphere_fraction = angle_sum/(scalar_t(4)*pi)
        return sphere_fraction-wp.floor(sphere_fraction)
    if wp.dot(closest.delta,normal_sum) > zero:
        return one
    return zero
