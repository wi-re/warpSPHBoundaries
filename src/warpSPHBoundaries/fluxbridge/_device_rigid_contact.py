"""World contact on planar rigid bodies sharing the particle query grid."""
from functools import lru_cache

import warp as wp

from ._device_polygon import closest_contact_function
from ._resident_search import frame_kernels
from .device_buffers import require_array, reject_output_overlap
from .wp_func import functions


@lru_cache(None)
def kernels(precision, indexed, check_world=False, image_contact=False, spanning=False):
    from warpSPHCore.math.wp_distance import _modulo_distance_value, project_mod
    api = functions(precision)
    real, vec = api.real, api.vec
    frame = frame_kernels(precision, 2, image_contact)
    closest = closest_contact_function(precision, indexed, True)
    from ._device_periodic_contact import kernels as periodic_kernels
    tile = periodic_kernels(precision, indexed)
    closest_spanning, aligned_chart = tile.closest, tile.aligned_chart

    @wp.kernel(module='unique', enable_backward=False)
    def contact(q: wp.array(dtype=vec), h: wp.array(dtype=real), facets: wp.array2d(dtype=vec),
                vertices: wp.array3d(dtype=real), sides: wp.array(dtype=int), pivots: wp.array(dtype=int), outside: bool,
                centre: wp.array(dtype=real), rotation: wp.array2d(dtype=real),
                world: wp.array2d(dtype=real), common_h: wp.array(dtype=real),
                low: wp.array(dtype=real), high: wp.array(dtype=real), periodic: wp.array(dtype=bool),
                domain_lo: wp.array(dtype=real), domain_hi: wp.array(dtype=real), domain_flags: wp.array(dtype=bool),
                cut: wp.array(dtype=vec), marks: wp.array(dtype=int),
                linear: wp.array(dtype=real), angular: wp.array(dtype=real), body_id: int, first: bool,
                source_status: wp.array(dtype=int), status: wp.array(dtype=int),
                distance: wp.array(dtype=real), normal: wp.array(dtype=vec), feature: wp.array(dtype=int),
                point: wp.array(dtype=vec), velocity: wp.array(dtype=vec),
                bodies: wp.array(dtype=int), overlap: wp.array(dtype=bool)):
        i = wp.tid()
        valid = wp.isfinite(linear[0]) and wp.isfinite(linear[1]) and wp.isfinite(angular[0])
        if not valid or source_status[0] != 0:
            if i == 0:
                if not valid:
                    wp.atomic_max(status, 0, 4)
                wp.atomic_max(status, 0, source_status[0])
            if first and i < q.shape[0]:
                distance[i] = real(wp.inf)
            return
        if wp.static(image_contact):
            if i == 0:
                for j in range(2):
                    if periodic[j] != domain_flags[j] or (periodic[j] and (low[j] != domain_lo[j] or high[j] != domain_hi[j])):
                        wp.atomic_max(status, 0, 5)
            if wp.static(spanning):
                if angular[0] != real(0) or not aligned_chart(cut, rotation, periodic, low, high):
                    if i == 0:
                        wp.atomic_max(status, 0, 4)
                    return
            else:
                # Finite-body images must be disjoint, even on an empty grid.
                if i < vertices.shape[0]:
                    for j in range(2):
                        if periodic[j]:
                            half = (high[j]-low[j])*real(0.5)
                            for k in range(vertices.shape[1]):
                                arm = rotation[j,0]*vertices[i,k,0] + rotation[j,1]*vertices[i,k,1]
                                if not wp.isfinite(arm) or wp.abs(arm) >= half:
                                    wp.atomic_max(status, 0, 4)
        if i < q.shape[0]:
            if wp.static(check_world):
                x = vec(world[i,0], world[i,1], real(0))
                expected = frame.local(x, centre, rotation, low, high, periodic)
                if q[i][0] != expected[0] or q[i][1] != expected[1] or h[i] != common_h[i]:
                    wp.atomic_max(status, 0, 5)
                    if first:
                        distance[i] = real(wp.inf)
                    return
            d, n, edge, hit = real(wp.inf), vec(real(0)), int(-1), vec(real(0))
            world_hit = vec(real(0))
            if wp.static(spanning):
                d, n, edge, folded, relative = closest_spanning(q[i], facets, sides, pivots, cut, marks, outside)
                hit = folded+relative
                for axis in range(wp.static(2)):
                    if periodic[wp.static(axis)]:
                        world_hit[wp.static(axis)] = world[i,wp.static(axis)] + rotation[wp.static(axis),0]*relative[0] + rotation[wp.static(axis),1]*relative[1]
                    else:
                        world_hit[wp.static(axis)] = centre[wp.static(axis)] + rotation[wp.static(axis),0]*hit[0] + rotation[wp.static(axis),1]*hit[1]
            else:
                d, n, edge, hit = closest(q[i], facets, sides, pivots, outside, True, 0, 0)
            delta = vec(real(0))
            image = vec(real(0))
            if wp.static(image_contact and not spanning):
                offset = vec(real(0))
                lower_bound = vec(real(wp.inf))
                for j in range(2):
                    if periodic[j]:
                        length = high[j]-low[j]
                        wrapped = project_mod(world[i,j],low[j],high[j])
                        delta[j] = _modulo_distance_value(wrapped,centre[j],True,low[j],high[j])
                        offset[j] = wp.where(delta[j] < real(0), -length, length)
                        lower_bound[j] = real(0.5)*length-wp.abs(delta[j])
                # Along a periodic axis both the nearest-centre displacement
                # and every body vertex lie inside a half-period. Only the
                # neighbour on the query side can improve that coordinate.
                # The central image wins ties; remaining order is x, y, xy.
                for mask in range(1,4):
                    shift = vec(real(0))
                    possible = bool(True)
                    for j in range(2):
                        if mask & (1<<j):
                            if not periodic[j] or lower_bound[j] >= wp.abs(d):
                                possible = False
                            shift[j] = offset[j]
                    if possible:
                        translated = q[i]
                        for j in range(2):
                            translated[j] -= rotation[0,j]*shift[0]+rotation[1,j]*shift[1]
                        nd, nn, ne, nh = closest(translated,facets,sides,pivots,outside,True,0,0)
                        if wp.abs(nd) < wp.abs(d):
                            d = nd
                            n = nn
                            edge = ne
                            hit = nh
                            image = shift
            # Rotate the body-relative lever arm before adding the centre.
            # Subtracting the rounded world point from the centre loses this
            # lever arm when the body travels far from the world origin.
            lever = vec(rotation[0,0]*hit[0] + rotation[0,1]*hit[1],
                        rotation[1,0]*hit[0] + rotation[1,1]*hit[1], real(0))
            if wp.static(not spanning):
                world_hit = vec(centre[0]+lever[0], centre[1]+lever[1], real(0))
            if wp.static(image_contact and not spanning):
                for j in range(2):
                    if periodic[j]:
                        world_hit[j] = world[i,j]+(lever[j]+image[j]-delta[j])
            world_normal = vec(rotation[0,0]*n[0] + rotation[0,1]*n[1],
                               rotation[1,0]*n[0] + rotation[1,1]*n[1], real(0))
            world_velocity = vec(linear[0]-angular[0]*lever[1], linear[1]+angular[0]*lever[0], real(0))
            if edge < 0 or not wp.isfinite(d) or not wp.isfinite(world_hit) or not wp.isfinite(world_normal) or not wp.isfinite(world_velocity):
                wp.atomic_max(status, 0, 4)
            # Bodies launch in label order. An equal-distance candidate
            # leaves the earlier body and its entire contact record intact.
            if not first and wp.abs(d) >= wp.abs(distance[i]):
                return
            distance[i] = d
            normal[i] = world_normal
            feature[i] = edge
            if point.shape[0]:
                point[i] = world_hit
            if velocity.shape[0]:
                velocity[i] = world_velocity
            if bodies.shape[0]:
                bodies[i] = body_id
            if overlap.shape[0]:
                overlap[i] = d < h[i]

    @wp.kernel(module='unique', enable_backward=False)
    def gate(status: wp.array(dtype=int), distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
             feature: wp.array(dtype=int), point: wp.array(dtype=vec), velocity: wp.array(dtype=vec),
             bodies: wp.array(dtype=int), overlap: wp.array(dtype=bool)):
        i = wp.tid()
        if status[0] != 0:
            distance[i] = real(wp.nan)
            normal[i] = vec(real(wp.nan))
            feature[i] = -1
            if point.shape[0]:
                point[i] = vec(real(wp.nan))
            if velocity.shape[0]:
                velocity[i] = vec(real(wp.nan))
            if bodies.shape[0]:
                bodies[i] = -1
            if overlap.shape[0]:
                overlap[i] = False
    return contact, gate


def launch(batch, distance, world_normal, feature, world_point, wall_velocity, linear_velocity,
           angular_velocity, body_id, status, body_ids, solid_support, additional_bodies, world_positions):
    ev = batch.evaluator
    n = batch.query_count
    real, vec = ev.api.real, ev.api.vec
    bodies = [(batch, body_id, linear_velocity, angular_velocity), *additional_bodies]
    ids = set()
    launches = []
    owners = []
    controls = []
    if len(bodies) > 1 or world_positions is not None or ev.device_search.periodic_images:
        require_array(world_positions, (n,2), real, ev.device, 'common world positions', contiguous=False)
        controls.append(world_positions)
    for source, label, linear, angular in bodies:
        if type(label) is not int or not 0 <= label < 2**31 or label in ids:
            raise ValueError('body_id must be a distinct nonnegative static int32 body label')
        ids.add(label)
        owner = source.evaluator
        search = owner.device_search
        if not search.framed:
            raise NotImplementedError('rigid contact requires a framed search')
        if search.periodic_images != ev.device_search.periodic_images:
            raise ValueError('rigid contact bodies must share periodic search configuration')
        spanning = getattr(owner.geometry, 'periodic_seams', None) is not None
        if spanning and not search.periodic_images:
            raise NotImplementedError('spanning tile contact requires a periodic framed search')
        if owner.is_discs:
            sides = None
        elif search.periodic_images:
            sides = getattr(owner.geometry, 'boundary_sides', None)
            if sides is None and not owner.boundary_edges:
                raise NotImplementedError('periodic rigid contact requires directed edges or authored exterior sides')
        else:
            sides = source._contact_sides()
        if len(bodies) > 1 and getattr(owner.geometry, 'solid', 'inside') == 'outside':
            raise NotImplementedError('nearest-body contact requires finite solid interiors')
        if (owner.device != ev.device or owner.precision != ev.precision or source.query_count != n
                or search.particle_grid is not ev.device_search.particle_grid
                or source.neighbors.query_first != batch.neighbors.query_first):
            raise ValueError('rigid contact bodies must share precision, device, particle grid and query window')
        require_array(linear, (2,), real, ev.device, 'world centre velocity')
        require_array(angular, (1,), real, ev.device, 'angular velocity')
        controls.extend((linear, angular))
        owners.extend((source, owner, source.neighbors, owner.geometry, search))
        launches.append((label, source, sides, linear, angular))
    items = [(distance,(n,),real,'distance'), (world_normal,(n,),vec,'world normal'),
             (feature,(n,),wp.int32,'feature'), (status,(1,),wp.int32,'status')]
    if world_point is not None:
        items.append((world_point,(n,),vec,'world point'))
    if wall_velocity is not None:
        items.append((wall_velocity,(n,),vec,'wall velocity'))
    if body_ids is not None:
        items.append((body_ids,(n,),wp.int32,'body IDs'))
    if solid_support is not None:
        items.append((solid_support,(n,),wp.bool,'solid support'))
    for out,shape,dtype,name in items:
        require_array(out,shape,dtype,ev.device,name)
    outputs = tuple(item[0] for item in items)
    for i,out in enumerate(outputs):
        reject_output_overlap(out, owners, (*controls, *outputs[:i]))
    results = [distance,world_normal,feature,world_point,wall_velocity,body_ids,solid_support]
    status.zero_()
    for i, (label, source, sides, linear, angular) in enumerate(sorted(launches, key=lambda item: item[0])):
        owner = source.evaluator
        search = owner.device_search
        periodic = search.periodic_images
        geometry = owner.geometry
        if owner.is_discs:
            from ._disc_contact import kernels as disc_kernels
            source.refresh_status(source._disc_rigid_status)
            disc = disc_kernels(ev.precision,world_positions is not None,periodic)
            _,gate = kernels(ev.precision,False)
            wp.launch(disc.rigid,max(1,n),inputs=[source.q,source.h,geometry.centers,geometry.radii,
                      search.frame_center,search.frame_rotation,world_positions,search.qmin,search.qmax,
                      search.periodic,ev.device_search.qmin,ev.device_search.qmax,ev.device_search.periodic,
                      batch.h,linear,angular,label,i == 0,source._disc_rigid_status,status,*results],device=ev.device)
            continue
        source.refresh_status()
        spanning = getattr(geometry, 'periodic_seams', None) is not None
        contact, gate = kernels(ev.precision, sides is not None, world_positions is not None, periodic, spanning)
        count = max(1, n, geometry.element_count if periodic and not spanning else 0)
        wp.launch(contact,count,inputs=[source.q,source.h,owner.facets,owner.geometry.elements,sides,owner.geometry.guard_pivots,
                  getattr(owner.geometry,'solid','inside')=='outside',search.frame_center,search.frame_rotation,
                  world_positions,batch.h,search.qmin,search.qmax,search.periodic,
                  ev.device_search.qmin,ev.device_search.qmax,ev.device_search.periodic,
                  getattr(geometry, 'cut_chart', None),getattr(geometry, 'seam_marks', None),
                  linear,angular,label,i == 0,source.status,status,*results],device=ev.device)
    if n:
        wp.launch(gate,n,inputs=[status,*results],device=ev.device)
    return distance,world_normal,feature,world_point,wall_velocity
