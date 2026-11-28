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
                bodies: wp.array(dtype=int), overlap: wp.array(dtype=bool), translation: wp.array(dtype=vec)):
        i = wp.tid()
        valid = wp.isfinite(linear[0]) and wp.isfinite(linear[1]) and wp.isfinite(angular[0])
        if not valid or source_status[0] != 0:
            if i == 0:
                if not valid:
                    wp.atomic_max(status, 0, 4)
                wp.atomic_max(status, 0, source_status[0])
            if first and i < h.shape[0]:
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
        if i < h.shape[0]:
            query = vec(real(0))
            if q.shape[0]:
                query = q[i]
            if wp.static(check_world):
                x = vec(world[i,0], world[i,1], real(0))
                expected = frame.local(x, centre, rotation, low, high, periodic)
                if not wp.isfinite(expected) or h[i] != common_h[i] or (q.shape[0] and (
                        query[0] != expected[0] or query[1] != expected[1])):
                    wp.atomic_max(status, 0, 5)
                    if first:
                        distance[i] = real(wp.inf)
                    return
                query = expected
            d, n, edge, hit = real(wp.inf), vec(real(0)), int(-1), vec(real(0))
            world_hit = vec(real(0))
            if wp.static(spanning):
                d, n, edge, folded, relative = closest_spanning(query, facets, sides, pivots, cut, marks, outside)
                hit = folded+relative
                for axis in range(wp.static(2)):
                    if periodic[wp.static(axis)]:
                        world_hit[wp.static(axis)] = world[i,wp.static(axis)] + rotation[wp.static(axis),0]*relative[0] + rotation[wp.static(axis),1]*relative[1]
                    else:
                        world_hit[wp.static(axis)] = centre[wp.static(axis)] + rotation[wp.static(axis),0]*hit[0] + rotation[wp.static(axis),1]*hit[1]
            else:
                d, n, edge, hit = closest(query, facets, sides, pivots, outside, True, 0, 0)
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
                        translated = query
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
            if translation.shape[0]:
                source_image = vec(real(0))
                if wp.static(image_contact and not spanning):
                    source_image = frame.source_translation(vec(world[i,0],world[i,1],real(0)),
                                                            delta,image,centre,low,high,periodic)
                translation[i] = source_image

    @wp.kernel(module='unique', enable_backward=False)
    def gate(status: wp.array(dtype=int), distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
             feature: wp.array(dtype=int), point: wp.array(dtype=vec), velocity: wp.array(dtype=vec),
             bodies: wp.array(dtype=int), overlap: wp.array(dtype=bool), translation: wp.array(dtype=vec)):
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
            if translation.shape[0]:
                translation[i] = vec(real(wp.nan))
    return contact, gate


@lru_cache(None)
def world_binding(precision, framed, periodic):
    from warpSPHCore.math.wp_distance import project_mod
    api = functions(precision)
    real, vec = api.real, api.vec
    frame = frame_kernels(precision, 2, periodic)

    @wp.kernel(module='unique', enable_backward=False)
    def guard(world: wp.array2d(dtype=real), queries: wp.array(dtype=vec),
              centre: wp.array(dtype=real), rotation: wp.array2d(dtype=real),
              lo: wp.array(dtype=real), hi: wp.array(dtype=real), axes: wp.array(dtype=bool),
              status: wp.array(dtype=int)):
        i = wp.tid()
        expected = vec(world[i,0],world[i,1],real(0))
        if wp.static(framed):
            expected = frame.local(expected,centre,rotation,lo,hi,axes)
        elif wp.static(periodic):
            for axis in range(2):
                if axes[axis]:
                    expected[axis] = project_mod(expected[axis],lo[axis],hi[axis])
        if expected[0] != queries[i][0] or expected[1] != queries[i][1]:
            wp.atomic_max(status,0,5)

    return guard


def launch(batch, distance, world_normal, feature, world_point, wall_velocity, linear_velocity,
           angular_velocity, body_id, status, body_ids, solid_support, additional_bodies, world_positions,
           source_translation, body_frame):
    from ._resident_search import _join_status
    from .geometry import require_geometry

    ev = batch.evaluator
    common = ev.device_search
    n = batch.query_count
    real, vec, device = ev.api.real, ev.api.vec, ev.device
    first = batch if body_frame is None else body_frame
    bodies = [(first, body_id, linear_velocity, angular_velocity), *additional_bodies]
    ids = set()
    launches = []
    owners = [batch, ev, batch.neighbors, ev.geometry, common]
    controls = []
    live_frames = any(isinstance(source, tuple) for source, *_ in bodies)
    if live_frames or len(bodies) > 1 or world_positions is not None or common.periodic_images:
        require_array(world_positions,(n,2),real,device,'common world positions',contiguous=False)
        controls.append(world_positions)
    for source, label, linear, angular in bodies:
        if type(label) is not int or not 0 <= label < 2**31 or label in ids:
            raise ValueError('body_id must be a distinct nonnegative static int32 body label')
        ids.add(label)
        if isinstance(source, tuple):
            if len(source) != 3:
                raise ValueError('body_frame requires (geometry, centre, rotation)')
            geometry, centre, rotation = source
            require_geometry(geometry)
            require_array(centre,(2,),real,device,'contact frame centre')
            require_array(rotation,(2,2),real,device,'contact frame rotation')
            search = common
            owners.append(geometry)
            controls.extend((centre,rotation))
        else:
            owner = source.evaluator
            search = owner.device_search
            geometry = owner.geometry
            if not search.framed:
                raise NotImplementedError('rigid contact requires a framed search or a live body_frame')
            if source.query_count != n or source.neighbors.query_first != batch.neighbors.query_first:
                raise ValueError('rigid contact bodies must share the query window')
            if search.periodic_images != common.periodic_images or search.particle_grid is not common.particle_grid:
                raise ValueError('rigid contact batches must share the particle grid and periodic configuration')
            centre, rotation = search.frame_center, search.frame_rotation
            owners.extend((source, owner, source.neighbors, geometry, search))
        if geometry.dimension != 2:
            raise NotImplementedError('rigid contact requires 2D geometry')
        if geometry.device != device or geometry.precision != ev.precision:
            raise ValueError('rigid contact bodies must share precision and device')
        spanning = getattr(geometry,'periodic_seams',None) is not None
        if spanning and not search.periodic_images:
            raise NotImplementedError('spanning tile contact requires a periodic frame')
        if spanning and source_translation is not None:
            raise NotImplementedError('a spanning tile has no compact body image translation')
        disc = getattr(geometry,'is_discs',False)
        sides = getattr(geometry,'boundary_sides',None)
        if sides is None and not (disc or getattr(geometry,'boundary_edges',False)):
            raise NotImplementedError('triangle rigid contact requires authored exterior sides')
        require_array(linear,(2,),real,device,'world centre velocity')
        require_array(angular,(1,),real,device,'angular velocity')
        controls.extend((linear,angular))
        launches.append((label,source,geometry,search,centre,rotation,sides,linear,angular,disc,spanning))
    from ._device_disc_geometry import cavity_index, validate_cavity_frames
    frames = tuple((item[2],item[4],item[5]) for item in launches)
    cavity = cavity_index(frames) if len(frames)>1 else None
    items = [(distance,(n,),real,'distance'),(world_normal,(n,),vec,'world normal'),
             (feature,(n,),wp.int32,'feature'),(status,(1,),wp.int32,'status')]
    for value,dtype,name in ((world_point,vec,'world point'),(wall_velocity,vec,'wall velocity'),
                            (body_ids,wp.int32,'body IDs'),(solid_support,wp.bool,'solid support'),
                            (source_translation,vec,'source image translation')):
        if value is not None:
            items.append((value,(n,),dtype,name))
    for out,shape,dtype,name in items:
        require_array(out,shape,dtype,device,name)
    outputs = tuple(item[0] for item in items)
    for i,out in enumerate(outputs):
        reject_output_overlap(out,owners,(*controls,*outputs[:i]))
    results = [distance,world_normal,feature,world_point,wall_velocity,body_ids,solid_support,source_translation]
    status.zero_()
    if cavity is not None:
        validate_cavity_frames(frames,cavity,status,periodic=common.periodic)
    if live_frames:
        common.validate_bindings()
        batch.refresh_status()
        wp.launch(_join_status,1,[batch.status,status],device=device)
        if n:
            wp.launch(world_binding(ev.precision,common.framed,common.periodic_images),n,[
                world_positions,batch.q,common.frame_center,common.frame_rotation,
                common.qmin,common.qmax,common.periodic,status],device=device)
    for i, (label,source,geometry,search,centre,rotation,sides,linear,angular,disc,spanning) in enumerate(
            sorted(launches,key=lambda item: item[0])):
        periodic = search.periodic_images
        if isinstance(source,tuple):
            frame = frame_kernels(ev.precision,2,periodic)
            wp.launch(frame.guard,1,[centre,rotation,status],device=device)
            if disc and periodic and geometry.element_count:
                wp.launch(common.kernels.compact_disc_guard,geometry.element_count,[
                    geometry.centers,geometry.radii,rotation,common.qmin,common.qmax,common.periodic,status],device=device)
            q, h, source_status = None,batch.h,geometry.status
        else:
            q, h = source.q,source.h
            source_status = source._disc_rigid_status if disc else source.status
            source.refresh_status(source_status)
        if disc:
            from ._disc_contact import kernels as disc_kernels
            action = disc_kernels(ev.precision,world_positions is not None,periodic,outside=geometry.solid=='outside')
            wp.launch(action.rigid,max(1,n),inputs=[q,h,geometry.centers,geometry.radii,
                      centre,rotation,world_positions,search.qmin,search.qmax,search.periodic,
                      common.qmin,common.qmax,common.periodic,
                      batch.h,linear,angular,label,i == 0,source_status,status,*results],device=device)
        else:
            action, _ = kernels(ev.precision,sides is not None,world_positions is not None,periodic,spanning)
            count = max(1,n,geometry.element_count if periodic and not spanning else 0)
            wp.launch(action,count,inputs=[q,h,geometry.facets,geometry.elements,sides,geometry.guard_pivots,
                      getattr(geometry,'solid','inside')=='outside',centre,rotation,
                      world_positions,batch.h,search.qmin,search.qmax,search.periodic,
                      common.qmin,common.qmax,common.periodic,
                      getattr(geometry,'cut_chart',None),getattr(geometry,'seam_marks',None),
                      linear,angular,label,i == 0,source_status,status,*results],device=device)
    if n:
        _,gate = kernels(ev.precision,False)
        wp.launch(gate,n,inputs=[status,*results],device=device)
    return distance,world_normal,feature,world_point,wall_velocity
