"""Directed-edge domain preparation and compact Green-flux assembly.

The triangle producer supplies the same finite radial primitives. Its global
angular term is replaced by a query winding number, leaving only edges that
intersect the support in the existing compact particle hash. No winding cache
or per-query analytic workspace is allocated.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, pi
from types import SimpleNamespace
import warp as wp
from .device_buffers import require_array
from .wp_func import functions


@wp.func
def authored_facet(side: int, pivots: wp.array(dtype=int)):
    element = side // 3
    local = side % 3
    # Reversing (a,b,c) to (c,b,a) exchanges AB and BC.
    if pivots[element] == 2 and local < 2:
        local = 1 - local
    return 3 * element + local


@lru_cache(None)
def closest_contact_function(precision, indexed, with_point, ranged=False):
    """Closest point on authored exterior sides of a single planar domain."""
    api = functions(precision)
    real, vec = api.real, api.vec

    @wp.func
    def facet_row(e: int, sides: wp.array(dtype=int), pivots: wp.array(dtype=int)):
        row = e
        if wp.static(indexed):
            row = authored_facet(sides[e], pivots)
        return row

    @wp.func
    def closest(x:vec, facets:wp.array2d(dtype=vec), sides:wp.array(dtype=int),
                pivots:wp.array(dtype=int), outside:bool, valid:bool, first:int, end:int):
        point = vec(real(0))
        best = real(wp.inf)
        owner = int(-1)
        closest_vertex = vec(real(0))
        interior = bool(False)
        solid_side = bool(False)
        n = vec(real(0))
        if valid:
            count = facets.shape[0]
            if wp.static(indexed):
                count = sides.shape[0]
            if wp.static(ranged):
                count = end
            for e in range(first, count):
                row = facet_row(e, sides, pivots)
                a = facets[row, 0]
                b = facets[row, 1]
                edge = b - a
                scale = wp.max(wp.abs(edge[0]), wp.abs(edge[1]))
                tangent = edge / scale
                # Test each endpoint using its own displacement. Reconstructing
                # a projected hit in world coordinates loses the normal when
                # a query lies on or very close to a sloping edge.
                from_start = wp.dot(x - a, tangent)
                from_end = wp.dot(x - b, tangent)
                on_face = from_start > real(0) and from_end < real(0)
                vertex = a
                if from_start > real(0):
                    vertex = b
                radius = real(0)
                height = real(0)
                if on_face:
                    delta = x - a
                    if from_start > -from_end:
                        delta = x - b
                    height = tangent[1] * delta[0] - tangent[0] * delta[1]
                    radius = wp.abs(height) / wp.length(tangent)
                else:
                    radius = wp.length(x - vertex)
                if radius < best:
                    best = radius
                    owner = e
                    if wp.static(with_point):
                        point = vertex
                        if on_face:
                            if from_start <= -from_end:
                                point = a + tangent * (from_start / wp.dot(tangent, tangent))
                            else:
                                point = b + tangent * (from_end / wp.dot(tangent, tangent))
                    closest_vertex = vertex
                    interior = on_face
                    solid_side = height > real(0) if outside else height < real(0)
                    n = wp.normalize(vec(tangent[1], -tangent[0], real(0)))
                    if outside:
                        n = -n
            if interior:
                # Directed outer/hole loops put the solid on the left. The
                # selected face normal gives the sign locally for either domain.
                if solid_side:
                    best = -best
            elif best > real(0):
                # With strictly positive distance no edge contains x. An integer
                # ray crossing suffices, including concave corners and holes.
                occupancy = int(0)
                for e in range(first, count):
                    row = facet_row(e, sides, pivots)
                    a = facets[row, 0] - x
                    b = facets[row, 1] - x
                    edge = b - a
                    cross = edge[1] * a[0] - edge[0] * a[1]
                    if a[1] <= real(0) and b[1] > real(0) and cross > real(0):
                        occupancy += 1
                    if b[1] <= real(0) and a[1] > real(0) and cross < real(0):
                        occupancy -= 1
                fluid = occupancy == 0
                if outside:
                    fluid = occupancy == 1
                n = (x - closest_vertex) / best
                if not fluid:
                    n = -n
                    best = -best
        else:
            best = real(wp.nan)
            n = vec(real(wp.nan))
        return best, n, owner, point
    return closest


@lru_cache(None)
def contact_kernel(precision, indexed):
    api = functions(precision)
    real, vec = api.real, api.vec
    closest = closest_contact_function(precision, indexed, False)

    @wp.kernel(module='unique',enable_backward=False)
    def contact(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
                sides:wp.array(dtype=int),pivots:wp.array(dtype=int),outside:bool,status:wp.array(dtype=int),
                distance:wp.array(dtype=real),normal:wp.array(dtype=vec),feature:wp.array(dtype=int),
                solid_support:wp.array(dtype=bool)):
        i = wp.tid()
        best, n, owner, point = closest(q[i], facets, sides, pivots, outside, status[0] == 0, 0, 0)
        distance[i]=best;normal[i]=n;feature[i]=owner
        if solid_support.shape[0]>0:
            # Positive measure intersection with the solid: strict at a fluid
            # tangent, true throughout the solid even beyond edge adjacency.
            solid_support[i]=status[0]==0 and owner>=0 and wp.isfinite(best) and best<h[i]

    return contact


@lru_cache(None)
def kernels(precision, image_mode='none'):
    from warpSPHCore.math.wp_distance import project_mod
    api=functions(precision);real,vec=api.real,api.vec
    trigvec=wp.types.vector(length=2,dtype=real)
    # Angles arise only from [0,pi] sectors or interval midpoints in [-pi,pi].
    # Symmetry reduces them to [-pi/2,pi/2]. Exact Taylor coefficients and
    # finite Horner evaluation avoid CUDA libdevice's wider large-angle
    # range-reduction path. Remainders: sin <5.7e-8 / 1.3e-18; cos <6.4e-9 /
    # 8.2e-20 in FP32/FP64, respectively, before ordinary rounding.
    count=6 if precision=='float32' else 11
    sine=tuple(float(F((-1)**k,factorial(2*k+1))) for k in range(count))
    cosine=tuple(float(F((-1)**k,factorial(2*k))) for k in range(count+1))

    @wp.func_native('return ::fmaf(a,b,c);' if precision=='float32' else 'return ::fma(a,b,c);')
    def fma(a:real,b:real,c:real)->real: ...

    @wp.func
    def bounded_trig(theta:real):
        r=theta;sign=real(1)
        if theta>real(wp.static(pi/2)):r=real(wp.static(pi))-theta;sign=real(-1)
        elif theta<-real(wp.static(pi/2)):r=-real(wp.static(pi))-theta;sign=real(-1)
        z=r*r;s=real(0);c=real(0)
        for k in range(wp.static(count)):
            s=fma(s,z,real(wp.static(sine[count-1-k])))
        for k in range(wp.static(count+1)):
            c=fma(c,z,real(wp.static(cosine[count-k])))
        return trigvec(r*s,sign*c)

    @wp.kernel(module='unique',enable_backward=False)
    def prepare(source:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
                facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),origins:wp.array(dtype=vec),
                lower:wp.array(dtype=vec),upper:wp.array(dtype=vec),spans:wp.array(dtype=real),
                minimum:wp.array(dtype=real),status:wp.array(dtype=int)):
        e=wp.tid();a=vec(source[e,0,0],source[e,0,1],real(0));b=vec(source[e,1,0],source[e,1,1],real(0))
        valid=wp.isfinite(a[0]) and wp.isfinite(a[1]) and wp.isfinite(b[0]) and wp.isfinite(b[1])
        delta=b-a;span=wp.max(wp.abs(delta[0]),wp.abs(delta[1]))
        valid=valid and wp.isfinite(span) and span>real(0)
        # Exact selected-type closure: each endpoint has one predecessor and
        # successor. Simplicity/nesting are the explicit input topology contract.
        incoming=int(0);outgoing=int(0)
        for j in range(source.shape[0]):
            if source[j,1,0]==a[0] and source[j,1,1]==a[1]:incoming+=1
            if source[j,0,0]==b[0] and source[j,0,1]==b[1]:outgoing+=1
        valid=valid and incoming==1 and outgoing==1
        for i in range(2):
            for k in range(2):vertices[e,i,k]=source[e,i,k]
        facets[e,0]=a;facets[e,1]=b;facets[e,2]=b;starts[e]=e
        if e==0:starts[source.shape[0]]=source.shape[0]
        origins[e]=a+delta/real(2)
        lower[e]=vec(wp.min(a[0],b[0]),wp.min(a[1],b[1]),real(0))
        upper[e]=vec(wp.max(a[0],b[0]),wp.max(a[1],b[1]),real(0))
        spans[e]=span;wp.atomic_min(minimum,0,span)
        if not valid:wp.atomic_max(status,0,4)

    @wp.func
    def winding(x:vec,facets:wp.array2d(dtype=vec)):
        count=int(0);boundary=bool(False);angle=real(0);residual=real(0)
        for e in range(facets.shape[0]):
            a=facets[e,0]-x;b=facets[e,1]-x;d=b-a
            cross=d[0]*(-a[1])-d[1]*(-a[0])
            if a[1]<=real(0) and b[1]>real(0) and cross>real(0):count+=1
            if b[1]<=real(0) and a[1]>real(0) and cross<real(0):count-=1
            if cross==real(0) and wp.dot(a,b)<=real(0):boundary=True
        value=real(count)
        if boundary:
            # At an edge or vertex the limiting angular occupancy is needed,
            # rather than choosing either adjacent integer winding number.
            for e in range(facets.shape[0]):
                a=facets[e,0]-x;b=facets[e,1]-x
                cross=a[0]*b[1]-a[1]*b[0]
                if cross!=real(0):
                    term=wp.atan2(cross,wp.dot(a,b))-residual;new=angle+term
                    residual=(new-angle)-term;angle=new
            value=angle/real(wp.static(2*pi))
        return value

    @wp.func
    def fold_tile(q: vec, cut: wp.array(dtype=vec)):
        lo,hi = cut[0][0],cut[0][1]
        if int(cut[0][2]) == 0:
            return vec(project_mod(q[0],lo,hi),q[1],q[2])
        return vec(q[0],project_mod(q[1],lo,hi),q[2])

    @wp.func
    def periodic_winding(q: vec, facets: wp.array2d(dtype=vec), cut: wp.array(dtype=vec)):
        x = fold_tile(q, cut)
        value = winding(x, facets)
        x_axis = int(cut[0][2]) == 0
        coordinate = wp.where(x_axis,x[0],x[1])
        if coordinate == cut[0][0]:
            hi = cut[0][1]
            opposite = vec(wp.where(x_axis,hi,x[0]),wp.where(x_axis,x[1],hi),x[2])
            value += winding(opposite, facets)
            # Two incident angular limits add at a chart cut.
            margin = real(wp.static(4.e-6 if precision == 'float32' else 1.e-12))
            if value >= -margin and value <= real(1)+margin:
                value = wp.clamp(value, real(0), real(1))
        return value
    @wp.func
    def infinitesimal_winding(x:vec,direction:vec,facets:wp.array2d(dtype=vec)):
        # Exact sign of each crossing at x+epsilon*direction as epsilon -> 0+.
        count=int(0)
        for e in range(facets.shape[0]):
            a=facets[e,0]-x;b=facets[e,1]-x;d=b-a
            above_a=a[1]>real(0) or (a[1]==real(0) and direction[1]<real(0))
            above_b=b[1]>real(0) or (b[1]==real(0) and direction[1]<real(0))
            cross=d[0]*(-a[1])-d[1]*(-a[0]);slope=d[0]*direction[1]-d[1]*direction[0]
            positive=cross>real(0) or (cross==real(0) and slope>real(0))
            negative=cross<real(0) or (cross==real(0) and slope<real(0))
            if not above_a and above_b and positive:count+=1
            if above_a and not above_b and negative:count-=1
        return count

    @wp.func
    def enters_solid(x: vec, direction: vec, facets: wp.array2d(dtype=vec),
                     cut: wp.array(dtype=vec), outside: bool):
        if wp.static(image_mode == 'spanning'):
            x = fold_tile(x, cut)
            i = int(cut[0][2])
            if x[i] == cut[0][0] and direction[i] < real(0):
                x[i] = cut[0][1]
        inside = infinitesimal_winding(x, direction, facets) != 0
        return inside != outside

    @wp.func
    def edge_direction_factor(x: vec, h: real, axis: vec, a: vec, b: vec):
        # Clip the edge to the unit support circle in its tangent/normal frame.
        edge = b-a
        extent = wp.max(wp.abs(edge[0]), wp.abs(edge[1]))
        tangent = wp.normalize(edge/extent)
        normal = vec(-tangent[1], tangent[0], real(0))
        first = (a-x)/h
        height = wp.dot(first, normal)
        if wp.abs(height) >= real(1):
            return real(0)
        chord = wp.sqrt((real(1)-wp.abs(height))*(real(1)+wp.abs(height)))
        lo = wp.max(-chord, wp.dot(first, tangent))
        hi = wp.min(chord, wp.dot((b-x)/h, tangent))
        if hi <= lo:
            return real(0)
        along = wp.dot(axis, tangent)
        across = wp.dot(axis, normal)
        if height == real(0):
            return wp.abs(along)
        # The two stationary directions of |axis · ray| share one line.
        if across != real(0):
            stationary = height*along/across
            if lo <= stationary and stationary <= hi:
                return real(1)
        low = wp.abs(fma(lo, along, height*across))/wp.sqrt(fma(lo, lo, height*height))
        high = wp.abs(fma(hi, along, height*across))/wp.sqrt(fma(hi, hi, height*height))
        return wp.min(real(1), wp.max(low, high))

    @wp.kernel(module='unique',enable_backward=False)
    def directional(q: wp.array(dtype=vec), h: wp.array(dtype=real), facets: wp.array2d(dtype=vec),
                    cut: wp.array(dtype=vec), offsets: wp.array(dtype=int), elements: wp.array(dtype=int),
                    shifts: wp.array(dtype=vec), axes: wp.array(dtype=vec), distance: wp.array(dtype=real),
                    outside: bool, status: wp.array(dtype=int), out: wp.array(dtype=real)):
        i = wp.tid()
        if status[0] != 0:
            out[i] = real(wp.nan)
            return
        speed = wp.length(axes[i])
        if speed == real(0) or distance[i] >= h[i]:
            return
        if distance[i] < real(0):
            out[i] = wp.max(out[i], speed)
            return
        axis = axes[i]/speed
        factor = real(0)
        for p in range(offsets[i], offsets[i+1]):
            e = elements[p]
            x = q[i]-shifts[p]
            a = facets[e,0]
            b = facets[e,1]
            if distance[i] == real(0):
                # At a vertex, opposite rays can both miss a convex solid.
                # Test the direction in the incident solid rather than
                # assigning a half plane to every contact.
                r, s = a-x, b-x
                if wp.dot(r, s) <= real(0) and r[0]*s[1] == r[1]*s[0]:
                    if enters_solid(x, axis, facets, cut, outside) or enters_solid(x, -axis, facets, cut, outside):
                        factor = real(1)
                        break
            factor = wp.max(factor, edge_direction_factor(x, h[i], axis, a, b))
            if factor == real(1):
                break
        out[i] = wp.max(out[i], speed*factor)

    @wp.func
    def sector_occupancy(x:vec,axis:vec,half:real,facets:wp.array2d(dtype=vec)):
        boundary=bool(False)
        for e in range(facets.shape[0]):
            a=facets[e,0]-x;b=facets[e,1]-x
            boundary=boundary or ((a[0]*b[1]-a[1]*b[0])==real(0) and wp.dot(a,b)<=real(0))
        value=winding(x,facets)*half
        if boundary:
            # Integrate the piecewise-constant angular occupancy exactly. Only
            # incident boundary rays can change it; no angular sampling/rule.
            lo=-half;value=real(0)
            for step in range(2*facets.shape[0]+1):
                if lo>=half:break
                hi=half
                for e in range(facets.shape[0]):
                    a=facets[e,0]-x;b=facets[e,1]-x
                    if (a[0]*b[1]-a[1]*b[0])==real(0) and wp.dot(a,b)<=real(0):
                        for endpoint in range(2):
                            p=a
                            if endpoint==1:p=b
                            if wp.dot(p,p)>real(0):
                                angle=wp.atan2(axis[0]*p[1]-axis[1]*p[0],wp.dot(axis,p))
                                if angle>lo and angle<hi:hi=angle
                theta=(hi+lo)/real(2)
                sc=bounded_trig(theta)
                direction=vec(axis[0]*sc[1]-axis[1]*sc[0],axis[1]*sc[1]+axis[0]*sc[0],real(0))
                value+=(hi-lo)*real(infinitesimal_winding(x,direction,facets))/real(2)
                lo=hi
        return value

    @wp.func
    def narrow_sector(x:vec,h:real,axis:vec,half:real,facets:wp.array2d(dtype=vec)):
        total=sector_occupancy(x,axis,half,facets);residual=real(0)
        if half>real(0):
            sc=bounded_trig(half)
            left=vec(axis[0]*sc[1]-axis[1]*sc[0],axis[1]*sc[1]+axis[0]*sc[0],real(0))
            right=vec(axis[0]*sc[1]+axis[1]*sc[0],axis[1]*sc[1]-axis[0]*sc[0],real(0))
            for e in range(facets.shape[0]):
                p=(facets[e,0]-x)/h;q=(facets[e,1]-x)/h;delta=q-p
                tangent=wp.normalize(facets[e,1]-facets[e,0]);lo=real(0);hi=real(1)
                # Clip a segment against the two rays' inner half-planes.
                for side in range(2):
                    ray=right;sign=real(1)
                    if side==1:ray=left;sign=real(-1)
                    value=sign*(ray[0]*p[1]-ray[1]*p[0]);slope=sign*(ray[0]*delta[1]-ray[1]*delta[0])
                    if slope>real(0):lo=wp.max(lo,-value/slope)
                    elif slope<real(0):hi=wp.min(hi,-value/slope)
                    elif value<real(0):hi=lo
                if hi>lo:
                    lower=wp.dot(tangent,p+lo*delta);upper=wp.dot(tangent,p+hi*delta)
                    base=p
                    if wp.dot(q,q)<wp.dot(p,p):base=q
                    height=tangent[1]*base[0]-tangent[0]*base[1];c=wp.abs(height)
                    if c<real(1) and c>real(0):
                        cut=wp.sqrt((real(1)-c)*(real(1)+c));a=wp.max(lower,-cut);b=wp.min(upper,cut)
                        if b>a:
                            flux=(height*(b-a)-wp.atan2(height*(b-a),height*height+a*b))/real(2)
                            term=flux-residual;new=total+term;residual=(new-total)-term;total=new
        return total

    @wp.func
    def image_sector(q: vec, h: real, direction: vec, half: real, facets: wp.array2d(dtype=vec),
                     cut: wp.array(dtype=vec), rotation: wp.array2d(dtype=real),
                     periodic: wp.array(dtype=bool), low: wp.array(dtype=real), high: wp.array(dtype=real)):
        x = q
        if wp.static(image_mode == 'spanning'):
            x = fold_tile(q, cut)
        value = narrow_sector(x, h, direction, half, facets)
        if wp.static(image_mode == 'spanning'):
            axis = int(cut[0][2])
            lo, hi = cut[0][0], cut[0][1]
            if x[axis]-lo < h:
                x[axis] += hi-lo
                value += narrow_sector(x, h, direction, half, facets)
            elif hi-x[axis] < h:
                x[axis] -= hi-lo
                value += narrow_sector(x, h, direction, half, facets)
        if wp.static(image_mode == 'compact'):
            images = int(0)
            shifts = vec(real(0))
            for axis in range(2):
                if periodic[axis]:
                    dx = rotation[axis,0]*x[0]+rotation[axis,1]*x[1]
                    period = high[axis]-low[axis]
                    if real(.5)*period-wp.abs(dx) < h:
                        images |= 1<<axis
                        shifts[axis] = wp.where(dx >= real(0), period, -period)
            for image in range(1, 4):
                if (image & images) == image:
                    shift = vec(real(0))
                    for axis in range(2):
                        if image & (1<<axis):
                            shift[0] += rotation[axis,0]*shifts[axis]
                            shift[1] += rotation[axis,1]*shifts[axis]
                    value += narrow_sector(x-shift, h, direction, half, facets)
        return value

    @wp.kernel(module='unique',enable_backward=False)
    def sector(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
               cut:wp.array(dtype=vec),rotation:wp.array2d(dtype=real),periodic:wp.array(dtype=bool),
               low:wp.array(dtype=real),high:wp.array(dtype=real),
               axes:wp.array(dtype=vec),halves:wp.array(dtype=real),outside:bool,status:wp.array(dtype=int),out:wp.array(dtype=real)):
        i=wp.tid();half=halves[i];axis=axes[i];value=real(wp.nan)
        valid=status[0]==0 and wp.isfinite(half) and half>=real(0) and half<=real(wp.static(pi))
        valid=valid and wp.isfinite(axis[0]) and wp.isfinite(axis[1]) and axis[2]==real(0)
        length=wp.length(axis)
        valid=valid and (length>real(0) or half==real(0) or half==real(wp.static(pi)))
        if valid:
            if half==real(0):value=real(0)
            else:
                if length==real(0):axis=vec(real(1),real(0),real(0))
                else:axis=axis/length
                if half<=real(wp.static(pi/2)):value=image_sector(q[i],h[i],axis,half,facets,cut,rotation,periodic,low,high)
                else:
                    value=image_sector(q[i],h[i],axis,real(wp.static(pi/2)),facets,cut,rotation,periodic,low,high)
                    value+=image_sector(q[i],h[i],-axis,real(wp.static(pi/2)),facets,cut,rotation,periodic,low,high)
                    if half<real(wp.static(pi)):value-=image_sector(q[i],h[i],-axis,real(wp.static(pi))-half,facets,cut,rotation,periodic,low,high)
                if outside:value=half-value
                value*=h[i]*h[i]
        else:wp.atomic_max(status,0,4)
        if valid and not wp.isfinite(value):wp.atomic_max(status,0,6)
        out[i]=value

    @wp.kernel(module='unique',enable_backward=False)
    def gate_sector(out:wp.array(dtype=real),status:wp.array(dtype=int)):
        if status[0]!=0:out[wp.tid()]=real(wp.nan)
    return SimpleNamespace(prepare=prepare,winding=winding,periodic_winding=periodic_winding,
                           fold_tile=fold_tile,
                           sector=sector,gate_sector=gate_sector,bounded_trig=bounded_trig,
                           directional=directional)


def initialize(geometry,edges,solid,periodic_seams=None):
    if solid not in ('inside','outside'):raise ValueError('polygon solid must be inside or outside')
    if not isinstance(edges,wp.array) or edges.ndim!=3 or edges.shape[1:]!=(2,2) or edges.dtype not in (wp.float32,wp.float64):
        raise ValueError('polygon edges require a selected-type Warp array of shape (E,2,2)')
    require_array(edges,edges.shape,edges.dtype,edges.device,'polygon edges')
    n=edges.shape[0]
    if not 3<=n<2**31-1:raise ValueError('a closed polygon requires at least three edges within int32 indexing')
    precision='float32' if edges.dtype==wp.float32 else 'float64';api=functions(precision);kw=dict(device=edges.device)
    geometry.device_resident=True;geometry.device=edges.device;geometry.precision=precision
    geometry.dimension=2;geometry.measure='volume';geometry.element_count=n
    geometry.boundary_edges=True;geometry.solid=solid;geometry.revision=object()
    from ._device_periodic_contact import own_seams
    seam_bytes=own_seams(geometry,periodic_seams,n)
    geometry.elements=wp.empty_like(edges);geometry.facets=wp.empty((n,3),dtype=api.vec,**kw)
    geometry.starts=wp.empty(n+1,dtype=int,**kw);geometry.origins=wp.empty(n,dtype=api.vec,**kw)
    geometry.lower=wp.empty(n,dtype=api.vec,**kw);geometry.upper=wp.empty_like(geometry.lower)
    geometry.spans=wp.empty(n,dtype=api.real,**kw);geometry.minimum_span=wp.full(1,float('inf'),dtype=api.real,**kw)
    geometry.guard_pivots=wp.empty(0,dtype=int,**kw);geometry.status=wp.zeros(1,dtype=int,**kw)
    geometry.generation=wp.zeros(1,dtype=wp.int64,**kw)
    update(geometry,edges)
    geometry.array_bytes=seam_bytes+sum(getattr(geometry,name).capacity for name in (
        'elements','facets','starts','origins','lower','upper','spans','minimum_span','guard_pivots','status','generation'))


def update(geometry,edges):
    require_array(edges,geometry.elements.shape,geometry.elements.dtype,geometry.device,'polygon edges')
    from ._device_lifetime import advance
    wp.launch(advance,1,inputs=[geometry.generation],device=geometry.device)
    geometry.status.zero_();geometry.minimum_span.fill_(float('inf'))
    wp.launch(kernels(geometry.precision).prepare,geometry.element_count,inputs=[edges,geometry.elements,
        geometry.facets,geometry.starts,geometry.origins,geometry.lower,geometry.upper,geometry.spans,
        geometry.minimum_span,geometry.status],device=geometry.device)
    if geometry.periodic_seams is not None:
        from ._device_periodic_contact import prepare_seams
        prepare_seams(geometry)


def full_moment(request,kernel):
    """Exact compiler radial/angular integrals, rounded once to runtime type.

    Integration by parts applies only to the kernel; the request's polynomial
    remains fixed. No physical inputs or numerical profile preparation enter.
    """
    from ..edge.kernels import KERNELS,pmul
    powers=list(request.alpha);factor=F(1)
    for axis in request.derivative:
        factor*=powers[axis];powers[axis]-=1
    if not factor or any(p<0 or p%2 for p in powers):return 0.
    a,b=(p//2 for p in powers);d=sum(powers)
    if request.profile=='viscosity_morris':
        from ._triangle_morris import full_moment as morris_full
        return float(factor)*morris_full(tuple(powers),kernel)
    angular=F(2*factorial(2*a)*factorial(2*b),4**(a+b)*factorial(a)*factorial(b)*factorial(a+b))
    divisor=1
    if request.profile in ('kernel','kernel_power5','viscosity_alpha'):
        pieces=KERNELS[kernel].pieces
        if request.profile=='viscosity_alpha':
            radial=sum((i*c*(hi**(i+d-2)-lo**(i+d-2))/F(i+d-2)
                for lo,hi,coeff in pieces for i,c in enumerate(coeff) if i and c),F(0))
            return float(factor*angular*radial)
        if request.profile=='kernel_power5':
            rows=[]
            for lo,hi,coeff in pieces:
                values=[F(1)]
                for _ in range(5):values=pmul(values,coeff)
                rows.append((lo,hi,values))
            pieces=rows;divisor=pi**4
    elif request.profile=='cone':pieces=((F(0),F(1),(F(3),F(-3))),)
    else:pieces=((F(0),F(1),(F(1),)),);divisor=1/pi
    radial=sum((c*(hi**(i+d+2)-lo**(i+d+2))/F(i+d+2)
                for lo,hi,coeff in pieces for i,c in enumerate(coeff)),F(0))
    return float(factor*angular*radial)/divisor


@lru_cache(None)
def moment_sum(precision, solid):
    api=functions(precision);real=api.real;power=api.power
    outside=solid=='outside'

    @wp.func
    def moment(h:real, occupancy:real, begin:int, end:int, pairs:wp.array2d(dtype=real),
               col:int, full:real, scale:int):
        whole=full*power(h,scale)
        total=occupancy*whole
        residual=real(0)
        for k in range(begin,end):
            term=pairs[k,col]-residual;new=total+term
            residual=(new-total)-term;total=new
        if wp.static(outside):total=whole-total
        return total
    return moment


@lru_cache(None)
def reduction(precision,requests,kernel,solid,spanning=False):
    api=functions(precision);real,vec,power=api.real,api.vec,api.power
    full=tuple(full_moment(r,kernel) for r in requests)
    winding=kernels(precision).winding
    periodic_winding=kernels(precision).periodic_winding
    moment=moment_sum(precision,solid)

    @wp.kernel(module='unique',enable_backward=False)
    def reduce(q:wp.array(dtype=vec),h:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
               cut:wp.array(dtype=vec),
               offsets:wp.array(dtype=int),pairs:wp.array2d(dtype=real),
               status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
        i=wp.tid();occupancy=real(0)
        if status[0]==0:
            if wp.static(spanning):occupancy=periodic_winding(q[i],facets,cut)
            else:occupancy=winding(q[i],facets)
        if occupancy<real(0) or occupancy>real(1):wp.atomic_max(status,0,4)
        for col in range(wp.static(len(requests))):
            total=real(wp.nan)
            if status[0]==0:
                total=moment(h[i],occupancy,offsets[i],offsets[i+1],pairs,col,
                             real(wp.static(full[col])),wp.static(requests[col].scale))
            out[i,col]=total
    return reduce
