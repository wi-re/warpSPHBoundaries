"""Shared analytic material producer with device-selected finite/general work.

The general classifier evaluates only general interactions. Its tag lets the
finite producer skip those rows, so each interaction integrates once. Keeping
these kernels separate avoids charging general clipping the finite formula's
register/shared-memory footprint. Both feed the same material contractions.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .contract import monomials

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@lru_cache(None)
def kernels(precision,degree,kernel,scalar_point=False,interval=True,bernstein=False,homogeneous=False,point_cap=False):
    from .triangle_func import functions
    from ._triangle_interval_collection import functions as collection_functions,_specialize
    from ._triangle_interval import functions as point_functions
    api=functions(precision);real,vec,Plan=api.real,api.vec,api.Plan
    if homogeneous and not bernstein:raise ValueError('homogeneous material integration requires Bernstein output')
    nm=len(monomials(2,degree));split=homogeneous or (interval and (degree>3 or (kernel in ('cubic','w2','w4','w6') and degree>0)))
    interval_api=collection_functions(precision,degree,kernel)
    interval_eligible,interval_accumulate=interval_api.eligible,interval_api.accumulate
    point_api=point_functions(precision);point_edge,point_moments=point_api.edge,point_api.moments
    from ._triangle_material_reference import functions as reference_functions
    reference=reference_functions(precision,degree,bernstein,kernel=kernel,point_cap=point_cap).integrate if kernel in ('cubic','w2','w4','w6') else point_edge
    query_reference=reference_functions(precision,degree,False,True,kernel,point_cap=point_cap).integrate if kernel in ('cubic','w2','w4','w6') else point_edge

    @wp.func
    @_specialize(f'{kernel}_{degree}_{int(scalar_point)}')
    def finite_interaction(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                           pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                           moments:wp.array2d(dtype=real),row:int,slot:int):
        qi=pq[row];e=pe[row];h=supports[qi];x=queries[qi]-shifts[row]
        moments[slot,wp.static(nm)]=real(0)
        if wp.static(scalar_point):
            total=point_moments()
            for face in range(starts[e],starts[e+1]):
                a=(facets[face,0]-x)/h;b=(facets[face,1]-x)/h
                total=total+point_edge(a,b)
            for column in range(wp.static(nm)):moments[slot,column]=total[column]
        else:
            ux=(vertices[e,1,0]-vertices[e,0,0])/h;uy=(vertices[e,1,1]-vertices[e,0,1])/h
            vx=(vertices[e,2,0]-vertices[e,0,0])/h;vy=(vertices[e,2,1]-vertices[e,0,1])/h
            scale=wp.max(wp.max(wp.abs(ux),wp.abs(uy)),wp.max(wp.abs(vx),wp.abs(vy)))
            u=vec(ux/scale,uy/scale,real(0));v=vec(vx/scale,vy/scale,real(0));det=u[0]*v[1]-u[1]*v[0]
            px=(x[0]-vertices[e,0,0])/h;py=(x[1]-vertices[e,0,1])/h
            l1=(v[1]*px-v[0]*py)/(det*scale);l2=(-u[1]*px+u[0]*py)/(det*scale)
            for column in range(wp.static(nm)):moments[slot,column]=real(0)
            for face in range(3):
                i=face;j=(face+1)%3
                if det<real(0):i=2-i;j=2-j
                up=vec(-l1,-l2,real(0));uq=up
                if i==1:up[0]=up[0]+real(1)
                if i==2:up[1]=up[1]+real(1)
                if j==1:uq[0]=uq[0]+real(1)
                if j==2:uq[1]=uq[1]+real(1)
                a=(facets[starts[e]+face,0]-x)/h;b=(facets[starts[e]+face,1]-x)/h
                interval_accumulate(a,b,up,uq,moments,slot)
            moments[slot,wp.static(nm)]=real(1)

    @wp.kernel(module='unique',enable_backward=False)
    def integrate(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                  pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                  work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),values:wp.array2d(dtype=real),vertices:wp.array3d(dtype=real),
                  live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int):
        slot=wp.tid();row=first+slot
        if row<pq.shape[0] and wp.int64(row)<live[0] and status[0]==0:
            moments[slot,wp.static(nm)]=real(0)
            use_interval=bool(False)
            if wp.static(interval and not homogeneous):
                qi=pq[row];e=pe[row];h=supports[qi];x=queries[qi]-shifts[row]
                use_interval=h>real(0) and wp.isfinite(h) and wp.isfinite(x[0]) and wp.isfinite(x[1])
                for face in range(starts[e],starts[e+1]):
                    a=(facets[face,0]-x)/h;b=(facets[face,1]-x)/h
                    use_interval=use_interval and interval_eligible(a,b)
            if wp.static(kernel in ('cubic','w2','w4','w6') and split and not homogeneous):
                if use_interval:
                    # Finite-edge moments are homogeneous about the query.
                    # Their material translation has the same coordinate-domain
                    # bound as clipped moments; geometry eligibility alone does
                    # not bound the powers for exterior queries.
                    a=vec(vertices[e,0,0],vertices[e,0,1],real(0));b=vec(vertices[e,1,0],vertices[e,1,1],real(0));c=vec(vertices[e,2,0],vertices[e,2,1],real(0))
                    a=(a-x)/h;b=(b-x)/h;c=(c-x)/h
                    u=b-a;v=c-a;det=u[0]*v[1]-u[1]*v[0]
                    l1=(-v[1]*a[0]+v[0]*a[1])/det;l2=(u[1]*a[0]-u[0]*a[1])/det
                    l0=real(1)-l1-l2;center=real(1)/real(3)
                    use_interval=wp.abs(l0-center)<=real(1) and wp.abs(l1-center)<=real(1) and wp.abs(l2-center)<=real(1)
            if use_interval:
                if wp.static(split):moments[slot,wp.static(nm)]=real(1)
                else:finite_interaction(queries,supports,facets,starts,pq,pe,shifts,vertices,moments,row,slot)
            elif wp.static(kernel in ('cubic','w2','w4','w6') and split):
                moments[slot,wp.static(nm)]=real(2)
            else:
                # The view excludes the coordinate tag: the established generic
                # output loop and its register footprint are unchanged.
                api.interaction_row(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,values,row,slot)

    @wp.kernel(module='unique',enable_backward=False)
    def finite_integrate(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                         pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                         work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int):
        slot=wp.tid();row=first+slot
        if row<pq.shape[0] and wp.int64(row)<live[0] and status[0]==0 and moments[slot,wp.static(nm)]==real(1):
            finite_interaction(queries,supports,facets,starts,pq,pe,shifts,vertices,moments,row,slot)

    @wp.kernel(module='unique',enable_backward=False)
    def reference_integrate(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                         pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                         work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int,series:wp.array2d(dtype=real)):
        slot=wp.tid();row=first+slot
        if wp.static(kernel in ('cubic','w2','w4','w6')):
            if row<pq.shape[0] and wp.int64(row)<live[0] and status[0]==0 and moments[slot,wp.static(nm)]==real(2):
                e=pe[row];qi=pq[row];x=queries[qi]-shifts[row];h=supports[qi]
                a=vec(vertices[e,0,0],vertices[e,0,1],real(0));b=vec(vertices[e,1,0],vertices[e,1,1],real(0));c=vec(vertices[e,2,0],vertices[e,2,1],real(0))
                a=(a-x)/h;b=(b-x)/h;c=(c-x)/h
                u=b-a;v=c-a;det=u[0]*v[1]-u[1]*v[0]
                l1=(-v[1]*a[0]+v[0]*a[1])/det;l2=(u[1]*a[0]-u[0]*a[1])/det
                # Translation powers in the centered contraction cannot grow
                # with degree while every shift component has magnitude <=1.
                l0=real(1)-l1-l2;center=real(1)/real(3)
                if wp.static(homogeneous):reference(a,b,c,work,moments,slot,series)
                elif wp.abs(l0-center)<=real(1) and wp.abs(l1-center)<=real(1) and wp.abs(l2-center)<=real(1):
                    query_reference(a,b,c,work,moments,slot,series)
                elif wp.static(kernel=='w6'):
                    # Keep exterior Bernstein transport's shared cache and
                    # register footprint out of the common query-chart kernel.
                    # This transient tag uses the existing coordinate slot.
                    moments[slot,wp.static(nm)]=real(6)
                else:reference(a,b,c,work,moments,slot,series)

    @wp.kernel(module='unique',enable_backward=False)
    def exterior_integrate(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                         pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
                         work:wp.array2d(dtype=real),moments:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int,series:wp.array2d(dtype=real)):
        slot=wp.tid();row=first+slot
        if wp.static(kernel=='w6'):
            if row<pq.shape[0] and wp.int64(row)<live[0] and status[0]==0 and moments[slot,wp.static(nm)]==real(6):
                e=pe[row];qi=pq[row];x=queries[qi]-shifts[row];h=supports[qi]
                a=vec(vertices[e,0,0],vertices[e,0,1],real(0));b=vec(vertices[e,1,0],vertices[e,1,1],real(0));c=vec(vertices[e,2,0],vertices[e,2,1],real(0))
                reference((a-x)/h,(b-x)/h,(c-x)/h,work,moments,slot,series)

    def prepare_series(device):
        from ._triangle_material_cap import device_series
        return device_series(precision,kernel,degree,device,degree==1 or point_cap)

    block=128 if precision=='float64' else 256
    return SimpleNamespace(integrate=integrate,prepare_series=prepare_series,finite_integrate=finite_integrate if split and not homogeneous else None,
                           reference_integrate=reference_integrate if kernel in ('cubic','w2','w4','w6') and split else None,
                           exterior_integrate=exterior_integrate if kernel=='w6' and split and not homogeneous else None,
                           block_dim=256 if split else block,finite_block_dim=block,reference_block_dim=64,
                           workspace_columns=2*nm if kernel in ('cubic','w2','w4','w6') and split else None)
