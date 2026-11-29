"""Warp scalar evaluation of the exactly collected triangle plan."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .wp_func import functions as common_functions

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


def bind_plan(api, arrays, device):
    """Bind the exact compiler tables to selected-type Warp arrays."""
    from ._static_array import static_array

    plan = api.Plan()
    real_names = ('data','radii','unique_radii','factors','interior_limit')
    widths = {'meta':3,'groups':4,'families':4,'radius_modes':2,'primitives':4,'terms':2}
    for name,value in arrays.items():
        array = static_array(value,dtype=api.real if name in real_names else int,device=device)
        if name in widths:
            array = array.reshape((len(value),widths[name]))
        setattr(plan,name,array)
    plan.compact = 0
    plan.slots = wp.empty((0,3),dtype=int,device=device)
    return plan


def power5_optimization_level(precision,kernel,request):
    # CUDA O3 schedules this large analytic specialization past the
    # register limit. O2 keeps all four consumer kernels register-local.
    if (precision=='float64' and kernel=='w6' and request.profile=='kernel_power5'
            and request.alpha==(0,0) and not request.derivative):
        return 2
    return None


@lru_cache(None)
def functions(precision, power5_requests=(), kernel='w2', boundary_edges=False, local_outputs=0,
              local_routes=(),local_requests=(),local_ordinary=False,local_plan_columns=(),power5_ptx_tuning=False):
    has_power5=bool(power5_requests)
    bounded_ordinary=local_ordinary or bool(local_plan_columns)
    local_power5=has_power5 and (local_ordinary or all(r.profile=='kernel_power5' for r in power5_requests))
    if has_power5:
        from ._triangle_power5_terms import (
            conditioned_cross_scalar,conditioned_ninth_min_two,functions as powered_functions)
        # Bound local lifetimes by the actual weight degree and derivative
        # order. A small requested bundle does not instantiate other degrees.
        families={}
        completely_powered=all(r.profile=='kernel_power5' for r in power5_requests)
        for col,r in enumerate(power5_requests):
            if r.profile=='kernel_power5':
                key=(0,0 if not r.derivative else 1) if not sum(r.alpha) else (sum(r.alpha),len(r.derivative))
                if (kernel=='w6' or completely_powered or bounded_ordinary) and not boundary_edges and not sum(r.alpha):
                    key=(0,len(r.derivative))
                if precision=='float64' and kernel=='w6' and not boundary_edges and sum(r.alpha)==1 and len(r.derivative)==2:
                    # Only requests with this factor consume the lower-order
                    # field trace in the clipped boundary chart.
                    key=(1,2,r.alpha[min(r.derivative)])
                if not boundary_edges and (conditioned_cross_scalar(precision,kernel,r)
                                           or conditioned_ninth_min_two(precision,kernel,r)):
                    # Share conditioned traces without changing the
                    # established producer for the other weights.
                    key=(sum(r.alpha),0,1)
                if (not boundary_edges and precision=='float32' and kernel=='w2'
                        and sum(r.alpha)==7 and min(r.alpha)==0 and not r.derivative):
                    key=(7,0,1)
                if (not boundary_edges and precision=='float32' and kernel=='cubic'
                        and sum(r.alpha)==9 and min(r.alpha)==2 and not r.derivative):
                    key=(9,0,2)
                if (not boundary_edges and precision=='float32' and kernel in ('w2','cubic')
                        and sum(r.alpha)==8 and min(r.alpha)==0 and not r.derivative):
                    key=(8,0,2)
                if (not boundary_edges and precision=='float32' and kernel in ('w2','w4','w6')
                        and sum(r.alpha)==9 and min(r.alpha)==0 and not r.derivative):
                    key=(9,0,2)
                if (not boundary_edges and precision=='float32' and kernel=='cubic'
                        and sum(r.alpha)==7 and min(r.alpha)==0 and not r.derivative):
                    key=(7,0,2)
                if (not boundary_edges and precision=='float32' and kernel=='cubic'
                        and sum(r.alpha)==9 and min(r.alpha)==0 and not r.derivative):
                    key=(9,0,3)
                families.setdefault(key,[]).append(col)
        groups=tuple(tuple(cols) for key,cols in sorted(families.items()))
        first_columns=groups[0]
        powered_element=powered_functions(precision,power5_requests,kernel,first_columns,compact_edge=boundary_edges).element
    ordinary_map=tuple(-1 if r.profile=='kernel_power5' else sum(x.profile!='kernel_power5' for x in power5_requests[:i]) for i,r in enumerate(power5_requests))
    common = common_functions(precision)
    real, vec, power = common.real, common.vec, common.power
    poly = wp.types.vector(length=12, dtype=real)
    c6_viscosity_fp32 = precision=='float32' and kernel=='w6' and any(
        req.profile in ('viscosity_alpha','viscosity_morris') for req in local_requests)
    remainder_terms = 192 if precision == 'float32' else 384

    @wp.func_native('return ::fmaf(a,b,c);' if precision == 'float32' else 'return ::fma(a,b,c);')
    def multiply_add(a: real, b: real, c: real) -> real: ...

    @wp.func
    def log_one_plus(x: real):
        u=real(1.0)+x
        result=x
        if u!=real(1.0):result=wp.log(u)*x/(u-real(1.0))
        return result

    @wp.func
    def log_radius_ratio(lo: real, hi: real, c2: real):
        delta=(hi-lo)*(hi+lo)
        value=real(0.0)
        # Form 1+x with x>=0. The reverse endpoint ordering can otherwise
        # round x to -1 near a vertex even when both radii are positive.
        if delta>=real(0.0):value=real(.5)*log_one_plus(delta/(lo*lo+c2))
        else:value=-real(.5)*log_one_plus(-delta/(hi*hi+c2))
        return value

    @wp.struct
    class Plan:
        compact: int
        slots: wp.array2d(dtype=int)
        meta: wp.array2d(dtype=int)
        data: wp.array(dtype=real)
        rows: wp.array(dtype=int)
        families: wp.array2d(dtype=int)
        family_groups: wp.array(dtype=int)
        family_offsets: wp.array(dtype=int)
        groups: wp.array2d(dtype=int)
        radii: wp.array(dtype=real)
        unique_radii: wp.array(dtype=real)
        radius_groups: wp.array(dtype=int)
        radius_offsets: wp.array(dtype=int)
        radius_modes: wp.array2d(dtype=int)
        primitives: wp.array2d(dtype=int)
        interior_start: wp.array(dtype=int)
        interior_limit: wp.array(dtype=real)
        terms: wp.array2d(dtype=int)
        factors: wp.array(dtype=real)
        offsets: wp.array(dtype=int)

    @wp.struct
    class PreparedLine:
        lo: real
        hi: real
        off: vec
        c2: real
        rl: real
        ru: real
        tail_l: real
        tail_u: real
        log_l: real
        log_u: real

    @wp.func
    def use_log_remainder(s: real,r: real,c2: real):
        # The C6 viscosity polynomial has large alternating coefficients in
        # t² at shallow edge heights. Use Q(r,c²) where both c² and c²/r²
        # are small, so its powers of c² remain rapidly decreasing.
        return (r>=real(.5) and wp.abs(s)<=real(.95)*r
                and (wp.static(not c6_viscosity_fp32) or c2>real(.25) or s*s<=c2))

    @wp.func
    def log_tail(s: real,r: real):
        # One elementary-log remainder per edge/radius endpoint. All profile
        # orders share it, as in native/_polygon_code.py's log_remainders.
        # K=16 covers the supported degree-nine primitives; lower orders are
        # recovered by a finite polynomial, not another long evaluation.
        t=s/r
        v=t*t
        value=real(0)
        for kk in range(wp.static(remainder_terms)):
            k=wp.static(remainder_terms)-1-kk
            value=multiply_add(value,v,real(1.0)/real(2*(16+k)+1))
        return power(t,33)*value

    @wp.func
    def prepare_line(R: real,lower: real,upper: real,offset: vec,mode: int):
        line=PreparedLine()
        line.lo=lower;line.hi=upper;line.off=offset
        if R>real(0.0):
            line.lo=lower/R;line.hi=upper/R;line.off=offset/R
        line.c2=wp.dot(line.off,line.off)
        if R>real(0.0):
            cut=wp.sqrt(wp.max(real(0.0),(real(1.0)-wp.sqrt(line.c2))*(real(1.0)+wp.sqrt(line.c2))))
            line.lo=wp.max(line.lo,-cut);line.hi=wp.min(line.hi,cut)
            if line.c2>=real(1.0):line.hi=line.lo
        if line.hi>line.lo and mode>0:
            line.rl=wp.sqrt(line.lo*line.lo+line.c2)
            line.ru=wp.sqrt(line.hi*line.hi+line.c2)
            if line.c2>real(0.0) and mode>1:
                c=wp.sqrt(line.c2)
                if use_log_remainder(line.lo,line.rl,line.c2):
                    line.tail_l=log_tail(line.lo,line.rl)
                else:
                    line.log_l=common.asinh(line.lo/c)
                if use_log_remainder(line.hi,line.ru,line.c2):
                    line.tail_u=log_tail(line.hi,line.ru)
                else:
                    line.log_u=common.asinh(line.hi/c)
        return line

    @wp.func
    def polynomial(plan: Plan, index: int, x: real, y: real):
        offset = plan.meta[index, 0]
        nr = plan.meta[index, 1]
        value = real(0.0)
        for ir in range(nr+1):
            r = nr-ir
            # Missing high powers start from exact zero. Missing low powers
            # retain their original multiply-by-y steps, without table loads.
            descriptor = plan.rows[offset+r]
            first = descriptor & 1048575
            lo = (descriptor >> 20) & 31
            count = (descriptor >> 25) & 31
            row = real(0.0)
            for ic in range(count):
                row = multiply_add(row,y,plan.data[first+count-1-ic])
            for ic in range(lo):
                row = row*y
            value = multiply_add(value,x,row)
        return value

    @wp.func
    def anchored_polynomial(plan: Plan, index: int, x: real, y: real):
        # For two outer endpoints, Q(1,c²) is the same integration
        # constant. Omit its row before rounding either endpoint; no new
        # coefficient table or alternative integral is required.
        offset = plan.meta[index, 0]
        nr = plan.meta[index, 1]
        value = real(0.0)
        for ir in range(nr):
            r = nr-ir
            # Missing high powers start from exact zero. Missing low powers
            # retain their original multiply-by-y steps, without table loads.
            descriptor = plan.rows[offset+r]
            first = descriptor & 1048575
            lo = (descriptor >> 20) & 31
            count = (descriptor >> 25) & 31
            row = real(0.0)
            for ic in range(count):
                row = multiply_add(row,y,plan.data[first+count-1-ic])
            for ic in range(lo):
                row = row*y
            value = multiply_add(value,x,row)
        return value*x

    @wp.func
    def endpoint_q(plan: Plan, index: int, j: int, r: real, c2: real):
        x = r
        y = c2
        i = index
        if r >= real(.5):
            i = i+1
            x = real(1.0)-r
            if j % 2 != 0 and c2 >= real(.5):
                i = i+1
                y = real(1.0)-c2
        return polynomial(plan, i, x, y)

    @wp.func
    def endpoint(plan: Plan, prim: int, j: int, s: real, r: real, c2: real, tail: real, logarithm: real):
        qi = plan.primitives[prim, 0]
        value = real(0.0)
        if j % 2 == 0:
            ci = plan.primitives[prim, 1]
            y = c2
            if c2 >= real(.5):
                ci = ci+1
                y = real(1.0)-c2
            c = polynomial(plan, ci, real(0.0), y)
            if c2>real(0) and use_log_remainder(s,r,c2):
                hi = plan.primitives[prim, 2]
                K = plan.primitives[prim, 3]
                t = s/r
                v = t*t
                low = real(0.0)
                for kk in range(16-K):
                    k=15-kk
                    low=multiply_add(low,v,real(1.0)/real(2*k+1))
                remainder=multiply_add(power(t,2*K+1),low,tail)
                value = multiply_add(c,remainder,t*polynomial(plan, hi, real(1.0)-r, v))
            else:
                value = s*endpoint_q(plan,qi,j,r,c2)
                if c2 > real(0.0) and c != real(0.0):
                    value = multiply_add(c,logarithm,value)
        else:
            value = endpoint_q(plan,qi,j,r,c2)
        return value

    @wp.func
    def line(plan: Plan, group: int, tangent: vec, prepared: PreparedLine, integrals: poly):
        lo=prepared.lo
        hi=prepared.hi
        off=prepared.off
        c2=prepared.c2
        value = real(0.0)
        if hi > lo:
            if plan.groups[group, 3] == 1:
                value=integrals[0]
            else:
                coefficients = poly()
                coefficients[0] = real(1.0)
                degree = int(0)
                for axis in range(2):
                    for k in range(plan.groups[group, axis]):
                        # Fixed component indices let the compiler scalarize
                        # this small recurrence instead of addressing a stack array.
                        for jj in range(12):
                            j = 11-jj
                            if j <= degree+1:
                                v = real(0.0)
                                if j > 0:
                                    v = coefficients[j-1]*tangent[axis]
                                if j <= degree:
                                    v = v+coefficients[j]*off[axis]
                                coefficients[j] = v
                        degree = degree+1
                rl = prepared.rl
                ru = prepared.ru
                residual = real(0.0)
                for j in range(12):
                    if j <= degree and coefficients[j] != real(0.0):
                        term = coefficients[j]*integrals[j]
                        new = value+term
                        if wp.abs(value) >= wp.abs(term):residual = residual+((value-new)+term)
                        else:residual = residual+((term-new)+value)
                        value = new
                value = value+residual
        return value

    @wp.func
    def element(query: vec, h: real, facets: wp.array2d(dtype=vec), first: int, last: int,
                plan: Plan, work: wp.array2d(dtype=real), row: int):
        interior=plan.interior_limit[0]>real(0.0) and wp.static(not boundary_edges)
        for face in range(first,last):
            p=(facets[face,0]-query)/h
            interior=interior and wp.dot(p,p)<=plan.interior_limit[0]*plan.interior_limit[0]
        begin=int(0)
        end=plan.interior_start[0]
        mode=real(0.0)
        if interior:
            begin=end
            end=plan.groups.shape[0]
            mode=real(1.0)
        for k in range(work.shape[1]):work[row,k]=real(0.0)
        work[row,work.shape[1]-1]=mode
        for face in range(first,last):
            # Recompute cheap edge coordinates once before its radius loop;
            # no dynamically indexed per-edge matrices survive the interaction.
            p=(facets[face,0]-query)/h
            q=(facets[face,1]-query)/h
            # The edge direction does not depend on the query. Derive its
            # height from the nearer endpoint and reconstruct the normal
            # offset, avoiding subtraction of almost parallel vectors.
            tangent=wp.normalize(facets[face,1]-facets[face,0])
            lower=multiply_add(tangent[0],p[0],tangent[1]*p[1])
            upper=multiply_add(tangent[0],q[0],tangent[1]*q[1])
            base=p
            if wp.dot(q,q)<wp.dot(p,p):base=q
            height=multiply_add(tangent[1],base[0],-tangent[0]*base[1])
            off=vec(height*tangent[1],-height*tangent[0],real(0))
            for radius in range(plan.unique_radii.shape[0]):
                prepared=prepare_line(plan.unique_radii[radius],lower,upper,off,plan.radius_modes[radius,int(mode)])
                for f in range(plan.radius_offsets[radius],plan.radius_offsets[radius+1]):
                    family=plan.radius_groups[f]
                    if (plan.families[family,3]==int(mode) or plan.families[family,3]==2) and (wp.static(not boundary_edges) or plan.unique_radii[radius]>real(0.0)):
                        integrals=poly()
                        if prepared.hi>prepared.lo:
                            if plan.families[family,2]!=0:
                                c=wp.sqrt(prepared.c2)
                                if c>real(0.0):
                                    integrals[0]=wp.atan2(c*(prepared.hi-prepared.lo),prepared.c2+prepared.lo*prepared.hi)/c
                                    if plan.families[family,2]==2:
                                        integrals[1]=log_radius_ratio(prepared.lo,prepared.hi,prepared.c2)
                                        for j in range(2,12):
                                            if j<=plan.families[family,1]:
                                                integrals[j]=(power(prepared.hi,j-1)-power(prepared.lo,j-1))/real(j-1)-prepared.c2*integrals[j-2]
                                elif plan.families[family,2]==2:
                                    # The homogeneous flux is removable at an
                                    # origin-crossing edge: coefficients of J0
                                    # and J1 vanish exactly when the offset is 0.
                                    for j in range(2,12):
                                        if j<=plan.families[family,1]:
                                            integrals[j]=(power(prepared.hi,j-1)-power(prepared.lo,j-1))/real(j-1)
                            else:
                                for j in range(12):
                                    if j<=plan.families[family,1]:
                                        prim=plan.families[family,0]+j
                                        if j%2!=0 and prepared.rl>=real(.5) and prepared.ru>=real(.5):
                                            qi=plan.primitives[prim,0]+1;cy=prepared.c2
                                            if prepared.c2>=real(.5):qi=qi+1;cy=real(1)-prepared.c2
                                            integrals[j]=anchored_polynomial(plan,qi,real(1)-prepared.ru,cy)-anchored_polynomial(plan,qi,real(1)-prepared.rl,cy)
                                        else:
                                            integrals[j]=endpoint(plan,prim,j,prepared.hi,prepared.ru,prepared.c2,prepared.tail_u,prepared.log_u)-endpoint(plan,prim,j,prepared.lo,prepared.rl,prepared.c2,prepared.tail_l,prepared.log_l)
                        for g in range(plan.family_offsets[family],plan.family_offsets[family+1]):
                            group=plan.family_groups[g]
                            integral=line(plan,group,tangent,prepared,integrals)
                            if plan.compact==0:
                                work[row,3*group]=work[row,3*group]+tangent[1]*integral
                                work[row,3*group+1]=work[row,3*group+1]-tangent[0]*integral
                                work[row,3*group+2]=work[row,3*group+2]+height*integral
                            else:
                                for axis in range(3):
                                    slot=plan.slots[group,axis]
                                    if slot>=0:
                                        if axis==0:work[row,slot]=work[row,slot]+tangent[1]*integral
                                        if axis==1:work[row,slot]=work[row,slot]-tangent[0]*integral
                                        if axis==2:work[row,slot]=work[row,slot]+height*integral

    direct_values=wp.types.vector(length=max(1,local_outputs),dtype=real)
    has_morris=any(r.profile=='viscosity_morris' for r in local_requests)
    first_morris=next((i for i,r in enumerate(local_requests) if r.profile=='viscosity_morris'),local_outputs)
    morris=None
    if has_morris:
        from ._triangle_morris import functions as morris_functions
        morris=morris_functions(precision,local_requests,kernel,boundary_edges)

    @wp.func
    def direct_edge(p: vec, q: vec, tangent: vec, plan: Plan, mode: real,
                    totals: direct_values, correction: direct_values, column_limit: int, height: real):
        lower=multiply_add(tangent[0],p[0],tangent[1]*p[1])
        upper=multiply_add(tangent[0],q[0],tangent[1]*q[1])
        off=vec(height*tangent[1],-height*tangent[0],real(0))
        if wp.static(has_morris):
            if column_limit>wp.static(first_morris):
                extra=morris.edge(lower,upper,height,tangent,off)
                for col in range(wp.static(local_outputs)):
                    if wp.static(col)<column_limit:
                        totals[wp.static(col)]+=extra[wp.static(col)]
        for radius in range(plan.unique_radii.shape[0]):
            prepared=prepare_line(plan.unique_radii[radius],lower,upper,off,plan.radius_modes[radius,int(mode)])
            for f in range(plan.radius_offsets[radius],plan.radius_offsets[radius+1]):
                family=plan.radius_groups[f]
                if (plan.families[family,3]==int(mode) or plan.families[family,3]==2) and (wp.static(not boundary_edges) or plan.unique_radii[radius]>real(0.0)):
                    integrals=poly()
                    if prepared.hi>prepared.lo:
                        if plan.families[family,2]!=0:
                            c=wp.sqrt(prepared.c2)
                            if c>real(0.0):
                                integrals[0]=wp.atan2(c*(prepared.hi-prepared.lo),prepared.c2+prepared.lo*prepared.hi)/c
                                if plan.families[family,2]==2:
                                    integrals[1]=log_radius_ratio(prepared.lo,prepared.hi,prepared.c2)
                                    for j in range(2,12):
                                        if j<=plan.families[family,1]:
                                            integrals[j]=(power(prepared.hi,j-1)-power(prepared.lo,j-1))/real(j-1)-prepared.c2*integrals[j-2]
                            elif plan.families[family,2]==2:
                                # The homogeneous flux is removable at an
                                # origin-crossing edge: coefficients of J0
                                # and J1 vanish exactly when the offset is 0.
                                for j in range(2,12):
                                    if j<=plan.families[family,1]:
                                        integrals[j]=(power(prepared.hi,j-1)-power(prepared.lo,j-1))/real(j-1)
                        else:
                            for j in range(12):
                                if j<=plan.families[family,1]:
                                    prim=plan.families[family,0]+j
                                    if j%2!=0 and prepared.rl>=real(.5) and prepared.ru>=real(.5):
                                        qi=plan.primitives[prim,0]+1;cy=prepared.c2
                                        if prepared.c2>=real(.5):qi=qi+1;cy=real(1)-prepared.c2
                                        integrals[j]=anchored_polynomial(plan,qi,real(1)-prepared.ru,cy)-anchored_polynomial(plan,qi,real(1)-prepared.rl,cy)
                                    else:
                                        integrals[j]=endpoint(plan,prim,j,prepared.hi,prepared.ru,prepared.c2,prepared.tail_u,prepared.log_u)-endpoint(plan,prim,j,prepared.lo,prepared.rl,prepared.c2,prepared.tail_l,prepared.log_l)
                    for g in range(plan.family_offsets[family],plan.family_offsets[family+1]):
                        group=plan.family_groups[g]
                        integral=line(plan,group,tangent,prepared,integrals)
                        # Compiler integer routes contract each shared
                        # primitive directly into live requested outputs.
                        for route in range(wp.static(len(local_routes))):
                            if wp.static(local_routes[route][1])<column_limit and group==wp.static(local_routes[route][0]) and int(mode)==wp.static(local_routes[route][4]):
                                col=wp.static(local_routes[route][1])
                                axis=wp.static(local_routes[route][2])
                                component=height
                                if wp.static(local_routes[route][2]==0):component=tangent[1]
                                if wp.static(local_routes[route][2]==1):component=-tangent[0]
                                value=plan.factors[wp.static(local_routes[route][3])]*integral*component
                                if wp.static(precision=='float32'):
                                    value=value-correction[wp.static(local_routes[route][1])]
                                    updated=totals[wp.static(local_routes[route][1])]+value
                                    correction[wp.static(local_routes[route][1])]=(updated-totals[wp.static(local_routes[route][1])])-value
                                    totals[wp.static(local_routes[route][1])]=updated
                                else:
                                    totals[wp.static(local_routes[route][1])]+=value
        return totals,correction

    @wp.func
    def direct_element(query: vec, h: real, facets: wp.array2d(dtype=vec), first: int, last: int, plan: Plan):
        totals=direct_values()
        correction=direct_values()
        mode=real(0.0)
        interior=plan.interior_limit[0]>real(0) and wp.static(not boundary_edges)
        for face in range(first,last):
            v=(facets[face,0]-query)/h
            interior=interior and wp.dot(v,v)<=plan.interior_limit[0]*plan.interior_limit[0]
        if interior:mode=real(1)
        for face in range(first,last):
            p=(facets[face,0]-query)/h
            q=(facets[face,1]-query)/h
            tangent=wp.normalize(facets[face,1]-facets[face,0])
            base=p
            if wp.dot(q,q)<wp.dot(p,p):base=q
            height=multiply_add(tangent[1],base[0],-tangent[0]*base[1])
            totals,correction=direct_edge(p,q,tangent,plan,mode,totals,correction,wp.static(local_outputs),height)
        return totals

    @wp.func
    def output(plan: Plan, work: wp.array2d(dtype=real), row: int, column: int):
        total = real(0.0)
        residual = real(0.0)
        col=column
        if work[row,work.shape[1]-1]>real(.5):col=column+(plan.offsets.shape[0]-1)//2
        for k in range(plan.offsets[col], plan.offsets[col+1]):
            slot=3*plan.terms[k,0]+plan.terms[k,1]
            if plan.compact!=0:slot=plan.slots[plan.terms[k,0],plan.terms[k,1]]
            term = plan.factors[k]*work[row,slot]
            new = total+term
            if wp.abs(total) >= wp.abs(term):residual = residual+((total-new)+term)
            else:residual = residual+((term-new)+total)
            total = new
        return total+residual

    @wp.func
    def classify(query: vec, h: real, facets: wp.array2d(dtype=vec), first: int, last: int):
        valid=int(-1)
        if h > real(0.0) and wp.isfinite(h) and wp.isfinite(query[0]) and wp.isfinite(query[1]):
            inside=bool(True)
            distance=real(wp.inf)
            for face in range(first,last):
                a=(facets[face,0]-query)/h
                b=(facets[face,1]-query)/h
                edge=b-a
                inside=inside and edge[0]*(-a[1])-edge[1]*(-a[0])>=real(0.0)
                t=wp.clamp(-wp.dot(a,edge)/wp.dot(edge,edge),real(0.0),real(1.0))
                nearest=a+t*edge
                distance=wp.min(distance,wp.dot(nearest,nearest))
            valid=1
            if (wp.static(boundary_edges) or not inside) and distance>=real(1.0):valid=0
        return valid

    @wp.func
    def powered_row(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
                      facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                      pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                      scales: wp.array(dtype=int),out: wp.array2d(dtype=real),row: int,target: int,valid: int):
        if wp.static(has_power5):
            if valid==1:
                qi=pq[row];ei=pe[row]
                powered_element(queries[qi]-shifts[row],supports[qi],facets,starts[ei],starts[ei+1],out,target)
            for col in range(wp.static(len(power5_requests))):
                if wp.static(col in first_columns):
                    if valid==1:out[target,col]*=power(supports[pq[row]],scales[col])
                    else:out[target,col]=real(0) if valid==0 else real(wp.nan)

    @wp.func
    def edge_row(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
                 facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                 pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                 plan: Plan, work: wp.array2d(dtype=real), row: int, target: int):
        qi=pq[row];ei=pe[row];h=supports[qi];x=queries[qi]-shifts[row]
        valid=classify(x,h,facets,starts[ei],starts[ei+1])
        if valid==1:
            element(x,h,facets,starts[ei],starts[ei+1],plan,work,target)
        else:
            for col in range(work.shape[1]):
                work[target,col]=real(0) if valid==0 else real(wp.nan)
        return valid

    @wp.func
    def interaction_row(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), row: int, target: int):
        valid=int(0)
        if wp.static(local_power5):valid=classify(queries[pq[row]]-shifts[row],supports[pq[row]],facets,starts[pe[row]],starts[pe[row]+1])
        else:
            valid=edge_row(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,target)
            for col in range(out.shape[1]):
                if wp.static(not has_power5):
                    value=real(0)
                    if valid==1:value=output(plan,work,target,col)*power(supports[pq[row]],scales[col])
                    elif valid<0:value=real(wp.nan)
                    out[target,col]=value
            if wp.static(has_power5):
                for col in range(wp.static(len(power5_requests))):
                    if wp.static(ordinary_map[col]>=0):
                        value=real(0)
                        if valid==1:value=output(plan,work,target,wp.static(ordinary_map[col]))*power(supports[pq[row]],scales[col])
                        elif valid<0:value=real(wp.nan)
                        out[target,col]=value
        if wp.static(has_power5):powered_row(queries,supports,facets,starts,pq,pe,shifts,scales,out,row,target,valid)

    @wp.func
    def interaction(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
                    facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                    pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                    plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), row: int):
        interaction_row(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,out,row,row)

    collected_options=None
    if power5_ptx_tuning and has_power5 and completely_powered and not boundary_edges:
        level=power5_optimization_level(precision,kernel,power5_requests[first_columns[0]])
        if level is not None:
            collected_options={'enable_backward':False,'fuse_fp':False,'optimization_level':level}

    @wp.kernel(module='unique' if has_power5 or local_outputs else None,enable_backward=False,
               module_options=collected_options)
    def batch(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,out,wp.tid())

    # A collected mixed request can repeat an ordinary column or interleave it
    # with a powered column. Use the same output-to-local mapping as planned_raw.
    pair_columns = local_plan_columns or tuple(
        (col, col) for col in range(local_outputs) if not has_power5 or ordinary_map[col] >= 0)

    @wp.kernel(module='unique' if has_power5 or local_outputs else None,enable_backward=False,
               module_options=collected_options)
    def batch_resident(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), live: wp.array(dtype=wp.int64), status: wp.array(dtype=int)):
        worker=wp.tid()
        for row in range(worker,out.shape[0],work.shape[0]):
            valid=int(0)
            if status[0]!=0:valid=-1
            elif wp.int64(row)<live[0]:
                if wp.static(local_power5 or local_outputs>0):valid=classify(queries[pq[row]]-shifts[row],supports[pq[row]],facets,starts[pe[row]],starts[pe[row]+1])
                else:valid=edge_row(queries,supports,facets,starts,pq,pe,shifts,plan,work,row,worker)
            if wp.static(local_outputs>0):
                if valid==1:
                    values=direct_element(queries[pq[row]]-shifts[row],supports[pq[row]],facets,starts[pe[row]],starts[pe[row]+1],plan)
                    for j in range(wp.static(len(pair_columns))):
                        col=wp.static(pair_columns[j][0])
                        slot=wp.static(pair_columns[j][1])
                        out[row,col]=values[slot]*power(supports[pq[row]],scales[col])
                else:
                    for j in range(wp.static(len(pair_columns))):
                        out[row,wp.static(pair_columns[j][0])]=real(0) if valid==0 else real(wp.nan)
            elif wp.static(not local_power5):
                for col in range(out.shape[1]):
                    if wp.static(not has_power5):
                        value=real(0)
                        if valid==1:value=output(plan,work,worker,col)*power(supports[pq[row]],scales[col])
                        elif valid<0:value=real(wp.nan)
                        out[row,col]=value
                if wp.static(has_power5):
                    for col in range(wp.static(len(power5_requests))):
                        if wp.static(ordinary_map[col]>=0):
                            value=real(0)
                            if valid==1:value=output(plan,work,worker,wp.static(ordinary_map[col]))*power(supports[pq[row]],scales[col])
                            elif valid<0:value=real(wp.nan)
                            out[row,col]=value
            if wp.static(has_power5):powered_row(queries,supports,facets,starts,pq,pe,shifts,scales,out,row,row,valid)

    extra_batches=[]
    if has_power5:
        def make_extra(columns):
            specialized_element=powered_functions(precision,power5_requests,kernel,columns,compact_edge=boundary_edges).element
            @wp.kernel(module='unique',enable_backward=False)
            def extra(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                      pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),plan:Plan,scales:wp.array(dtype=int),
                      work:wp.array2d(dtype=real),out:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int)):
                worker=wp.tid()
                for row in range(worker,out.shape[0],work.shape[0]):
                    valid=int(0)
                    if status[0]!=0:valid=-1
                    elif wp.int64(row)<live[0]:valid=classify(queries[pq[row]]-shifts[row],supports[pq[row]],facets,starts[pe[row]],starts[pe[row]+1])
                    if valid==1:specialized_element(queries[pq[row]]-shifts[row],supports[pq[row]],facets,starts[pe[row]],starts[pe[row]+1],out,row)
                    for col in range(wp.static(len(power5_requests))):
                        if wp.static(col in columns):
                            if valid==1:out[row,col]*=power(supports[pq[row]],scales[col])
                            else:out[row,col]=real(0) if valid==0 else real(wp.nan)
            wp.set_module_options({'enable_backward':False,'fuse_fp':False},module=extra.module)
            return extra
        extra_batches=[make_extra(columns) for columns in groups[1:]]
    raw_powered=has_power5 and not boundary_edges and (
        completely_powered or bounded_ordinary)
    bound_degree={'w2':9,'w4':8 if precision=='float32' else 7,'w6':6,'cubic':9}[kernel]
    bound_weighted=(raw_powered and completely_powered
                    and all(sum(r.alpha)<=bound_degree for r in power5_requests))
    raw_stages=()
    raw_field_weights=()
    if raw_powered:
        def make_raw(columns,part="all"):
            ordered=tuple(power5_requests[col] for col in columns)
            requested=tuple(dict.fromkeys(ordered))
            slots=tuple(requested.index(r) for r in ordered)
            count=len(requested)
            if count==len(columns):
                values=powered_functions(precision,power5_requests,kernel,columns,part=part,local_output=True).element
            else:
                values=powered_functions(precision,requested,kernel,part=part,local_output=True).element
            accum=wp.types.vector(length=count,dtype=real)
            level=power5_optimization_level(precision,kernel,ordered[0]) if power5_ptx_tuning else None
            raw_options=None if level is None else {'enable_backward':False,'fuse_fp':False,'optimization_level':level}
            @wp.kernel(module='unique',enable_backward=False,module_options=raw_options)
            def raw(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),
                    facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                    offsets:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                    scales:wp.array(dtype=int),status:wp.array(dtype=int),out:wp.array2d(dtype=real)):
                i=wp.tid()
                if status[0]!=0:
                    for j in range(wp.static(len(columns))):
                        out[i,wp.static(columns[j])]=real(wp.nan)
                    return
                total=accum();error=accum()
                h=supports[i]
                for p in range(offsets[i],offsets[i+1]):
                    e=pe[p]
                    begin=starts[e];end=starts[e+1]
                    q=queries[i]-shifts[p]
                    cell=classify(q,h,facets,begin,end)
                    if cell<0:
                        for j in range(wp.static(len(columns))):
                            out[i,wp.static(columns[j])]=real(wp.nan)
                        return
                    if cell==1:
                        result=values(q,h,facets,begin,end,out,i)
                        for j in range(wp.static(count)):
                            if wp.static(precision=='float64' and kernel=='w6'):
                                # The FP64 C6 raw check qualifies this sum.
                                # Keeping a correction vector increased measured local storage.
                                total[j]+=result[j]
                            else:
                                value=result[j]-error[j]
                                next_sum=total[j]+value
                                error[j]=(next_sum-total[j])-value
                                total[j]=next_sum
                for j in range(wp.static(len(columns))):
                    col=wp.static(columns[j])
                    value=total[wp.static(slots[j])]*power(h,scales[col])
                    if wp.static(part in ("ninth_pure_lower","ninth_pure_upper","octic_pure_lower","octic_pure_upper")):
                        # One thread owns this query column. A regular add
                        # preserves CUDA FP32 subnormals across stages.
                        out[i,col]=out[i,col]+value
                    elif wp.static(part in ("field","septic_radial","ninth_min_two_radial","octic_pure_radial","ninth_pure_radial")):
                        out[i,col]+=value
                    else:
                        out[i,col]=value

            if raw_options is None:
                wp.set_module_options({'enable_backward':False,'fuse_fp':False},module=raw.module)
            if not bound_weighted:
                return raw,(),None,False
            entries=tuple((col,index) for index,col in enumerate(columns))
            packed=wp.types.vector(length=len(ordered),dtype=real)
            exponent=ordered[0].scale

            @wp.func
            def field_weights(query:vec,h:real,facets:wp.array2d(dtype=vec),
                              starts:wp.array(dtype=int),e:int,unused_output:wp.array2d(dtype=real)):
                first=starts[e]
                last=starts[e+1]
                cell=classify(query,h,facets,first,last)
                if cell<0:
                    return packed(real(wp.nan))
                result=packed()
                if cell==1:
                    # The local producer shares a staged signature. Its
                    # local specialization never reads or writes out.
                    unit=values(query,h,facets,first,last,unused_output,0)
                    factor=power(h,wp.static(exponent))
                    for j in range(wp.static(len(ordered))):
                        result[j]=unit[wp.static(slots[j])]*factor
                return result
            return raw,entries,field_weights,part in ("field","septic_radial","ninth_min_two_radial","octic_pure_radial","ninth_pure_radial","octic_pure_lower","octic_pure_upper")

        actions=[]
        for columns in groups:
            term=power5_requests[columns[0]]
            degree=sum(term.alpha)
            separate=3<=degree<=9 or (degree==2 and kernel in ('w4','w6','cubic'))
            separate_fp32=precision=='float32' and (
                degree==8 and kernel in ('w6','cubic') or degree==9 and kernel=='cubic')
            if precision=='float32' and kernel=='w2' and degree==7 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'septic_regular'))
                actions.append(make_raw(columns,'septic_radial'))
            elif precision=='float32' and kernel=='cubic' and degree==9 and min(term.alpha)==2 and not term.derivative:
                actions.append(make_raw(columns,'ninth_min_two_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==7)
                    if active:
                        actions.append(make_raw(active,'ninth_min_two_radial'))
            elif precision=='float32' and kernel=='w2' and degree==8 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'octic_pure_regular'))
                actions.append(make_raw(columns,'octic_pure_radial'))
            elif precision=='float32' and kernel=='cubic' and degree==8 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'octic_pure_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==8)
                    if active:
                        actions.append(make_raw(active,'octic_pure_radial'))
            elif (precision=='float32' and kernel=='w4' and degree==8 and not term.derivative
                  and any(min(power5_requests[col].alpha)==0 for col in columns)):
                actions.append(make_raw(columns,'octic_pure_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==8)
                    if active:
                        actions.append(make_raw(active,'octic_pure_lower'))
                        actions.append(make_raw(active,'octic_pure_upper'))
            elif precision=='float32' and kernel in ('w4','w6') and degree==9 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'ninth_pure_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==9)
                    if active:
                        actions.append(make_raw(active,'ninth_pure_lower'))
                        actions.append(make_raw(active,'ninth_pure_upper'))
            elif precision=='float32' and kernel=='w2' and degree==9 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'ninth_pure_regular'))
                actions.append(make_raw(columns,'ninth_pure_radial'))
            elif precision=='float32' and kernel=='cubic' and degree==7 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'septic_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==7)
                    if active:
                        actions.append(make_raw(active,'septic_radial'))
            elif precision=='float32' and kernel=='cubic' and degree==9 and min(term.alpha)==0 and not term.derivative:
                actions.append(make_raw(columns,'ninth_pure_regular'))
                for axis in range(2):
                    active=tuple(col for col in columns if power5_requests[col].alpha[axis]==9)
                    if active:
                        actions.append(make_raw(active,'ninth_pure_radial'))
            elif (precision=='float64' and separate or separate_fp32) and len(term.derivative)==2:
                # End the slope producer's lifetime before the lower-order
                # radial/field trace. Accumulate into requested results only.
                actions.append(make_raw(columns,"slope"))
                lower=tuple(col for col in columns
                            if power5_requests[col].alpha[min(power5_requests[col].derivative)])
                if lower:
                    actions.append(make_raw(lower,"field"))
            else:
                actions.append(make_raw(columns))
        raw_stages=tuple(stage for stage,_,_,_ in actions)
        if bound_weighted:
            raw_field_weights=tuple((entries,weight,add) for _,entries,weight,add in actions)

    raw_local_plan=None
    if local_plan_columns:
        @wp.kernel(module='unique',enable_backward=False)
        def planned_raw(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),
                        facets:wp.array2d(dtype=vec),starts:wp.array(dtype=int),
                        offsets:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
                        scales:wp.array(dtype=int),status:wp.array(dtype=int),out:wp.array2d(dtype=real),
                        plan:Plan):
            i=wp.tid()
            total=direct_values()
            error=direct_values()
            valid=status[0]==0
            h=supports[i]
            if valid:
                for pair in range(offsets[i],offsets[i+1]):
                    e=pe[pair]
                    q=queries[i]-shifts[pair]
                    cell=classify(q,h,facets,starts[e],starts[e+1])
                    if cell<0:
                        valid=False
                        break
                    if cell==1:
                        values=direct_element(q,h,facets,starts[e],starts[e+1],plan)
                        for col in range(wp.static(local_outputs)):
                            v=values[col]-error[col]
                            updated=total[col]+v
                            error[col]=(updated-total[col])-v
                            total[col]=updated
            for j in range(wp.static(len(local_plan_columns))):
                col=wp.static(local_plan_columns[j][0])
                slot=wp.static(local_plan_columns[j][1])
                out[i,col]=total[slot]*power(h,scales[col]) if valid else real(wp.nan)
        raw_local_plan=planned_raw
        wp.set_module_options({'enable_backward':False,'fuse_fp':False},module=raw_local_plan.module)

    if (has_power5 or local_outputs) and collected_options is None:
        for entry in (batch,batch_resident):wp.set_module_options({'enable_backward':False,'fuse_fp':False},module=entry.module)
    return SimpleNamespace(real=real, vec=vec, Plan=Plan, work_dtype=real, coefficient_dtype=real,
                           field_dtype=real, output_cache=False, local_geometry=False,power5_ptx_tuning=power5_ptx_tuning,
                           element=None if local_power5 or local_outputs else element, output=None if local_power5 or local_outputs else output,
                           edge_row=None if local_power5 or local_outputs else edge_row, interaction_row=None if has_power5 or local_outputs else interaction_row, batch=None if has_power5 or local_outputs else batch, batch_resident=batch_resident, integration_stages=(batch_resident,*extra_batches), raw_stages=raw_stages, raw_field_weights=raw_field_weights, raw_local_plan=raw_local_plan, power=power,
                           prepare_line=prepare_line, endpoint=endpoint, line=line, direct_edge=direct_edge,
                           direct_values=direct_values, multiply_add=multiply_add)
