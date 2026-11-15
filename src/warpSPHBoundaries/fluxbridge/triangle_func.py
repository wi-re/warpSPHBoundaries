"""Warp scalar evaluation of the exactly collected triangle plan."""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp
from .wp_func import functions as common_functions

wp.set_module_options({'enable_backward': False, 'fuse_fp': False})


@lru_cache(None)
def functions(precision):
    common = common_functions(precision)
    real, vec, power = common.real, common.vec, common.power
    poly = wp.types.vector(length=12, dtype=real)
    remainder_terms = 192 if precision == 'float32' else 384

    @wp.func_native('return ::fmaf(a,b,c);' if precision == 'float32' else 'return ::fma(a,b,c);')
    def multiply_add(a: real, b: real, c: real) -> real: ...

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
    def log_tail(s: real,r: real):
        # One elementary-log remainder per edge/radius endpoint. All profile
        # orders share it, as in native/_polygon_code.py's log_remainders.
        # K=16 covers the supported degree-nine primitives; lower orders are
        # recovered by a finite polynomial, not another long evaluation.
        value=real(0.0)
        if r>=real(.5) and wp.abs(s)<=real(.95)*r:
            t=s/r
            v=t*t
            for kk in range(wp.static(remainder_terms)):
                k=wp.static(remainder_terms)-1-kk
                value=multiply_add(value,v,real(1.0)/real(2*(16+k)+1))
            value=power(t,33)*value
        return value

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
                line.tail_l=log_tail(line.lo,line.rl)
                line.tail_u=log_tail(line.hi,line.ru)
                if line.rl<real(.5) or wp.abs(line.lo)>real(.95)*line.rl:
                    line.log_l=common.asinh(line.lo/wp.sqrt(line.c2))
                if line.ru<real(.5) or wp.abs(line.hi)>real(.95)*line.ru:
                    line.log_u=common.asinh(line.hi/wp.sqrt(line.c2))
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
            if c2 > real(0.0) and r >= real(.5) and wp.abs(s) <= real(.95)*r:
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
        interior=plan.interior_limit[0]>real(0.0)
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
            tangent=wp.normalize(q-p)
            lower=wp.dot(tangent,p)
            upper=wp.dot(tangent,q)
            off=p-lower*tangent
            height=tangent[1]*p[0]-tangent[0]*p[1]
            for radius in range(plan.unique_radii.shape[0]):
                prepared=prepare_line(plan.unique_radii[radius],lower,upper,off,plan.radius_modes[radius,int(mode)])
                for f in range(plan.radius_offsets[radius],plan.radius_offsets[radius+1]):
                    family=plan.radius_groups[f]
                    if plan.families[family,3]==int(mode):
                        integrals=poly()
                        if prepared.hi>prepared.lo:
                            if plan.families[family,2]==1:
                                c=wp.sqrt(prepared.c2)
                                if c>real(0.0):
                                    integrals[0]=wp.atan2(c*(prepared.hi-prepared.lo),prepared.c2+prepared.lo*prepared.hi)/c
                            else:
                                for j in range(12):
                                    if j<=plan.families[family,1]:
                                        prim=plan.families[family,0]+j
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
    def interaction_row(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), row: int, target: int):
        qi = pq[row]; ei = pe[row]
        h = supports[qi]
        x=queries[qi]-shifts[row]
        if h > real(0.0) and wp.isfinite(h) and wp.isfinite(x[0]) and wp.isfinite(x[1]):
            inside=bool(True)
            distance=real(wp.inf)
            for face in range(starts[ei],starts[ei+1]):
                a=(facets[face,0]-x)/h
                b=(facets[face,1]-x)/h
                edge=b-a
                inside=inside and edge[0]*(-a[1])-edge[1]*(-a[0])>=real(0.0)
                t=wp.clamp(-wp.dot(a,edge)/wp.dot(edge,edge),real(0.0),real(1.0))
                nearest=a+t*edge
                distance=wp.min(distance,wp.dot(nearest,nearest))
            if not inside and distance>=real(1.0):
                for col in range(work.shape[1]):work[target,col]=real(0.0)
                for col in range(out.shape[1]):out[target,col]=real(0.0)
            else:
                element(x, h, facets, starts[ei], starts[ei+1], plan, work, target)
                for col in range(out.shape[1]):
                    out[target, col] = output(plan, work, target, col)*power(h, scales[col])
        else:
            for col in range(work.shape[1]):work[target,col]=real(wp.nan)
            for col in range(out.shape[1]):out[target,col]=real(wp.nan)

    @wp.func
    def interaction(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
                    facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
                    pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                    plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), row: int):
        interaction_row(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,out,row,row)

    @wp.kernel
    def batch(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,out,wp.tid())

    @wp.kernel
    def batch_resident(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
              facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int),
              pq: wp.array(dtype=int), pe: wp.array(dtype=int), shifts: wp.array(dtype=vec),
              plan: Plan, scales: wp.array(dtype=int), work: wp.array2d(dtype=real), out: wp.array2d(dtype=real), live: wp.array(dtype=wp.int64), status: wp.array(dtype=int)):
        row=wp.tid()
        if status[0]==0 and wp.int64(row)<live[0]:
            interaction(queries,supports,facets,starts,pq,pe,shifts,plan,scales,work,out,row)
        else:
            value=real(0.0)
            if status[0]!=0:value=real(wp.nan)
            for col in range(work.shape[1]):work[row,col]=value
            for col in range(out.shape[1]):out[row,col]=value

    return SimpleNamespace(real=real, vec=vec, Plan=Plan, work_dtype=real, coefficient_dtype=real,
                           field_dtype=real, output_cache=False, local_geometry=False,
                           element=element, output=output, interaction_row=interaction_row, batch=batch, batch_resident=batch_resident, power=power)
