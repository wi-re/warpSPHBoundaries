"""Shared physical material contraction in the integrated Bernstein basis.

Exact static schedules; no element products or translated moment pack.
"""
from functools import lru_cache
from math import factorial
import warp as wp
from ._device_fields import lattice
wp.set_module_options({'enable_backward':False,'fuse_fp':False})

@lru_cache(None)
def kernel(precision,rd,p,affine):
    from fractions import Fraction as F
    from .triangle_func import functions
    api=functions(precision)
    real,vec=api.real,api.vec
    resistance=lattice(rd);test=lattice(p);product=lattice(rd+p);moments=lattice(rd+2*p)
    index={a:i for i,a in enumerate(moments)}
    def multi(a):return factorial(sum(a))//(factorial(a[0])*factorial(a[1])*factorial(a[2]))
    # Exact homogeneous Lagrange-to-Bernstein basis transform. No field values
    # or geometry participate in compilation; no numerical table is uploaded.
    transform=[]
    for node in test:
        polynomial={(0,0,0):F(1)}
        for axis,n in enumerate(node):
            for k in range(n):
                out={}
                for alpha,c in polynomial.items():
                    for j in range(3):
                        beta=list(alpha);beta[j]+=1;beta=tuple(beta)
                        out[beta]=out.get(beta,F(0))+c*F((p if j==axis else 0)-k,k+1)
                polynomial=out
        transform.append(tuple(polynomial.get(alpha,F(0))/multi(alpha) for alpha in test))
    transform=tuple(transform)
    pairs=tuple(tuple((a,c,F(multi(x)*multi(y),multi(z))) for a,x in enumerate(resistance) for c,y in enumerate(test)
        if tuple(x[j]+y[j] for j in range(3))==z) for z in product)
    projections=tuple(tuple((index[tuple(x[j]+y[j] for j in range(3))],F(multi(x)*multi(y),multi(tuple(x[j]+y[j] for j in range(3)))))
        for x in test) for y in product)
    moment_count=len(moments)
    n=len(test);values=wp.types.matrix(shape=(n,2),dtype=real)
    reaction_offset=9 if affine else 3

    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual

    @wp.func
    def position(vertices:wp.array3d(dtype=real),e:int,x:vec,node:int):
        point=vec(real(0.0))
        if wp.static(p>0):
            for a in range(wp.static(n)):
                if node==wp.static(a):
                    for j in range(2):
                        point[j]=(vertices[e,0,j]-x[j])+real(wp.static(test[a][1]))/real(wp.static(p))*(vertices[e,1,j]-vertices[e,0,j])+real(wp.static(test[a][2]))/real(wp.static(p))*(vertices[e,2,j]-vertices[e,0,j])
        return point

    @wp.kernel(module='unique',enable_backward=False)
    def action(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),
               pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
               moments:wp.array2d(dtype=real),origins:wp.array(dtype=vec),vertices:wp.array3d(dtype=real),
               D:wp.array4d(dtype=real),us:wp.array3d(dtype=real),velocity:wp.array2d(dtype=real),L:wp.array3d(dtype=real),mass:wp.array(dtype=real),
               pairs_out:wp.array2d(dtype=real),live:wp.array(dtype=wp.int64),status:wp.array(dtype=int),first:int):
        slot=wp.tid();row=first+slot
        if row<pairs_out.shape[0]:
            if status[0]!=0 or wp.int64(row)>=live[0]:
                value=real(0.0)
                if status[0]!=0:value=real(wp.nan)
                for c in range(pairs_out.shape[1]):pairs_out[row,c]=value
            elif moments[slot,wp.static(moment_count)]==real(5):
                e=pe[row];qi=pq[row];x=queries[qi]-shifts[row]
                forcing=values()
                for a in range(wp.static(n)):
                    for i in range(2):
                        total=real(0.0);residual=real(0.0)
                        for node in range(wp.static(n)):
                            if wp.static(transform[node][a]!=0):
                                total,residual=add(total,residual,real(wp.static(float(transform[node][a])))*us[e,node,i])
                        forcing[a,i]=total+residual
                        if wp.static(affine):
                            r=position(vertices,e,x,wp.static(a))
                            forcing[a,i]=forcing[a,i]-L[qi,i,0]*r[0]-L[qi,i,1]*r[1]
                t=values();tr=values();rhs=vec(real(0.0));rr=vec(real(0.0))
                for b in range(wp.static(len(product))):
                    for i in range(2):
                        total=real(0.0);residual=real(0.0);ft=real(0.0);fr=real(0.0)
                        for pair in range(wp.static(len(pairs[b]))):
                            a=wp.static(pairs[b][pair][0]);c=wp.static(pairs[b][pair][1]);weight=real(wp.static(float(pairs[b][pair][2])))
                            for j in range(2):
                                d=weight*D[e,a,i,j]
                                total,residual=add(total,residual,d*(velocity[qi,j]-forcing[c,j]))
                                if wp.static(affine):ft,fr=add(ft,fr,d*forcing[c,j])
                        prod=total+residual
                        for a in range(wp.static(n)):
                            weight=real(wp.static(float(projections[b][a][1])))*moments[slot,wp.static(projections[b][a][0])]
                            value,correction=add(t[a,i],tr[a,i],prod*weight)
                            t[a,i]=value;tr[a,i]=correction
                            if wp.static(affine):
                                value,correction=add(rhs[i],rr[i],(ft+fr)*weight)
                                rhs[i]=value;rr[i]=correction
                t=t+tr
                energy=real(0.0);er=real(0.0)
                for a in range(wp.static(n)):
                    for i in range(2):energy,er=add(energy,er,(velocity[qi,i]-forcing[a,i])*t[a,i])
                pairs_out[row,2]=mass[qi]*(energy+er)
                for i in range(2):
                    total=real(0.0);residual=real(0.0)
                    for a in range(wp.static(n)):total,residual=add(total,residual,t[a,i])
                    pairs_out[row,i]=-mass[qi]*(total+residual)
                    if wp.static(affine):
                        for j in range(2):
                            total=real(0.0);residual=real(0.0)
                            for a in range(wp.static(n)):
                                r=position(vertices,e,x,wp.static(a))
                                total,residual=add(total,residual,r[j]*t[a,i])
                            pairs_out[row,3+i*2+j]=-mass[qi]*(total+residual)
                        pairs_out[row,7+i]=rhs[i]+rr[i]
                for node in range(wp.static(n)):
                    for i in range(2):
                        total=real(0.0);residual=real(0.0)
                        for a in range(wp.static(n)):
                            if wp.static(transform[node][a]!=0):
                                total,residual=add(total,residual,real(wp.static(float(transform[node][a])))*t[a,i])
                        pairs_out[row,wp.static(reaction_offset)+node*2+i]=mass[qi]*(total+residual)

    return action
