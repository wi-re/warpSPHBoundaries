"""Support-anchored exterior tensor flux for cubic-spline W⁵ gradients."""
from functools import lru_cache

import warp as wp

from ._polygon_c6_power5 import line_geometry
from ._triangle_power5_terms import first_tail_profiles, literal, profiles, specialize, support_source


@lru_cache(None)
def weighted_gradient_edge():
    real, vec = wp.float32, wp.vec3
    Results = wp.types.vector(4,real)
    inner_f,outer_f,_,vanishing,norm = profiles('cubic')
    inner_q,outer_q,_,_,_ = first_tail_profiles('cubic')
    fma,endpoint_deficit,project = line_geometry('float32')

    @wp.func_native(support_source('float32',{0:outer_f},vanishing,physical_deficit=True))
    def outer_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...
    @wp.func_native(support_source('float32',{0:outer_q},vanishing+1,physical_deficit=True,reciprocal_orders=(1,3)))
    def outer_tail(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...
    @wp.func_native(support_source('float32',{0:inner_f},0,physical_deficit=True))
    def inner_mass(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->real: ...
    @wp.func_native(support_source('float32',{0:inner_q},0,physical_deficit=True,reciprocal_orders=(1,3)))
    def inner_tail(deficit:real,c:real,kind:int,normal_deficit:real,physical_scale:real,amplitude:real)->wp.vec2: ...

    inner_source = 'using T=SCALAR; T u=T(2)*r;'
    for i,value in enumerate(inner_q):
        inner_source += f'T v{i}={literal(value)};'
    for n in range(1,len(inner_q)):
        for i in range(len(inner_q)-n):
            inner_source += f'v{i}=LERP(v{i},v{i+1},u);'
    inner_source += 'return v0;'

    @wp.func_native(specialize(inner_source,'float32'))
    def inner_value(r:real)->real: ...

    @wp.func
    def qvalue(radius:real,deficit:real):
        if radius<real(.5):
            return inner_value(radius)
        out=deficit
        for i in range(15):
            out*=deficit
        return out*fma(real(16),radius,real(1))/real(272)

    # In radial coordinates the tangent-line measure contributes one radius.
    # The inner chart therefore contributes k^-1 for f/r and Q/r, and
    # k^-3 for Q/r³, where k=1/2 is the cubic knot.
    @wp.func
    def scalars(c:real,d:real,knot:bool):
        if d<=real(0):
            return vec()
        depth=real(1)-c
        if knot:
            q=inner_tail(d,c,0,depth,real(1),real(2))
            f=inner_mass(d,c,0,depth,real(1),real(2))
            return vec(f,q[0],real(4)*q[1])
        q=outer_tail(d,c,0,depth,real(1),real(1))
        f=outer_mass(d,c,0,depth,real(1),real(1))
        return vec(f,q[0],q[1])

    # Let U=Q/r². Along the line, U'=-s(f/r²+2Q/r⁴). Use its
    # endpoints for the cross term and the tangential second moment.
    @wp.func
    def integrate(lo:real,hi:real,c:real,dl:real,dh:real,inner:bool):
        radius=wp.abs(c)
        cl,cr,scaled=dl,dh,radius
        if inner:
            cl,cr,scaled=real(2)*dl,real(2)*dh,real(2)*radius
        sign = real(-1) if hi<=real(0) else real(1)
        coeff = sign*(scalars(scaled,cl,inner)-scalars(scaled,cr,inner))
        rl=wp.sqrt(fma(c,c,lo*lo))
        rr=wp.sqrt(fma(c,c,hi*hi))
        ql,qr = real(1)-rl,real(1)-rr
        if not inner:
            ql,qr=dl,dh
        vl=qvalue(rl,ql)/(rl*rl)
        vr=qvalue(rr,qr)/(rr*rr)
        return vec(c*c*fma(real(2),coeff[2],coeff[0]),c*(vl-vr),coeff[1]-fma(hi,vr,-lo*vl))

    @wp.func
    def edge(query:vec,h:real,a:vec,b:vec,scale:real):
        direction,segment,lower,upper,c,depth=project(query,h,a,b)
        if depth<=real(0) or c==real(0):
            return Results()
        ab=wp.abs(c)
        cut=wp.sqrt(depth*(real(1)+ab))
        lo,hi=wp.max(-cut,lower),wp.min(cut,upper)
        if hi<=lo or hi*lo<=real(0):
            return Results()
        dl,dr=real(0),real(0)
        if lower > -cut:
            dl=endpoint_deficit(a-query,h)
        if upper < cut:
            dr=endpoint_deficit(b-query,h)
        values=vec()
        if ab<real(.5):
            split=wp.sqrt((real(.5)-ab)*(real(.5)+ab))
            l,r=wp.max(lo,-split),wp.min(hi,split)
            if r>l:
                dli=fma(-l,l,fma(-c,c,real(.25)))/(real(.5)+wp.sqrt(fma(l,l,c*c)))
                dri=fma(-r,r,fma(-c,c,real(.25)))/(real(.5)+wp.sqrt(fma(r,r,c*c)))
                values+=integrate(l,r,c,wp.max(real(0),dli),wp.max(real(0),dri),True)
                if l>lo:
                    values+=integrate(lo,l,c,dl,real(.5),False)
                if hi>r:
                    values+=integrate(r,hi,c,real(.5),dr,False)
            else:
                values=integrate(lo,hi,c,dl,dr,False)
        else:
            values=integrate(lo,hi,c,dl,dr,False)
        tx,ty=direction[0]/segment,direction[1]/segment
        nx,ny=ty,-tx
        nn,nt,tt=values[0],values[1],values[2]
        xx=fma(nx*nx,nn,fma(real(2)*nx*tx,nt,tx*tx*tt))
        xy=fma(nx*ny,nn,fma(fma(nx,ty,ny*tx),nt,tx*ty*tt))
        yy=fma(ny*ny,nn,fma(real(2)*ny*ty,nt,ty*ty*tt))
        return Results(xx,xy,xy,yy)*(-c*real(wp.static(norm))*scale)

    # Keep both support-anchored intervals separated from their radial foot.
    # Their two positive-series convergence ratios are then at most 0.85.
    @wp.func
    def eligibility(query:vec,h:real,a:vec,b:vec):
        _direction,_segment,lower,upper,height,depth=project(query,h,a,b)
        if depth<=real(0):
            return True,False
        c=wp.abs(height)
        cut=wp.sqrt(depth*(real(1)+c))
        lo,hi=wp.max(-cut,lower),wp.min(cut,upper)
        if hi<=lo:
            return True,False
        if height>=real(0) or lo*hi<=real(0):
            return False,False
        near=wp.min(wp.abs(lo),wp.abs(hi))
        r=wp.sqrt(fma(c,c,near*near))
        if real(1)-wp.max(r,real(.5))>real(.85)*depth:
            return False,False
        if r<real(.5):
            return real(.5)-r<=real(.85)*(real(.5)-c),True
        return True,False

    return edge,eligibility
