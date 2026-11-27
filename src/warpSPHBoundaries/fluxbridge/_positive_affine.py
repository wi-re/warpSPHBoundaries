"""Positive affine pressure over a convex polygon complement, locally.

The existing collected Green edge primitive and its compiled plan are borrowed.
Clipping adds one straight pressure-zero edge. No polygon, moment, profile or
translation arrays are prepared or retained. This internal consumer requires a
convex CCW fluid loop; the current ACSPH adapter supplies its fixed rectangle.
"""
from functools import lru_cache
from math import pi
from types import SimpleNamespace
import warp as wp


@lru_cache(None)
def functions(precision, edge, Values, Plan):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    pair=wp.vec4 if precision=='float32' else wp.vec4d
    from ._device_polygon import kernels
    trig=kernels(precision).bounded_trig

    @wp.func
    def constraint(k:int, query:vec, h:real, edges:wp.array3d(dtype=real),
                   intercept:real, slope:vec):
        normal=slope;value=intercept
        if k<edges.shape[0]:
            p=vec((edges[k,0,0]-query[0])/h,(edges[k,0,1]-query[1])/h,real(0))
            d=vec((edges[k,1,0]-edges[k,0,0])/h,(edges[k,1,1]-edges[k,0,1])/h,real(0))
            normal=vec(-d[1],d[0],real(0));value=-wp.dot(normal,p)
        return normal,value

    @wp.func
    def occupancy(query:vec,h:real,edges:wp.array3d(dtype=real),intercept:real,slope:vec,whole:bool):
        result=real(1);boundary=bool(False);inside=bool(True)
        for k in range(edges.shape[0]+1):
            if whole and k<edges.shape[0]:continue
            normal,value=constraint(k,query,h,edges,intercept,slope)
            inside=inside and value>=real(0)
            boundary=boundary or value==real(0)
        if not inside:result=real(0)
        elif boundary:
            # Angular measure of the active half-plane cone. Only boundary
            # rays partition the circle; midpoint tests classify exact sectors.
            lo=real(0);angle=real(0)
            for step in range(2*(edges.shape[0]+1)+1):
                if lo>=real(wp.static(2*pi)):break
                hi=real(wp.static(2*pi))
                for k in range(edges.shape[0]+1):
                    if whole and k<edges.shape[0]:continue
                    normal,value=constraint(k,query,h,edges,intercept,slope)
                    if value==real(0) and wp.dot(normal,normal)>real(0):
                        theta=wp.atan2(-normal[0],normal[1])
                        if theta<real(0):theta+=real(wp.static(2*pi))
                        for side in range(2):
                            ray=theta+real(side)*real(wp.static(pi))
                            if ray>=real(wp.static(2*pi)):ray-=real(wp.static(2*pi))
                            if ray>lo and ray<hi:hi=ray
                sc=trig((hi+lo)/real(2)-real(wp.static(pi)))
                direction=vec(-sc[1],-sc[0],real(0));valid=bool(True)
                for k in range(edges.shape[0]+1):
                    if whole and k<edges.shape[0]:continue
                    normal,value=constraint(k,query,h,edges,intercept,slope)
                    if value==real(0) and wp.dot(normal,direction)<real(0):valid=False
                if valid:angle+=hi-lo
                lo=hi
            result=angle/real(wp.static(2*pi))
        return result

    @wp.func
    def domain(query:vec,h:real,edges:wp.array3d(dtype=real),plan:Plan,
               intercept:real,slope:vec,whole:bool):
        total=Values();correction=Values()
        count=edges.shape[0]
        if whole:count=4
        for e in range(count):
            p=vec((edges[e,0,0]-query[0])/h,(edges[e,0,1]-query[1])/h,real(0))
            q=vec((edges[e,1,0]-query[0])/h,(edges[e,1,1]-query[1])/h,real(0))
            if whole:
                # The support disk is contained in this square. Its edges
                # have zero compact Green tail, including exact tangencies.
                p=vec(real(-1),real(-1),real(0));q=vec(real(1),real(-1),real(0))
                if e==1:p,q=vec(real(1),real(-1),real(0)),vec(real(1),real(1),real(0))
                elif e==2:p,q=vec(real(1),real(1),real(0)),vec(real(-1),real(1),real(0))
                elif e==3:p,q=vec(real(-1),real(1),real(0)),vec(real(-1),real(-1),real(0))
                if e>=4:continue
            tangent=wp.normalize(q-p)
            base=p
            if wp.dot(q,q)<wp.dot(p,p):base=q
            height=tangent[1]*base[0]-tangent[0]*base[1]
            pa=intercept+wp.dot(slope,p);pb=intercept+wp.dot(slope,q)
            if pa<=real(0) and pb<=real(0):continue
            if pa<real(0):p=p+(pa/(pa-pb))*(q-p)
            elif pb<real(0):q=p+(pa/(pa-pb))*(q-p)
            if wp.dot(q-p,q-p)>real(0):
                total,correction=edge(p,q,tangent,plan,real(0),total,correction,6,height)
        length=wp.length(slope)
        if length>real(0):
            normal=slope/length;offset=-intercept/length
            if wp.abs(offset)<real(1):
                base=offset*normal;tangent=vec(normal[1],-normal[0],real(0))
                lo,hi=real(-1),real(1)
                if not whole:
                    for e in range(edges.shape[0]):
                        n,value=constraint(e,query,h,edges,real(0),slope)
                        value+=wp.dot(n,base);derivative=wp.dot(n,tangent)
                        if derivative>real(0):lo=wp.max(lo,-value/derivative)
                        elif derivative<real(0):hi=wp.min(hi,-value/derivative)
                        elif value<real(0):hi=lo
                if hi>lo:
                    # The pressure plane supplies its signed distance exactly.
                    # Re-crossing rounded, collinear endpoints at p=0 can
                    # invent a tiny nonzero height and a spurious half-turn.
                    total,correction=edge(base+lo*tangent,base+hi*tangent,tangent,plan,real(0),total,correction,6,-offset)
        w=occupancy(query,h,edges,intercept,slope,whole)
        total[2]+=w;total[5]+=w
        return total

    @wp.func
    def positive_pressure(query:vec,h:real,edges:wp.array3d(dtype=real),plan:Plan,
                          intercept:real,gradient:vec):
        # Force integral and its intercept susceptibility share the same
        # clipped moments. The last two components are analytic active-region
        # G, not a differentiated kernel or a finite-difference approximation.
        value=pair(real(0));reach=h*wp.length(gradient)
        if intercept>-reach:
            whole=domain(query,h,edges,plan,intercept,h*gradient,True)
            fluid=domain(query,h,edges,plan,intercept,h*gradient,False)
            value[0]=intercept*(whole[0]-fluid[0])/h+gradient[0]*(whole[2]-fluid[2])+gradient[1]*(whole[4]-fluid[4])
            value[1]=intercept*(whole[1]-fluid[1])/h+gradient[0]*(whole[3]-fluid[3])+gradient[1]*(whole[5]-fluid[5])
            value[2]=(whole[0]-fluid[0])/h
            value[3]=(whole[1]-fluid[1])/h
        return value

    @wp.func
    def positive_gradient(query:vec,h:real,edges:wp.array3d(dtype=real),plan:Plan,
                          intercept:real,gradient:vec):
        value=positive_pressure(query,h,edges,plan,intercept,gradient)
        return vec(value[0],value[1],real(0))

    @wp.func
    def chord_primitive(t:real,d:real):
        # Integral of (1-r)^3 and t(1-r)^3, r=sqrt(d*d+t*t).
        # Both components share their endpoint radius and logarithm.
        u=wp.abs(t);d2=d*d;r=wp.sqrt(d2+u*u);a=real(0)
        if d2>=real(.015625):
            # Half-angle cap chart: tau=u/(r+|d|), v=tau^2 <= 7/9.
            # Collect the complete cubic profile before rounding. The only
            # remainder is that of elementary atanh(tau), shared per endpoint.
            tau=u/(r+wp.abs(d));v=tau*tau
            v2=v*v;v3=v2*v;v4=v2*v2;v5=v4*v
            v6=v3*v3;v7=v6*v;one_minus=real(1)-v
            h0=v3*(real(1024)-real(283)*v-real(61)*v2-real(45)*v3-real(75)*v4)/real(140)
            h1=v2*one_minus*one_minus*(real(448)+real(192)*v+real(93)*v2+real(45)*v3)/real(35)
            h2=v*one_minus*one_minus*(real(560)-real(560)*v-real(208)*v2-real(75)*v3-real(75)*v4)/real(70)
            h3=one_minus*one_minus*(real(70)-real(210)*v+real(56)*v2+real(8)*v3-real(9)*v4+real(15)*v5)/real(35)
            h4=-(real(280)-real(280)*v+real(616)*v2-real(104)*v3+real(31)*v4+real(41)*v5-real(39)*v6+real(15)*v7)/real(140)
            w=wp.max(real(0),real(1)-r)
            polynomial=(((h4*w+h3)*w+h2)*w+h1)*w+h0
            remainder=real(0)
            for kk in range(wp.static(64 if precision=='float32' else 128)):
                k=wp.static((64 if precision=='float32' else 128)-1)-kk
                remainder=remainder*v+real(1)/real(9+2*k)
            remainder=tau*v4*remainder
            denominator=(real(1)+v)*(real(1)+v)
            a=tau*polynomial/(denominator*denominator)-(real(3)*d2+real(.75)*d2*d2)*remainder
        else:
            logarithm=real(0)
            if d2>real(0) and u>real(0):logarithm=wp.log((r+u)/wp.abs(d))
            a=u*(real(1)+real(3)*d2+u*u)-u*r*(real(1.5)+real(.25)*u*u+real(.625)*d2)
            a-=(real(1.5)*d2+real(.375)*d2*d2)*logarithm
        if t<real(0):a=-a
        tail=wp.max(real(0),real(1)-r)
        b=-tail*tail*tail*tail*(real(.25)-real(.2)*tail)
        return a,b

    @wp.func
    def pressure_curvature(query:vec,h:real,edges:wp.array3d(dtype=real),intercept:real,gradient:vec):
        # d G_active / d p: an analytic integral on the pressure-zero chord.
        # This is the local source diagonal used by the pseudo-time solver.
        value=vec(real(0));length=wp.length(gradient)
        if length==real(0):return value
        d=-intercept/(h*length)
        if wp.abs(d)>=real(1):return value
        normal=gradient/length;tangent=vec(normal[1],-normal[0],real(0))
        base=d*normal;limit=wp.sqrt(wp.max(real(0),(real(1)-d)*(real(1)+d)))
        # Evaluate before the mutable clipping bounds: Warp aliases hi=limit.
        full,unused=chord_primitive(limit,d)
        a=real(2)*full;b=real(0)
        lo,hi=-limit,limit
        for e in range(edges.shape[0]):
            n,offset=constraint(e,query,h,edges,real(0),gradient)
            offset+=wp.dot(n,base);derivative=wp.dot(n,tangent)
            if derivative>real(0):lo=wp.max(lo,-offset/derivative)
            elif derivative<real(0):hi=wp.min(hi,-offset/derivative)
            elif offset<real(0):hi=lo
        if hi>lo:
            left,bl=chord_primitive(lo,d);right,br=chord_primitive(hi,d)
            a-=right-left;b=bl-br
        # The constant integrand is nonnegative; preserve that exact guard
        # when a vanishing chord is below ordinary-precision resolution.
        a=wp.max(real(0),a)
        return real(140)/(real(wp.static(pi))*h*h*length)*(d*a*normal+b*tangent)

    return SimpleNamespace(positive_gradient=positive_gradient,positive_pressure=positive_pressure,
                           pressure_curvature=pressure_curvature)
