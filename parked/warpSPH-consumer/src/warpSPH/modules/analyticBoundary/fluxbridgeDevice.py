"""SPH closures consuming the canonical FluxBridge device batch.

Geometry,
search and analytic integration are owned by warpSPHBoundaries.fluxbridge.
All physical arrays stay on the selected device and in the selected precision.
"""
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
from types import SimpleNamespace
import math
from typing import Any
import torch
import warp as wp


def wall_kernel_name(kernel):
    from warpSPHCore import KernelFunctions

    names = {
        KernelFunctions.Wendland2: 'w2',
        KernelFunctions.Wendland4: 'w4',
        KernelFunctions.Wendland6: 'w6',
        KernelFunctions.CubicSpline: 'cubic',
    }
    if kernel not in names:
        raise NotImplementedError(f'No FluxBridge 2D wall integrals for {kernel.name}')
    return names[kernel]


@lru_cache(None)
def _radial_functions(precision, kernel_name):
    """Normalised 2D kernel C_2 k(q) of the selected wall kernel.

    Core evaluates it at Core's compiled precision. A wall in another precision
    (an FP64 wall in an FP32 process) takes the same kernel from the boundary
    table through terms.point, since Core's kernels exist in one precision only.
    """
    from warpSPHCore import KernelFunctions
    from warpSPHCore.kernels.eval_kernel import eval_C_d, eval_k, eval_dkdq
    from warpSPHCore.wp_type_config import scalar_t
    real = getattr(wp, precision)
    core = {'w2': KernelFunctions.Wendland2, 'w4': KernelFunctions.Wendland4,
            'w6': KernelFunctions.Wendland6, 'cubic': KernelFunctions.CubicSpline}
    if kernel_name not in core:
        raise NotImplementedError(f'No FluxBridge 2D wall integrals for {kernel_name}')
    if real != scalar_t:
        from warpSPHBoundaries import terms as wall_terms
        point = wall_terms.point(precision, kernel_name)
        normalization = point.normalization

        @wp.func
        def table_radial(q: real):
            return normalization*point.shape(q)

        @wp.func
        def table_slope(q: real):
            return normalization*point.slope(q)

        return table_radial, table_slope
    kernel = core[kernel_name].value

    @wp.func
    def radial(q: real):
        return eval_C_d(2, wp.static(kernel))*eval_k(q, 2, wp.static(kernel))

    @wp.func
    def slope(q: real):
        return eval_C_d(2, wp.static(kernel))*eval_dkdq(q, 2, wp.static(kernel))

    return radial, slope


def _radial_kernel(precision, kernel_name):
    return _radial_functions(precision, kernel_name)[0]


# Named wall terms (warpSPHBoundaries.evaluator.TERMS) as one Warp struct of
# the evaluator's column views. Single-component terms are (N,) views, the
# others (N,k) in the TERMS component order; unrequested terms stay empty.
SCALAR_TERMS = ('occupancy', 'support', 'morris')
TERM_NAMES = ('occupancy', 'gradient', 'hessian', 'first_moment_gradient', 'cone_gradient', 'support',
              'power5_gradient', 'alpha_viscosity', 'alpha_viscosity_moments', 'morris', 'morris_moments')


@lru_cache(None)
def terms_struct(precision):
    real = getattr(wp, precision)
    fields = {name: wp.array(dtype=real) if name in SCALAR_TERMS else wp.array2d(dtype=real) for name in TERM_NAMES}
    fields["lattice"] = wp.array(dtype=real)
    return wp.struct(type(f'WallTerms_{precision}', (), {'__annotations__': fields}))


def bind_terms(evaluator):
    terms = terms_struct(evaluator.precision)()
    for name in evaluator.terms:
        setattr(terms, name, evaluator[name])
    return terms


@lru_cache(None)
def _kernels(precision, normalize_lattice=False, morris=False, free_slip=True, ac_step=False, positive=None, unilateral=False, edge_relax=False, ac_moment_viscosity=False, positive_coupling=None, live_delta_gravity=False, rigid_motion=False, kernel_name="w2", kernel_scale=1.897367, lattice_support=4.0):
    from warpSPHCore.type_config import index_t,offset_t
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    Terms = terms_struct(precision)
    radial_kernel, radial_slope = _radial_functions(precision, kernel_name)

    lattice_shells = ()
    if normalize_lattice:
        from collections import Counter
        if not math.isfinite(lattice_support) or lattice_support <= 0.:
            raise ValueError('Lattice support must be a positive finite number of particle spacings')
        span = range(1-math.ceil(lattice_support), math.ceil(lattice_support))
        counts = Counter(x*x+y*y for x in span for y in span)
        lattice_shells = tuple((radius2, count) for radius2, count in sorted(counts.items())
                               if radius2 < lattice_support*lattice_support)

    @wp.func
    def lattice_factor():
        if wp.static(normalize_lattice):
            total = real(0)
            support = real(lattice_support)
            inverse_area = real(1)/(support*support)
            for k in range(wp.static(len(lattice_shells))):
                q = wp.sqrt(real(wp.static(lattice_shells[k][0])))/support
                total += real(wp.static(lattice_shells[k][1]))*inverse_area*radial_kernel(q)
            return real(1)/total
        return real(1)

    @wp.func
    def mass_factor(values: Terms):
        if wp.static(normalize_lattice):
            return values.lattice[0]
        return real(1)

    @wp.kernel(enable_backward=False)
    def lattice_value(out: wp.array(dtype=real)):
        out[0] = lattice_factor()

    @wp.kernel(enable_backward=False)
    def near(values: Terms, h: wp.array(dtype=real), mu: real, out: wp.array(dtype=bool)):
        i = wp.tid()
        mu = mu*mass_factor(values)
        if wp.static(ac_step): out[i] = mu*values.support[i]>real(1.e-9)*h[i]*h[i]
        else: out[i] = mu*values.occupancy[i]>real(1.e-9)

    @wp.kernel(enable_backward=False)
    def continuity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), values: Terms,
                   mu: real, out: wp.array(dtype=real)):
        i = wp.tid()
        mu = mu*mass_factor(values)
        out[i] = real(2)*rho[i]*mu*(v[i,0]*values.gradient[i,0]+v[i,1]*values.gradient[i,1])

    @wp.func
    def ac_clipped_pressure(i:int,x:wp.array2d(dtype=real),p:wp.array(dtype=real),h:wp.array(dtype=real),
                            plan:Any,values:Terms,edges:wp.array3d(dtype=real),
                            rho0:real,direction:vec,magnitude:real):
        gradient=rho0*magnitude*direction
        G,F=values.gradient,values.first_moment_gradient
        continued=vec(p[i]*G[i,0]+gradient[0]*F[i,0]+gradient[1]*F[i,2],
                      p[i]*G[i,1]+gradient[0]*F[i,1]+gradient[1]*F[i,3],real(0))
        coupling=vec(G[i,0],G[i,1],real(0))
        if p[i]<=h[i]*wp.length(gradient):
            clipped=positive_coupling(vec(x[i,0],x[i,1],real(0)),h[i],edges,plan,p[i],gradient)
            continued=vec(clipped[0],clipped[1],real(0))
            coupling=vec(clipped[2],clipped[3],real(0))
        if p[i]>real(0):coupling+=vec(G[i,0],G[i,1],real(0))
        return continued,coupling

    @wp.kernel(enable_backward=False)
    def pressure_rate(v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                      div:wp.array(dtype=real),k1:wp.array(dtype=real),k2:wp.array(dtype=real),
                      diffusion:wp.array(dtype=real),taper:wp.array(dtype=real),use_taper:bool,
                      values:Terms,x:wp.array2d(dtype=real),p:wp.array(dtype=real),h:wp.array(dtype=real),
                      plan:Any,edges:wp.array3d(dtype=real),mu:real,rho0:real,direction:vec,magnitude:real,
                      out:wp.array(dtype=real)):
        i=wp.tid()
        rate=real(2)*mu*mass_factor(values)*(v[i,0]*values.gradient[i,0]+v[i,1]*values.gradient[i,1])
        if wp.static(unilateral):
            continued,coupling=ac_clipped_pressure(i,x,p,h,plan,values,edges,rho0,direction,magnitude)
            rate=mu*mass_factor(values)*(v[i,0]*coupling[0]+v[i,1]*coupling[1])
        wall_rate=rho[i]*rate
        weight=real(1)
        if use_taper:weight=taper[i]
        out[i]=k1[i]*(wall_rate-rho[i]*div[i])+k2[i]*diffusion[i]*weight

    @wp.func
    def nearest_normal(i: int, x: wp.array2d(dtype=real), edges: wp.array3d(dtype=real)):
        # The accepted fixed-rectangle reflection law: nearest directed feature,
        # lowest edge index on ties. Kept local, shared by MG, shift and remap.
        best=real(1.e30)
        nx,ny=real(0),real(0)
        for e in range(4):
            dx=edges[e,1,0]-edges[e,0,0]
            dy=edges[e,1,1]-edges[e,0,1]
            ll=dx*dx+dy*dy
            t=wp.clamp(((x[i,0]-edges[e,0,0])*dx+(x[i,1]-edges[e,0,1])*dy)/ll,real(0),real(1))
            rx=x[i,0]-edges[e,0,0]-t*dx
            ry=x[i,1]-edges[e,0,1]-t*dy
            dist=rx*rx+ry*ry
            if dist<best:
                best=dist
                nx,ny=-dy/wp.sqrt(ll),dx/wp.sqrt(ll)
        return vec(nx,ny,real(0))

    @wp.func
    def ghost_relative(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                       edges: wp.array3d(dtype=real)):
        relative=vec(-real(2)*v[i,0],-real(2)*v[i,1],real(0))
        if wp.static(free_slip):
            normal=nearest_normal(i,x,edges)
            relative=-real(2)*(v[i,0]*normal[0]+v[i,1]*normal[1])*normal
        return relative

    @wp.func
    def cap_max(relative: vec, normal: vec, distance: real, h: real):
        # Supremum of |relative.e| over the half-plane cap n.e <= -d/h.
        # The union of four exterior half-planes is the rectangle's solid.
        result=real(0)
        speed=wp.length(relative)
        if speed>real(0) and distance<h:
            if distance<=real(0):
                result=speed
            else:
                a=distance/h
                c=wp.min(wp.abs(wp.dot(relative,normal))/speed,real(1))
                result=speed
                if c<a:
                    # Tangential component computed directly, avoiding 1-c*c.
                    t=wp.abs(relative[0]*normal[1]-relative[1]*normal[0])/speed
                    result=speed*(a*c+wp.sqrt(wp.max(real(0),(real(1)-a)*(real(1)+a)))*t)
        return result

    @wp.func
    def ac_force_coupled(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                 p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                 values: Terms, edges: wp.array3d(dtype=real),
                 masks: Any, pressure_term: wp.int32, relaxation: real,
                 mu: real, rho0: real, direction: vec, magnitude: real):
        G,F=values.gradient,values.first_moment_gradient
        if wp.static(positive is not None):
            # Empty solid support has no force or viscosity. Avoid constructing
            # clipped half-planes for interior fluid rows; M's positive trace
            # also keeps opposing-wall/corner support active when G cancels.
            active=F[i,0]!=real(0) or F[i,3]!=real(0)
            if not active:
                empty=vec(real(0))
                if not wp.isfinite(p[i]):empty=vec(real(wp.nan))
                return empty,empty
        coupling=vec(real(2)*G[i,0],real(2)*G[i,1],real(0))
        weight=mu*mass_factor(values)
        gx,gy=direction[0]*magnitude,direction[1]*magnitude
        # Signed hydrostatic continuation p(y)=p_i+rho0*g.(y-x_i).
        ax=rho0*(gx*F[i,0]+gy*F[i,2])
        ay=rho0*(gx*F[i,1]+gy*F[i,3])
        # Actual surface-aware pair weights, with rho_wall=rho0 and
        # p_wall=p_i+rho0*g.z. No additional integral is required.
        b,c=real(2),real(1)
        if pressure_term==0: b=real(0)  # p_wall-p_i
        elif pressure_term==2:
            mask=wp.int32(0)
            if masks.shape[0]==x.shape[0]:mask=wp.int32(masks[i])
            if p[i]<real(0) and mask!=1:b=real(0)
        elif pressure_term==3:b,c=real(1),real(0)  # p_i
        elif pressure_term==4:b=real(1)  # p_wall
        elif pressure_term==5:
            b=rho0/(rho[i]*rho[i])+real(1)/rho0
            c=real(1)/rho0
        px=-(b*p[i]*G[i,0]+c*ax)*weight/rho[i]
        py=-(b*p[i]*G[i,1]+c*ay)*weight/rho[i]
        if wp.static(positive is not None):
            gradient=vec(rho0*gx,rho0*gy,real(0))
            if wp.static(unilateral):
                continued,coupling=ac_clipped_pressure(i,x,p,h,plan,values,edges,rho0,direction,magnitude)
                pp=wp.max(p[i],real(0))
                px=-(pp*G[i,0]+continued[0])*weight/rho[i]
                py=-(pp*G[i,1]+continued[1])*weight/rho[i]
            elif wp.static(edge_relax):
                if relaxation!=real(1) and c!=real(0):
                    raw=vec(p[i]*G[i,0]+ax,p[i]*G[i,1]+ay,real(0))
                    kept=raw
                    if p[i]<h[i]*wp.length(gradient):
                        kept=positive(vec(x[i,0],x[i,1],real(0)),h[i],edges,plan,p[i],gradient)
                    continued=relaxation*raw+(real(1)-relaxation)*kept
                    px=-((b-c)*p[i]*G[i,0]+c*continued[0])*weight/rho[i]
                    py=-((b-c)*p[i]*G[i,1]+c*continued[1])*weight/rho[i]
        ax,ay=real(0),real(0)
        if wp.static(not ac_moment_viscosity):
            vx,vy=real(v[i,0]),real(v[i,1])
            if wp.static(free_slip):
                normal=nearest_normal(i,x,edges)
                vn=vx*normal[0]+vy*normal[1]
                vx,vy=vn*normal[0],vn*normal[1]
            if wp.static(morris):
                coefficient=real(4)*nu[i]*weight*values.morris[i]
                ax,ay=coefficient*vx,coefficient*vy
            else:
                A=values.alpha_viscosity
                coefficient=real(16)*nu[i]*rho0*weight/rho[i]
                ax=coefficient*(A[i,0]*vx+A[i,1]*vy)
                ay=coefficient*(A[i,1]*vx+A[i,2]*vy)
        return vec(px+ax,py+ay,real(0)),coupling

    @wp.func
    def ac_force(i: int, x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                 p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                 values: Terms, edges: wp.array3d(dtype=real),
                 masks: Any, pressure_term: wp.int32, relaxation: real,
                 mu: real, rho0: real, direction: vec, magnitude: real):
        force,coupling=ac_force_coupled(i,x,v,p,rho,nu,h,plan,values,edges,masks,pressure_term,relaxation,mu,rho0,direction,magnitude)
        return force

    @wp.kernel(enable_backward=False)
    def pressure(p: wp.array(dtype=real), sign: wp.array(dtype=real), rho: wp.array(dtype=real),
                 h: wp.array(dtype=real), values: Terms, mu: real, rho0: real,
                 gravity: vec, direction: wp.array(dtype=real), magnitude: real,
                 clamp: bool, out: wp.array2d(dtype=real)):
        i = wp.tid()
        if wp.static(live_delta_gravity):
            if magnitude != real(0):
                gravity = gravity + magnitude*vec(direction[0], direction[1], real(0))
        mu = mu*mass_factor(values)
        G, F = values.gradient, values.first_moment_gradient
        gx, gy = mu*G[i,0], mu*G[i,1]
        ax = mu*rho0*(gravity[0]*F[i,0]+gravity[1]*F[i,2])
        ay = mu*rho0*(gravity[0]*F[i,1]+gravity[1]*F[i,3])
        pp = wp.max(p[i],real(0.0))
        if clamp:
            eps = real(1.e-5)*mu/h[i]
            q = (ax*gx+ay*gy)/wp.max(gx*gx+gy*gy,eps*eps)
            if q < real(0.0):
                removed = wp.min(q+pp,real(0.0))
                ax = ax-removed*gx
                ay = ay-removed*gy
        scale = pp+sign[i]*p[i]
        out[i,0] = -(scale*gx+ax)/rho[i]
        out[i,1] = -(scale*gy+ay)/rho[i]

    @wp.kernel(enable_backward=False)
    def viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
                  values: Terms, normal: wp.array(dtype=vec), mu: real, rho0: real, alpha: real, sound: real, nu: real, xi: real,
                  artificial: bool, approach: bool, out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*mass_factor(values)
        vn = v[i,0]*normal[i][0]+v[i,1]*normal[i][1]
        if approach and wp.static(free_slip): vn = wp.min(vn,real(0.0))
        coefficient = rho0*nu
        if artificial: coefficient = rho0*alpha*sound/xi/real(8.0)*h[i]
        laplacian = values.hessian[i,0]+values.hessian[i,2]
        scale = -real(2.0)*coefficient*mu*laplacian/rho[i]*vn
        out[i,0] = scale*normal[i][0]
        out[i,1] = scale*normal[i][1]
        if wp.static(not free_slip):
            scale = -real(2.0)*coefficient*mu*laplacian/rho[i]
            out[i,0] = scale*v[i,0]
            out[i,1] = scale*v[i,1]

    @wp.kernel(enable_backward=False)
    def density(values: Terms, mass_density: real, packing: real, out: wp.array(dtype=real)):
        i = wp.tid()
        scale = mass_density*packing*mass_factor(values)
        out[i] = scale*values.occupancy[i]

    @wp.kernel(enable_backward=False)
    def gradient(values: Terms, scale: real, out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = scale*mass_factor(values)
        out[i,0] = scale*values.gradient[i,0]
        out[i,1] = scale*values.gradient[i,1]

    @wp.kernel(enable_backward=False)
    def alpha_viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
                        values: Terms, normal: wp.array(dtype=vec),
                        mu: real, rho0: real, alpha: real, sound: real, nu: real, xi: real,
                        artificial: bool, approach: bool,
                        out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*mass_factor(values)
        vn = v[i,0]*normal[i][0]+v[i,1]*normal[i][1]
        if approach and wp.static(free_slip): vn = wp.min(vn,real(0.0))
        # Reflected free-slip velocity: v_i-v_wall(y)=2*(v_i.n)*n.
        # With y=x_wall-x_i, both x_ij and grad_i W change sign,
        # giving +factor * int(W'/r)*yhat*yhat * relative/rho.
        factor = rho0*real(8.0)*nu
        if artificial: factor = rho0*alpha*sound/xi*h[i]
        coefficient = real(2.0)*mu*factor/rho[i]
        vx,vy = vn*normal[i][0],vn*normal[i][1]
        if wp.static(not free_slip): vx,vy=real(v[i,0]),real(v[i,1])
        A = values.alpha_viscosity
        out[i,0] = coefficient*(A[i,0]*vx+A[i,1]*vy)
        out[i,1] = coefficient*(A[i,1]*vx+A[i,2]*vy)

    @wp.kernel(enable_backward=False)
    def morris_viscosity(v: wp.array2d(dtype=real), values: Terms,
                        normal: wp.array(dtype=vec), mu: real, nu: real,
                        out: wp.array2d(dtype=real)):
        i=wp.tid()
        vx,vy=real(v[i,0]),real(v[i,1])
        if wp.static(free_slip):
            vn=vx*normal[i][0]+vy*normal[i][1]
            vx,vy=vn*normal[i][0],vn*normal[i][1]
        # rho_wall=rho_i: the Morris density ratio is exactly two.
        coefficient=real(4)*nu*mu*mass_factor(values)*values.morris[i]
        out[i,0]=coefficient*vx
        out[i,1]=coefficient*vy

    @wp.func
    def no_slip_balance(vx:real,vy:real,fx:real,fy:real,nx:real,ny:real,d:real,rhoi:real,
                        nu:real,calibration:real,beta:real,dn:real,
                        t0x:real,t0y:real,t0z:real,t1x:real,t1y:real,t1z:real,t2x:real,t2y:real,t2z:real):
        ax,ay=real(0),real(0)
        if nu>real(0) and (t0x!=real(0) or t0y!=real(0) or t0z!=real(0)):
            hx,hy,hz=real(.5)*(t2x-d*t1x),real(.5)*(t2y-d*t1y),real(.5)*(t2z-d*t1z)
            bx,by,bz=t1x-d*t0x,t1y-d*t0y,t1z-d*t0z
            wx,wy=bx*vx+by*vy,by*vx+bz*vy
            cal=calibration
            nup=nu*cal
            mx=nup*(real(1)+(dn-real(1))*nx*nx)+beta*hx
            my=nup*(dn-real(1))*nx*ny+beta*hy
            mz=nup*(real(1)+(dn-real(1))*ny*ny)+beta*hz
            determinant=mx*mz-my*my
            cutoff=real(wp.static(1.e-6 if precision=='float32' else 1.e-12))*(wp.abs(mx*mz)+my*my)
            if d<=real(0) or rhoi<=real(0) or cal<=real(0) or wp.abs(determinant)<=cutoff:
                ax,ay=real(wp.nan),real(wp.nan)
            else:
                rx,ry=d*fx-beta*wx,d*fy-beta*wy
                lx,ly=(mz*rx-my*ry)/determinant,(mx*ry-my*rx)/determinant
                ax=-beta*(wx+hx*lx+hy*ly)/d
                ay=-beta*(wy+hy*lx+hz*ly)/d
        return ax,ay

    @wp.func
    def no_slip_wall(i:int,v:wp.array2d(dtype=real),rho:wp.array(dtype=real),fx:real,fy:real,
                     values:Terms,normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                     support:wp.array(dtype=real),mu:real,rho0:real,nu:real,calibration:real):
        nx,ny=normal[i][0],normal[i][1]
        # Preserve the existing no-slip closure coordinate guard: dx/4, n_h=4.
        # This changes no particle, contact or integration-domain geometry.
        d=wp.max(distance[i],support[i]/real(16))
        t0x,t0y,t0z=real(0),real(0),real(0)
        t1x,t1y,t1z=real(0),real(0),real(0)
        t2x,t2y,t2z=real(0),real(0),real(0)
        beta=real(8)*nu*mu*mass_factor(values)*rho0/rho[i]
        dn=real(3)
        if wp.static(morris):
            M=values.morris_moments
            m0,mx,my=real(M[i,0]),real(M[i,1]),real(M[i,2])
            mxx,mxy,myy=M[i,3],M[i,4],M[i,5]
            t0x,t0z=m0,m0
            t1x=d*m0+nx*mx+ny*my;t1z=t1x
            t2x=d*d*m0+real(2)*d*(nx*mx+ny*my)+nx*nx*mxx+real(2)*nx*ny*mxy+ny*ny*myy;t2z=t2x
            beta=real(2)*nu*mu*mass_factor(values);dn=real(1)
        else:
            A=values.alpha_viscosity_moments
            t0x,t0y,t0z=real(A[i,0]),real(A[i,1]),real(A[i,2])
            gx=nx*A[i,3]+ny*A[i,4]
            gy=nx*A[i,4]+ny*A[i,5]
            gz=nx*A[i,5]+ny*A[i,6]
            t1x,t1y,t1z=d*t0x+gx,d*t0y+gy,d*t0z+gz
            t2x=d*d*t0x+real(2)*d*gx+nx*nx*A[i,7]+real(2)*nx*ny*A[i,8]+ny*ny*A[i,9]
            t2y=d*d*t0y+real(2)*d*gy+nx*nx*A[i,8]+real(2)*nx*ny*A[i,9]+ny*ny*A[i,10]
            t2z=d*d*t0z+real(2)*d*gz+nx*nx*A[i,9]+real(2)*nx*ny*A[i,10]+ny*ny*A[i,11]
        if calibration<real(0):calibration=-calibration*mass_factor(values)
        ax,ay=no_slip_balance(v[i,0],v[i,1],fx,fy,nx,ny,d,rho[i],nu,calibration,beta,dn,
                              t0x,t0y,t0z,t1x,t1y,t1z,t2x,t2y,t2z)
        return vec(ax,ay,real(0))

    @wp.kernel(enable_backward=False)
    def noslip_viscosity(v: wp.array2d(dtype=real), rho: wp.array(dtype=real),
                        fluid: wp.array2d(dtype=real), values: Terms,
                        normal: wp.array(dtype=vec), distance: wp.array(dtype=real), support: wp.array(dtype=real),
                        mu: real, rho0: real, nu: real, calibration: real,
                        out: wp.array2d(dtype=real)):
        i=wp.tid()
        result=no_slip_wall(i,v,rho,fluid[i,0],fluid[i,1],values,normal,distance,support,mu,rho0,nu,calibration)
        out[i,0]=result[0];out[i,1]=result[1]

    from warpSPHCore.type_config import index_t,offset_t

    from warpSPHCore.math.wp_distance import project_mod

    @wp.func
    def no_slip_complement_wall(i:int,x:wp.array2d(dtype=real),v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                       mass:wp.array(dtype=real),h:wp.array(dtype=real),fx:real,fy:real,
                       values:Terms,normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                       neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                       mu:real,nu:real,calibration:real,period:vec):
        if distance[i]>=h[i]:
            return vec(real(0))
        nx,ny=normal[i][0],normal[i][1];d=wp.max(distance[i],h[i]/real(16))
        S0,S1,S2,coverage=real(0),real(0),real(0),real(0)
        for k in range(counts[i]):
            j=neighbors[offsets[i]+k]
            yx,yy=x[j,0]-x[i,0],x[j,1]-x[i,1]
            if period[0]>real(0):
                yx=project_mod(yx,-real(.5)*period[0],real(.5)*period[0])
            if period[1]>real(0):
                yy=project_mod(yy,-real(.5)*period[1],real(.5)*period[1])
            q2=(yx*yx+yy*yy)/(h[i]*h[i])
            if q2<real(1):
                q=wp.sqrt(q2)
                weight=radial_slope(q)*q/(q2+real(.0025))/(h[i]*h[i]*h[i]*h[i])
                apparent=mass[j]/rho[j]
                weight*=apparent*(rho[i]+rho[j])/(real(2)*rho[i])
                st=d+nx*yx+ny*yy
                S0+=weight;S1+=weight*st;S2+=weight*st*st
                coverage+=apparent*radial_kernel(q)/(h[i]*h[i])
        packing=mu*mass_factor(values)
        coverage+=packing*values.occupancy[i]
        blend=wp.clamp((coverage-real(.92))/real(.05),real(0),real(1))
        cal=calibration
        if cal<real(0):cal=-cal*mass_factor(values)
        # A solid-side continuation has positive missing-wall damping and a
        # positive local balance. Coverage alone does not establish either:
        # distorted free-surface neighborhoods can invert these moments.
        # Reject that discrete correction; keep the analytic geometric model.
        complement_G=S0-S1/d
        complement_M=-S2+d*S1
        if complement_G<=real(0) or complement_M<=real(0):blend=real(0)
        # Geometric moments carry packing; discrete moments already carry the
        # actual neighbor volumes. Blend the physical weights, once each.
        M=values.morris_moments
        m0=M[i,0];m1=nx*M[i,1]+ny*M[i,2]
        m2=nx*nx*M[i,3]+real(2)*nx*ny*M[i,4]+ny*ny*M[i,5]
        t0=-blend*S0+(real(1)-blend)*packing*m0
        t1=-blend*S1+(real(1)-blend)*packing*(d*m0+m1)
        t2=blend*(-cal-S2)+(real(1)-blend)*packing*(d*d*m0+real(2)*d*m1+m2)
        ax,ay=no_slip_balance(v[i,0],v[i,1],fx,fy,nx,ny,d,rho[i],nu,cal,real(2)*nu,real(1),
                              t0,real(0),t0,t1,real(0),t1,t2,real(0),t2)
        return vec(ax,ay,real(0))

    @wp.kernel(enable_backward=False)
    def noslip_complement_viscosity(x:wp.array2d(dtype=real),v:wp.array2d(dtype=real),rho:wp.array(dtype=real),
                       mass:wp.array(dtype=real),h:wp.array(dtype=real),fluid:wp.array2d(dtype=real),
                       values:Terms,normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                       neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                       lower:wp.array(dtype=real),upper:wp.array(dtype=real),periodic:wp.array(dtype=bool),
                       mu:real,nu:real,calibration:real,out:wp.array2d(dtype=real)):
        i=wp.tid()
        period=vec(real(0))
        for axis in range(2):
            if periodic[axis]:
                period[axis]=upper[axis]-lower[axis]
        result=no_slip_complement_wall(i,x,v,rho,mass,h,fluid[i,0],fluid[i,1],values,normal,distance,
            neighbors,offsets,counts,mu,nu,calibration,period)
        out[i,0]=result[0];out[i,1]=result[1]

    @wp.kernel(module="unique",enable_backward=False)
    def ac_momentum(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                    p: wp.array(dtype=real), rho: wp.array(dtype=real), nu: wp.array(dtype=real), h: wp.array(dtype=real), plan: Any,
                    fluid_pressure: wp.array2d(dtype=real), fluid_viscosity: wp.array2d(dtype=real),
                    body_force: wp.array2d(dtype=real), values: Terms,
                    edges: wp.array3d(dtype=real), masks: Any, pressure_term: wp.int32, relaxation: wp.array(dtype=real),
                    mu: real, rho0: real, direction: vec, magnitude: real,normal:wp.array(dtype=vec),distance:wp.array(dtype=real),
                    neighbors:wp.array(dtype=index_t),offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
                    mass:wp.array(dtype=real),calibration:real,complement:bool,out: wp.array2d(dtype=real)):
        i=wp.tid()
        factor=real(1)
        if wp.static(edge_relax):factor=relaxation[i]
        wall=ac_force(i,x,v,p,rho,nu,h,plan,values,edges,masks,pressure_term,factor,mu,rho0,direction,magnitude)
        if wp.static(ac_moment_viscosity):
            visc=vec(real(0))
            if complement:
                visc=no_slip_complement_wall(i,x,v,rho,mass,h,fluid_viscosity[i,0],fluid_viscosity[i,1],
                    values,normal,distance,neighbors,offsets,counts,mu,nu[i],calibration,vec(real(0)))
            else:
                visc=no_slip_wall(i,v,rho,fluid_viscosity[i,0],fluid_viscosity[i,1],values,normal,distance,h,mu,rho0,nu[i],calibration)
            wall+=visc
        out[i,0]=fluid_pressure[i,0]+fluid_viscosity[i,0]+body_force[i,0]+wall[0]
        out[i,1]=fluid_pressure[i,1]+fluid_viscosity[i,1]+body_force[i,1]+wall[1]

    @wp.kernel(enable_backward=False)
    def contacts(x: wp.array2d(dtype=real), kinds: wp.array(dtype=wp.int32),
                 d: wp.array(dtype=real), n: wp.array(dtype=vec), feature: wp.array(dtype=int),
                 failure: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        i = wp.tid()
        out[i,0] = x[i,0]-d[i]*n[i][0]
        out[i,1] = x[i,1]-d[i]*n[i][1]
        if feature[i]<0:
            out[i,0] = x[i,0]
            out[i,1] = x[i,1]
            if kinds[i]==0: wp.atomic_max(failure,0,1)

    @wp.kernel(enable_backward=False)
    def pressure_gravity(x: wp.array2d(dtype=real), kinds: wp.array(dtype=wp.int32),
                         contact: wp.array2d(dtype=real), gravity: wp.array2d(dtype=real),
                         values: Terms, mass: real, body: vec, out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = mass*mass_factor(values)
        gx, gy = body[0], body[1]
        if gravity.shape[0]:
            gx += gravity[i,0]
            gy += gravity[i,1]
        G, F = values.gradient, values.first_moment_gradient
        offset = (x[i,0]-contact[i,0])*gx+(x[i,1]-contact[i,1])*gy
        ax = -scale*(gx*F[i,0]+gy*F[i,2]+offset*G[i,0])
        ay = -scale*(gx*F[i,1]+gy*F[i,3]+offset*G[i,1])
        if kinds[i]!=0: ax,ay=real(0.0),real(0.0)
        out[i,0] = ax
        out[i,1] = ay

    @wp.kernel(enable_backward=False)
    def shift(m: wp.array(dtype=real), rho: wp.array(dtype=real), h: wp.array(dtype=real),
              values: Terms, mu: real, rho0: real, R: real, prefactor: real,
              out: wp.array2d(dtype=real)):
        i = wp.tid()
        mu = mu*mass_factor(values)
        q = wp.sqrt(m[i]/rho0)/real(kernel_scale)/h[i]
        w0 = radial_kernel(q)/(h[i]*h[i])
        tensile = R/(w0*w0*w0*w0)/real(5.0)
        scale = mu*prefactor*rho0/rho[i]
        G, P = values.gradient, values.power5_gradient
        out[i,0] = scale*(G[i,0]+tensile*P[i,0])
        out[i,1] = scale*(G[i,1]+tensile*P[i,1])

    @wp.kernel(enable_backward=False)
    def characteristic(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real), h: wp.array(dtype=real),
                       edges: wp.array3d(dtype=real), mu: real, status: wp.array(dtype=int),
                       out: wp.array(dtype=real)):
        i=wp.tid();result=real(0)
        relative=ghost_relative(i,x,v,edges)
        for e in range(4):
            dx=edges[e,1,0]-edges[e,0,0];dy=edges[e,1,1]-edges[e,0,1]
            normal=vec(-dy,dx,real(0))/wp.sqrt(dx*dx+dy*dy)
            distance=(x[i,0]-edges[e,0,0])*normal[0]+(x[i,1]-edges[e,0,1])*normal[1]
            result=wp.max(result,cap_max(relative,normal,distance,h[i]))
        if mu<=real(0):result=real(0)
        if status[0]!=0:result=real(wp.nan)
        out[i]=result

    @wp.kernel(enable_backward=False)
    def fixed_ghost_velocity(v: wp.array2d(dtype=real), h: wp.array(dtype=real),
                             distance: wp.array(dtype=real), normal: wp.array(dtype=vec),
                             moments: Terms, mu: real, status: wp.array(dtype=int),
                             axes: wp.array(dtype=vec)):
        i = wp.tid()
        relative = vec(real(0))
        if status[0] == 0 and mu > real(0) and distance[i] < h[i]:
            v_i = vec(v[i,0], v[i,1], real(0))
            # The mirror law uses the integrated normal. The closest physical
            # normal supplies its direction when the gradient vanishes.
            n = vec(moments.gradient[i,0], moments.gradient[i,1], real(0))
            if wp.length(n) > real(0):
                n = wp.normalize(n)
            else:
                n = normal[i]
            v_normal = wp.dot(v_i, n) * n
            relative = -real(2) * v_i + v_normal
            if wp.static(free_slip):
                relative = -real(2) * v_normal
        axes[i] = relative

    @wp.kernel(enable_backward=False)
    def remap(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real), rho: wp.array(dtype=real),
              delta: wp.array2d(dtype=real), values: Terms, edges: wp.array3d(dtype=real),
              mu: real, rho0: real, gravity: vec, magnitude: real, do_p: bool, do_v: bool,
              p_out: wp.array(dtype=real), v_out: wp.array2d(dtype=real)):
        i=wp.tid();weight=mu*mass_factor(values)*rho0/rho[i]
        G,F=values.gradient,values.first_moment_gradient
        if do_p:
            gx=rho0*gravity[0]*magnitude;gy=rho0*gravity[1]*magnitude
            dp=(gx*F[i,0]+gy*F[i,2])*delta[i,0]+(gx*F[i,1]+gy*F[i,3])*delta[i,1]
            p_out[i]+=weight*dp
        if do_v:
            relative=ghost_relative(i,x,v,edges)
            gain=weight*(G[i,0]*delta[i,0]+G[i,1]*delta[i,1])
            v_out[i,0]+=relative[0]*gain;v_out[i,1]+=relative[1]*gain

    @wp.kernel(enable_backward=False)
    def ac_contact_velocity(x: wp.array2d(dtype=real), v: wp.array2d(dtype=real),
                            h: wp.array(dtype=real), edges: wp.array3d(dtype=real),
                            status: wp.array(dtype=int), mu: real, dx: real,
                            distance: real, ramp: real, bounce: bool,
                            out: wp.array2d(dtype=real)):
        i=wp.tid();cx,cy=real(0),real(0)
        # Independent rectangle face constraints. Use the original velocity
        # for every face, never an averaged corner normal or sequential flip.
        for e in range(4):
            ex=edges[e,1,0]-edges[e,0,0];ey=edges[e,1,1]-edges[e,0,1]
            length=wp.sqrt(ex*ex+ey*ey);nx,ny=-ey/length,ex/length
            d=(x[i,0]-edges[e,0,0])*nx+(x[i,1]-edges[e,0,1])*ny
            vn=v[i,0]*nx+v[i,1]*ny
            factor=real(0)
            if bounce:
                if wp.abs(d)<distance*dx:
                    factor=real(2)
                    if ramp>real(0):
                        t=wp.clamp((wp.abs(d)-(real(1)-ramp)*distance*dx)/(ramp*distance*dx),real(0),real(1))
                        factor*=real(1)-t*t*t*(real(10)-real(15)*t+real(6)*t*t)
            elif d<real(.25)*dx and d<h[i]:
                factor=real(3)-real(4)*wp.clamp(real(.5)+d/dx,real(.25),real(1))
            if vn<real(0) and mu>real(0):
                cx-=factor*vn*nx;cy-=factor*vn*ny
        if bounce:cx+=v[i,0];cy+=v[i,1]
        if status[0]!=0:cx,cy=real(wp.nan),real(wp.nan)
        out[i,0]=cx;out[i,1]=cy

    @wp.kernel(enable_backward=False)
    def impulse(v: wp.array2d(dtype=real), d: wp.array(dtype=real), normal: wp.array(dtype=vec),
                feature: wp.array(dtype=int), values: Terms, mu: real, dx: real,
                wall_velocity: wp.array(dtype=vec), out: wp.array2d(dtype=real)):
        i = wp.tid()
        scale = real(0.)
        if feature[i] >= 0 and mu*values.occupancy[i] > real(1.e-9) and d[i] < real(.25)*dx:
            vx, vy = real(v[i,0]), real(v[i,1])
            if wp.static(rigid_motion):
                vx -= wall_velocity[i][0]
                vy -= wall_velocity[i][1]
            vn = vx*normal[i][0] + vy*normal[i][1]
            f = real(3.) - real(4.)*wp.clamp(real(.5)+d[i]/dx,real(.25),real(1.))
            scale = -f*wp.min(real(0.),vn)
        out[i,0] = scale*normal[i][0]
        out[i,1] = scale*normal[i][1]

    @wp.kernel(enable_backward=False)
    def cover(fluid: wp.array2d(dtype=real), h: wp.array(dtype=real), values: Terms,
              near: wp.array(dtype=bool), mu: real, dx: real, axis2: wp.array2d(dtype=real),
              axis3: wp.array(dtype=vec), use_cone: wp.array(dtype=bool)):
        i = wp.tid()
        x, y = real(fluid[i,0]), real(fluid[i,1])
        nw=mu/(dx*dx)
        if near[i]:
            scale = nw*(real(math.pi)/real(3))*h[i]*h[i]*h[i]
            x = x-scale*values.cone_gradient[i,0]
            y = y-scale*values.cone_gradient[i,1]
        norm = wp.sqrt(x*x+y*y)
        use_cone[i] = norm>real(1.e-12)
        ax, ay = real(0.0), real(0.0)
        if norm>real(0.0):
            ax, ay = x/norm, y/norm
        axis2[i,0] = ax
        axis2[i,1] = ay
        # The zero-cover branch uses the full disk count. Its unused partial
        # sector still gets a valid direction, avoiding an undefined-axis guard.
        if norm==real(0.0): ax = real(1.0)
        axis3[i] = vec(ax,ay,real(0.0))

    @wp.kernel(enable_backward=False)
    def detect(count: wp.array(dtype=real), all_count: wp.array(dtype=int), area: wp.array(dtype=real),
               values: Terms, near: wp.array(dtype=bool), use_cone: wp.array(dtype=bool),
               mu: real, dx: real, raw: wp.array(dtype=bool), mask: wp.array(dtype=real)):
        i = wp.tid()
        nw=mu/(dx*dx)
        total = real(all_count[i]-1)
        wedge = real(count[i])
        if near[i]:
            total = total+nw*values.support[i]
            wedge = wedge+nw*area[i]
        if use_cone[i]: total = wedge
        raw[i] = total<real(.5)
        mask[i] = real(0.0)
        if raw[i]: mask[i] = real(1.0)

    @wp.kernel(enable_backward=False)
    def pinv(fluid: wp.array3d(dtype=real), values: Terms, mu: real,
             lam: wp.array(dtype=real), L: wp.array3d(dtype=real)):
        i = wp.tid()
        F = values.first_moment_gradient
        a = fluid[i,0,0]+mu*F[i,0]
        b = fluid[i,1,0]+mu*F[i,2]
        d = fluid[i,1,1]+mu*F[i,3]
        mid = real(.5)*(a+d)
        delta = real(.5)*(a-d)
        disc = wp.sqrt(delta*delta+b*b)
        l1, l2 = mid+disc, mid-disc
        lam[i] = wp.min(wp.abs(l1),wp.abs(l2))
        ux, uy = b, l1-a
        vx, vy = l1-d, b
        if ux*ux+uy*uy < vx*vx+vy*vy: ux,uy = vx,vy
        norm = wp.sqrt(ux*ux+uy*uy)
        if norm>real(0.0): ux,uy = ux/norm,uy/norm
        else: ux,uy = real(1.0),real(0.0)
        eps = real(1.1920928955078125e-7)
        if wp.static(precision=='float64'): eps = real(2.220446049250313e-16)
        cut = real(2.0)*eps*wp.max(wp.abs(l1),wp.abs(l2))
        c1, c2 = real(0.0),real(0.0)
        if wp.abs(l1)>cut: c1 = real(1.0)/l1
        if wp.abs(l2)>cut: c2 = real(1.0)/l2
        L[i,0,0] = c1*ux*ux+c2*uy*uy
        L[i,0,1] = (c1-c2)*ux*uy
        L[i,1,0] = (c1-c2)*ux*uy
        L[i,1,1] = c1*uy*uy+c2*ux*ux

    @wp.kernel(enable_backward=False)
    def normals(gradient: wp.array2d(dtype=real), out: wp.array2d(dtype=real)):
        i = wp.tid()
        x,y = gradient[i,0],gradient[i,1]
        norm = wp.max(wp.sqrt(x*x+y*y),real(1.e-12))
        out[i,0] = -x/norm
        out[i,1] = -y/norm

    return SimpleNamespace(lattice_value=lattice_value, real=real, vec=vec, Terms=Terms,
        characteristic=characteristic, fixed_ghost_velocity=fixed_ghost_velocity, remap=remap, ac_contact_velocity=ac_contact_velocity, cap_max=cap_max, ghost_relative=ghost_relative, contacts=contacts, pressure_gravity=pressure_gravity, density=density, gradient=gradient, alpha_viscosity=alpha_viscosity, morris_viscosity=morris_viscosity, no_slip_wall=no_slip_wall, no_slip_complement_wall=no_slip_complement_wall, noslip_viscosity=noslip_viscosity, noslip_complement_viscosity=noslip_complement_viscosity, cover=cover, detect=detect, pinv=pinv, normals=normals, near=near, continuity=continuity, pressure_rate=pressure_rate, ac_force=ac_force, ac_force_coupled=ac_force_coupled, lattice_factor=mass_factor, ac_momentum=ac_momentum, pressure=pressure, viscosity=viscosity, shift=shift, impulse=impulse)


def _stream(state):
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(state.positions.device))) if state.positions.is_cuda else nullcontext()


def _ac_viscosity_key(scheme):
    # Validate Python configuration before comparing cache keys: tensor equality
    # would otherwise request a host truth value (and possibly synchronize CUDA).
    from ...enumTypes import ViscosityTerm
    if not isinstance(scheme.viscousTerm,ViscosityTerm):
        raise ValueError('viscousTerm must be a fixed ViscosityTerm')
    if not isinstance(getattr(scheme,'wallViscosityClosure','alphaMirror'),str) or not isinstance(getattr(scheme,'fluxbridgeWallBC','freeSlip'),str):
        raise ValueError('Viscosity wall choices must be fixed strings')
    calibrations=(getattr(scheme,'morrisCalibration',None),getattr(scheme,'alphaCalibration',None))
    if any(c is not None and (not isinstance(c,(int,float)) or not math.isfinite(c) or c<=0) for c in calibrations):
        raise ValueError('Viscosity calibration must be a positive fixed scalar')
    complement=getattr(scheme,'complementMoments',None)
    if complement is not None and not isinstance(complement,bool):
        raise ValueError('complementMoments must be a fixed bool')
    return (scheme.viscousTerm,getattr(scheme,'wallViscosityClosure','alphaMirror'),complement,
            *calibrations,getattr(scheme,'fluxbridgeWallBC','freeSlip'))


class FluxBridgeWall:
    """One body set, its named terms and the live physical wall quantities.

    Bodies are the case's fixed walls (``scheme.fluxbridgeBodies``, Body
    objects) together with the rigid bodies' typed geometry. Updates are explicit: :meth:`update` refreshes the particle grid, the
    moving bodies, the named terms and the requested contact for one particle
    state. :meth:`check` reads the one wall status; solvers call it once per
    step.
    """
    def __init__(self, state, config, scheme, *, acsph_momentum=False, acsph_smoothing=False, acsph_contacts=False):
        from warpSPHBoundaries import Body, BodySet, Evaluator
        from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots
        from warpSPHCore.kernels import sphKernelScale

        kernel_name = wall_kernel_name(config.kernel)
        from ...configurations.moduleConfigurations.gravity import GravityType
        # Fixed case controls are Python configuration, never device values
        # extracted to build kernel arguments. Live tensor controls need a typed
        # input contract before extending this consumer.
        self.acsph_pressure = hasattr(scheme,'acParams')
        self.ac_pressure_term = scheme.pressureForceTerm.value if self.acsph_pressure else 1
        self.unilateral = self.acsph_pressure and scheme.acParams.cavitationProjection=='wall'
        self.edge_relax=('off','zero','lambda').index(scheme.acParams.wallPressureEdgeRelax) if self.acsph_pressure else 0
        if self.edge_relax and scheme.acParams.cavitationProjection!='off':
            raise ValueError('wallPressureEdgeRelax is mutually exclusive with cavitationProjection')
        if self.unilateral and self.ac_pressure_term!=1:
            raise ValueError("cavitationProjection='wall' requires nonConservative pressure")
        self.acsph_step = self.acsph_pressure and bool(getattr(scheme,'_fluxbridgeACStep',False))
        self.acsph_surface = self.acsph_step and scheme.surfaceDetectionConfig.active
        self.acsph_smoothing = self.acsph_pressure and (acsph_smoothing or self.acsph_step)
        self.acsph_momentum = self.acsph_pressure and (acsph_momentum or self.acsph_smoothing or self.unilateral or self.edge_relax)
        self.acsph_shifting = self.acsph_step and scheme.shiftProperties.active
        if self.acsph_pressure:
            if kernel_name != 'w2' or config.domain.dim != 2:
                raise NotImplementedError('ACSPH pressure evolution currently requires 2D C2 walls')
        g = scheme.gravityConfig
        if g.type != GravityType.Directional:
            raise NotImplementedError('FluxBridge wall pressure requires directional gravity')
        self.live_delta_gravity = isinstance(g.direction, torch.Tensor)
        if self.live_delta_gravity and (self.acsph_pressure or getattr(scheme, 'fluxbridgeProjection', False)):
            raise NotImplementedError('Live gravity is supported by the delta-SPH wall pressure law')
        fixed = tuple(getattr(scheme, 'fluxbridgeBodies', ()))
        rigid = tuple(getattr(scheme, 'rigidBodies', ()) or ())
        analytic = tuple(body for body in rigid if getattr(body, 'representation', None) is not None)
        if any(not isinstance(body, Body) for body in fixed):
            raise TypeError('Analytic walls require Body declarations')
        if analytic and len(analytic) != len(rigid):
            raise ValueError('All coupled rigid bodies must declare their analytic geometry')
        self.rigid_bodies = analytic
        self._declared_geometry = (*fixed, *(body.representation for body in analytic))
        # Static domain metadata, read once at construction.
        self.periodic = tuple(bool(value) for value in config.domain.periodic.tolist())
        body_force = getattr(scheme, 'bodyForce', None)
        self.wall_body_force = (0., 0.)
        if body_force is not None:
            if (not isinstance(body_force, (tuple, list)) or len(body_force) != 2 or
                    not all(isinstance(x, (int, float)) and math.isfinite(x) for x in body_force)):
                raise TypeError('FluxBridge body force requires two fixed finite numeric components')
            at_wall = getattr(scheme, 'bodyForceAtWall', True)
            if not isinstance(at_wall, bool):
                raise TypeError('bodyForceAtWall requires a fixed bool')
            if at_wall:
                self.wall_body_force = tuple(body_force)
        controls = (getattr(scheme, 'analyticWallMass', 1.), scheme.fluid.restDensity, g.magnitude)
        if not self.live_delta_gravity:
            controls += tuple(g.direction)
        if not self.acsph_pressure:
            controls += (scheme.fluid.fixedSoundSpeed, scheme.diffusionParams.inviscidAlpha,
                         getattr(scheme.diffusionParams, 'viscidNu', 0.))
        if any(isinstance(value, torch.Tensor) for value in controls):
            raise NotImplementedError('First FluxBridge consumer requires fixed numeric configuration controls')
        self.dtype = state.positions.dtype
        if self.dtype not in (torch.float32, torch.float64):
            raise TypeError('FluxBridge walls require FP32 or FP64 state')
        self.torch_device = state.positions.device
        if self.live_delta_gravity:
            self._live_gravity_direction(g.direction)
        self.precision = 'float32' if self.dtype == torch.float32 else 'float64'
        self.projection = (bool(getattr(scheme,'fluxbridgeProjection',False)) or self.acsph_pressure) and not self.acsph_surface
        self.delta_shifting = not (self.acsph_pressure or self.projection) and getattr(
            getattr(scheme, 'shiftProperties', None), 'active', True)
        if self.acsph_pressure:
            self.ac_viscosity_key=_ac_viscosity_key(scheme)
            from ...enumTypes import ViscosityTerm
            if scheme.viscousTerm not in (ViscosityTerm.monaghanGingold,ViscosityTerm.morris1997):
                raise NotImplementedError('Canonical ACSPH requires MG or Morris physical viscosity')
            self.morris=scheme.viscousTerm==ViscosityTerm.morris1997
            self.closure=getattr(scheme,'wallViscosityClosure','alphaMirror')
            self.moment_viscosity=self.closure=='noslipMoment'
            if self.closure not in ('mirror','alphaMirror','noslipMoment'):raise ValueError('Unsupported FluxBridge viscosity closure')
            if self.moment_viscosity and getattr(scheme,'fluxbridgeWallBC','freeSlip')!='noSlip':
                raise ValueError('noslipMoment requires a noSlip wall')
            self.complement_moments=self.moment_viscosity and bool(getattr(scheme,'complementMoments',self.morris))
            if self.complement_moments and not self.morris:raise ValueError('The discrete-complement model requires Morris viscosity')
            self.calibration=getattr(scheme,'morrisCalibration',None) if self.morris else getattr(scheme,'alphaCalibration',None)
            automatic=self.calibration is None and self.morris
            if self.calibration is None:self.calibration=1.
            if not isinstance(self.calibration,(int,float)) or self.calibration<=0:raise ValueError('Viscosity calibration must be a positive fixed scalar')
            if automatic:self.calibration=-1.
        else:
            from ...enumTypes import ViscosityTerm
            self.morris = not scheme.diffusionParams.inviscid and getattr(scheme.diffusionParams,'viscousTerm',ViscosityTerm.monaghanGingold)==ViscosityTerm.morris1997
            self.closure = getattr(scheme,'wallViscosityClosure','alphaMirror' if self.projection else 'mirror')
            self.moment_viscosity = self.closure=='noslipMoment'
            self.free_slip = getattr(scheme,'fluxbridgeWallBC','freeSlip')=='freeSlip'
            if self.moment_viscosity and (scheme.diffusionParams.inviscid or self.free_slip):
                raise ValueError('noslipMoment requires physical viscosity and a noSlip wall')
            if self.closure not in ('mirror','alphaMirror','noslipMoment'):
                raise ValueError('Unsupported FluxBridge viscosity closure')
            self.calibration = getattr(scheme,'morrisCalibration',None) if self.morris else getattr(scheme,'alphaCalibration',None)
            automatic_calibration=self.calibration is None and self.morris
            if self.calibration is None:self.calibration=1.
            if not isinstance(self.calibration,(int,float)) or self.calibration<=0:
                raise ValueError('Viscosity calibration must be a positive fixed scalar')
            if automatic_calibration:self.calibration=-1.
            self.complement_moments=self.moment_viscosity and getattr(scheme,'complementMoments',self.morris)
            if self.complement_moments and not self.morris:
                raise ValueError('The discrete-complement model is defined for Morris viscosity')
        if self.acsph_momentum:
            if getattr(scheme,'fluxbridgeWallBC','freeSlip') not in ('freeSlip','noSlip'):
                raise ValueError('ACSPH momentum requires freeSlip or noSlip')
        self.free_slip = getattr(scheme,'fluxbridgeWallBC','freeSlip')=='freeSlip'
        self._kernel_options=(self.precision, bool(getattr(scheme, 'fluxbridgeLatticeNormalization', False)),
                              self.morris,self.free_slip,self.acsph_surface)
        self._ac_kernel_options=dict(ac_moment_viscosity=self.acsph_pressure and self.moment_viscosity)
        if kernel_name != 'w2':
            if self.complement_moments:
                raise NotImplementedError(f'{config.kernel.name} discrete Morris complement is unavailable')
            if self.moment_viscosity and self.calibration < 0:
                raise NotImplementedError(f'{config.kernel.name} automatic Morris moment calibration is unavailable')
            if self.rigid_bodies:
                raise NotImplementedError(f'{config.kernel.name} moving-wall pressure and continuity are unavailable')
        self._kernel_extras = dict(live_delta_gravity=self.live_delta_gravity, rigid_motion=bool(self.rigid_bodies),
                                   kernel_name=kernel_name, kernel_scale=float(sphKernelScale(config.kernel.value, 2)),
                                   lattice_support=float(getattr(config, 'n_h', 4.)))
        self.k = _kernels(*self._kernel_options, **self._ac_kernel_options, **self._kernel_extras)
        self.device = wp.get_device(str(state.positions.device))
        self.n = state.positions.shape[0]
        self.wm = float(getattr(scheme, 'analyticWallMass', 1.0))
        self.support = state.supports  # live selected-type array; no scalar readback
        # Retain fixed controls, not the scheme that owns this consumer.
        # This keeps array lifetimes acyclic through interpreter teardown.
        self.scheme = SimpleNamespace(fluid=scheme.fluid, diffusionParams=getattr(scheme,'diffusionParams',None),
                                      gravityConfig=scheme.gravityConfig)
        self.config = SimpleNamespace(kernel=config.kernel)
        self.alpha_viscosity = not self.morris and (self.moment_viscosity if self.acsph_pressure else self.closure in ('alphaMirror','noslipMoment'))
        # ACSPH reads contact only for requested contacts and moment viscosity.
        contact_policy = self.acsph_pressure and (scheme.acParams.cavitationProjection in ('contact', 'vicinity')
                                                   or scheme.acParams.isolatedZeroPressure)
        self.has_contact = not self.acsph_pressure or acsph_contacts or contact_policy or self.moment_viscosity

        # Bodies: rigid bodies take their poses from the integrator at every update.
        bodies = tuple(Body(body.representation, moving=True) for body in analytic) + fixed
        if any(body.moving for body in fixed):
            raise ValueError('Declare moving geometry on a rigid body so the integrator supplies its pose and velocity')
        if any(body.geometry.device != self.device or body.geometry.precision != self.precision for body in bodies):
            raise TypeError('FluxBridge geometry and particles must share dtype and device')
        self.domain = tuple(wp.from_torch(a) for a in (config.domain.min, config.domain.max, config.domain.periodic))
        self.bodies = BodySet(bodies, domain_min=self.domain[0], domain_max=self.domain[1], periodic=self.periodic)
        kinds = {body.kind for body in bodies}
        if self.acsph_pressure:
            # The ACSPH wall laws use the four directed faces of one container.
            container = (not self.rigid_bodies and len(bodies) == 1 and kinds == {'edges'} and not any(self.periodic)
                         and bodies[0].geometry.solid == 'outside' and bodies[0].geometry.element_count == 4)
            if not container:
                raise NotImplementedError('ACSPH walls require one fixed four-edge polygon container in a nonperiodic domain')
        else:
            if self.rigid_bodies:
                if (self.closure != 'noslipMoment' or not self.complement_moments or scheme.shiftProperties.active):
                    raise NotImplementedError('Rigid coupling requires the Morris no-slip complement and external shifting disabled')
                if self.projection and (scheme.iisph.boundaryPressure != 'self'
                        or getattr(getattr(scheme, 'dfsph', None), 'pressureBoundary', 'native') != 'native'):
                    raise NotImplementedError('Rigid projection requires self pressure on the analytic wall')
                if self.projection and self.wall_body_force != (0., 0.):
                    raise NotImplementedError('Rigid projection does not support body-force pressure continuation into the solid')

        radius = (state.supports.amax() if self.n else (config.domain.max-config.domain.min).amin()*.25).reshape(1)
        domain = SimpleNamespace(dim=2, min=self.domain[0], max=self.domain[1], periodic=self.domain[2])
        self.slots = makeHashMapSlots(self.n, domain, wp.from_torch(radius), device=self.device)
        self._grid_radius = wp.to_torch(self.slots.radius)
        self._has_stationary_search = any(not group.moving for group in self.bodies.groups)
        self.config_domain=config.domain
        self.grid = self.slots.hashMap

        terms, actions = self._requests()
        body_terms = tuple(name for name in terms if name in
                           ('gradient', 'first_moment_gradient', 'hessian', 'alpha_viscosity',
                            'alpha_viscosity_moments', 'morris', 'morris_moments')
                           or (name == 'occupancy' and self.complement_moments)) if 'body_terms' in actions else ()
        self.evaluator = Evaluator(self.bodies, terms, kernel=kernel_name, particle_grid=self.grid,
                                   cell_width=self.slots.hCell, support_bound=self.slots.radius, actions=actions, body_terms=body_terms)
        self.terms = bind_terms(self.evaluator)
        self.status = self.evaluator.failure
        self.plan = self.edges = None
        self.positive_gradient=None
        self.positive_coupling=None
        self.pressure_curvature=None
        if self.acsph_pressure:
            # One fixed nonperiodic container: the Warp positive-affine hooks
            # own its world edge cycle and their plan.
            hooks = self.evaluator.positive_affine()
            self.plan, self.edges = hooks.plan, hooks.edges
            if self.unilateral or self.edge_relax:
                if not self.acsph_momentum:raise ValueError('Unilateral pressure requires the shared force moments')
                self.positive_gradient=hooks.positive_gradient
                self.positive_coupling=hooks.positive_pressure
                self.pressure_curvature=hooks.pressure_curvature
                self.k=_kernels(*self._kernel_options,**self._ac_kernel_options,**self._kernel_extras,positive=self.positive_gradient,
                                unilateral=self.unilateral,edge_relax=bool(self.edge_relax),positive_coupling=self.positive_coupling)
        # Packing and the lattice normalization are fixed physical controls.
        self.lattice = getattr(scheme, '_wallLatticeFactor', None)
        if self.lattice is None:
            self.lattice = torch.empty(1, device=self.torch_device, dtype=self.dtype)
            wp.launch(self.k.lattice_value, 1, [wp.from_torch(self.lattice)], device=self.device)
        self.terms.lattice = wp.from_torch(self.lattice)
        if self.calibration < 0:
            from .viscosityCalibration import morrisLatticeFactor
            self.calibration = -morrisLatticeFactor(config.kernel, getattr(config, 'n_h', 4.))
        if self.has_contact:
            contact = self.evaluator.contact
            self.distance, self.normal, self.feature = contact.distance, contact.normal, contact.feature
        if not self.projection:
            self.axes = wp.empty(self.n, dtype=self.k.vec, device=self.device)
            self.halves = wp.full(self.n, scheme.surfaceDetectionConfig.barecascoThreshold/2, dtype=self.k.real, device=self.device)
            self.area = wp.empty(self.n, dtype=self.k.real, device=self.device)
        # The solver consumes Torch tensors. Allocate its requested physical
        # outputs once in Torch and expose exact-type zero-copy Warp views.
        # This avoids NumPy's CPU adapter and Python DLPack deleter lifetimes.
        shapes = {'pressure_rate':(self.n,)} if self.acsph_pressure else {'viscosity':(self.n,2),'density':(self.n,),'gradient':(self.n,2)}
        if self.acsph_momentum: shapes['ac_momentum']=(self.n,2)
        if self.acsph_smoothing: shapes['pressure_smoothing']=(self.n,)
        if not self.projection:
            names=('cover','normals') if self.acsph_step else ('pressure','impulse','cover','normals')
            if self.delta_shifting:
                names += ('shift',)
            shapes.update({name:(self.n,2) for name in names})
            shapes.update({'lambda':(self.n,), 'renorm':(self.n,2,2), 'mask':(self.n,)})
            if not self.acsph_step: shapes['continuity']=(self.n,)
        self.contact_pressure = not self.acsph_pressure and getattr(getattr(scheme,'iisph',None),'boundaryPressure','self')=='contactShepard'
        if not self.acsph_pressure and (self.projection or self.contact_pressure):
            shapes['pressure_gravity']=(self.n,2)
        if self.contact_pressure:
            shapes['contacts']=(self.n,2)
            self.coverage_failure_view = torch.empty(1,dtype=torch.int32,device=self.torch_device)
            self.coverage_failure = wp.from_torch(self.coverage_failure_view,requires_grad=False)
        self.output_views = {name:torch.empty(shape,dtype=self.dtype,device=self.torch_device) for name,shape in shapes.items()}
        self.outputs = {name:wp.from_torch(value,requires_grad=False) for name,value in self.output_views.items()}
        if not self.projection:
            self.use_cone = wp.empty(self.n,dtype=bool,device=self.device)
            self.raw_surface_view = torch.empty(self.n,dtype=torch.bool,device=self.torch_device)
            self.raw_surface = wp.from_torch(self.raw_surface_view,requires_grad=False)
            self.near_wp = wp.empty(self.n,dtype=bool,device=self.device)
        if self.rigid_bodies:
            self._rigid_k = _rigid_kernels(self.precision)
            if not self.projection:
                self._rigid_affine_direction = wp.empty(2,dtype=self.k.real,device=self.device)
                self._moments = wp.empty((self.n,6),dtype=self.k.real,device=self.device)
            self._morris_rows = wp.empty((self.n,4),dtype=self.k.real,device=self.device)
            self.spacing = float(config.dx)
            self.nu = float(scheme.diffusionParams.viscidNu)
            if not (math.isfinite(self.spacing) and self.spacing > 0 and math.isfinite(self.calibration)
                    and math.isfinite(self.nu) and self.nu >= 0):
                raise ValueError('Rigid Morris controls require finite calibration, positive spacing and nonnegative viscosity')
            count = len(self.rigid_bodies)
            loads = torch.empty((2, self.bodies.count, 3), dtype=self.dtype, device=self.torch_device)
            self.rigid_loads = loads[:, :count]
            pressure, viscosity = loads.unbind(0)
            self._body_controls = torch.zeros_like(pressure) if count < self.bodies.count else None
            self._rigid_pressure = wp.from_torch(pressure)
            self._rigid_viscosity = wp.from_torch(viscosity)
        self.generation = 0
        self.update(state)

    def _requests(self):
        """Named terms and actions this wall's laws consume."""
        morris, moments, alpha = self.morris, self.moment_viscosity, self.alpha_viscosity
        rigid = bool(self.rigid_bodies)
        viscosity = ()
        if morris and not rigid:
            viscosity = ('morris_moments',) if moments else ('morris',)
        elif alpha:
            viscosity = ('alpha_viscosity_moments',) if moments else ('alpha_viscosity',)
        if self.acsph_pressure:
            terms = ['gradient']
            if self.acsph_momentum:
                terms.append('first_moment_gradient')
                if not morris and not moments:
                    terms.append('alpha_viscosity')
                terms += [t for t in viscosity if t not in terms]
            if self.acsph_surface:
                terms += ['cone_gradient', 'support']
            if self.acsph_shifting:
                terms.append('power5_gradient')
            if self.acsph_momentum and self.complement_moments:
                terms.append('occupancy')
        elif self.projection:
            terms = ['occupancy', 'gradient', 'first_moment_gradient']
            if not alpha and not morris:
                terms.append('hessian')
            terms += list(viscosity)
        else:
            terms = ['occupancy', 'gradient', 'first_moment_gradient', 'cone_gradient', 'hessian', 'support']
            if self.delta_shifting:
                terms.append('power5_gradient')
            terms += list(viscosity)
        actions = ['contact'] if self.has_contact else []
        if self.bodies.count > 1 and not rigid:
            actions.append('body_terms')
        if not self.projection:
            actions.append('sector_area')
        if self.delta_shifting:
            actions.append('directional_speed')
        if rigid:
            actions += ['rigid_gradient'] if self.projection else ['rigid_moments']
            actions.append('rigid_morris')
        return tuple(terms), tuple(actions)

    def rigid_gradient(self, state, values, out, mode):
        with _stream(state):
            controls, result = values, out
            if self._body_controls is not None:
                if mode == 'transpose':
                    result = self._body_controls
                else:
                    controls = self._body_controls
                    controls.zero_()
                    controls[:len(self.rigid_bodies)].copy_(values)
            self.evaluator.rigid_gradient_device(wp.from_torch(controls), wp.from_torch(result), packing=self.wm, mode=mode)
            result.mul_(self.lattice.square() if mode == 'quadratic' else self.lattice)
            if result is not out:
                out.copy_(result[:len(self.rigid_bodies)])
            self.evaluator.check_output_device(wp.from_torch(out))
        return out

    def prepare_rigid_rhs(self, state):
        with _stream(state):
            g = self.scheme.gravityConfig
            x,y = self.wall_body_force
            direction = None
            magnitude = 0.
            if g.active:
                if self.live_delta_gravity:
                    direction = self._live_gravity_direction(g.direction)
                    magnitude = g.magnitude
                else:
                    x += g.direction[0]*g.magnitude
                    y += g.direction[1]*g.magnitude
            gravity = self._rigid_k.vec(x,y)
            pressure, continuity = self.outputs['pressure'], self.outputs['continuity']
            loads = self._rigid_pressure
            for out in (pressure,continuity,loads):
                out.zero_()
            wp.launch(self._rigid_k.affine_direction,1,[gravity,direction,self.k.real(magnitude),
                self.k.real(self.scheme.fluid.restDensity),self._rigid_affine_direction],device=self.device)
            data = tuple(wp.from_torch(a) for a in (state.pressures,state.densities,state.masses,
                         state.velocities,state.kinds,state.surfaceIndicators))
            supports = wp.from_torch(state.supports)
            bodies = self.bodies
            if self.n:
                for body in range(bodies.count):
                    self.evaluator.rigid_moments_device(self._rigid_affine_direction, self._moments,
                                                        body=body, packing=self.wm)
                    wp.launch(self._rigid_k.rhs,self.n,[self._moments,body,supports,bodies.linear,bodies.angular,
                        *data,self.k.real(self.wm),self.terms.lattice,pressure,continuity,loads,self.status],device=self.device)
            wp.launch(self._rigid_k.finish_rhs,max(self.n,bodies.count),
                [data[1],pressure,continuity,loads,self.status],device=self.device)
            for output in (pressure, continuity, loads):
                self.evaluator.check_output_device(output)
            self._rhs_ready = True

    def update(self, state):
        """Evaluate the wall for one particle state (explicit; nothing is cached)."""
        if (state.positions.shape != (self.n,2) or state.supports.shape != (self.n,)
                or state.positions.dtype != self.dtype or state.supports.dtype != self.dtype
                or state.positions.device != self.torch_device or state.supports.device != self.torch_device):
            raise ValueError('FluxBridge particle layout/dtype changed; construct a new consumer')
        with _stream(state):
            self._rhs_ready = False
            self.generation += 1
            positions, supports = wp.from_torch(state.positions), wp.from_torch(state.supports)
            resize = False
            radius = None
            if self.generation > 1 and self.n:
                maximum = state.supports.amax().reshape(1)
                # A stationary geometry's cell ranges survive a particle update.
                # Read only the sizing decision. Fully moving groups already
                # rebuild their ranges and need no host comparison.
                resize = not self._has_stationary_search or not torch.equal(maximum, self._grid_radius)
                if resize:
                    radius = wp.from_torch(maximum)
            self.slots.update_device(positions, supports, radius=radius)
            if self.rigid_bodies:
                count = len(self.rigid_bodies)
                controls = (state.rigidPose, state.rigidVelocity)
                if any(value is None or value.shape != (count, 3) or value.dtype != self.dtype
                       or value.device != self.torch_device for value in controls):
                    raise ValueError('Coupled bodies require the current typed integrator pose and velocity')
                self.bodies.update_device(*(wp.from_torch(value) for value in controls))
            self.evaluator.update_device(positions, supports, grid_changed=resize).launch()
            self._contact_generation = None
            if not self.acsph_pressure:
                self._contact()
            if not self.projection:
                wp.launch(self.k.near,self.n,[self.terms,supports,self.k.real(self.wm),self.near_wp],device=self.device)
        self._positions = state.positions
        self.support = state.supports
        return self

    def update_body_velocities(self, state):
        """Explicitly take new rigid velocities at the current poses.

        The geometry and the named terms are unchanged; the contact is re-read
        so its wall velocity follows. Positions must be those of the last update.
        """
        if not self.rigid_bodies:
            raise ValueError('velocity updates apply to rigid analytic bodies')
        self._require(state)
        velocity = state.rigidVelocity
        if (velocity is None or velocity.shape != (len(self.rigid_bodies), 3) or velocity.dtype != self.dtype
                or velocity.device != self.torch_device):
            raise ValueError('Coupled bodies require the current typed integrator velocity')
        with _stream(state):
            self._rhs_ready = False
            self.bodies.update_velocities_device(wp.from_torch(velocity))
            self.evaluator.record_status_device(self.bodies.status)
            if self._contact_generation is not None:
                self._contact_generation = None
                self._contact()
        return self

    def _contact(self):
        if self._contact_generation != self.generation:
            self.evaluator.contact_device()
            self._contact_generation = self.generation

    def check(self):
        """Read the wall status once; raise the decoded message and clear it."""
        with _stream(SimpleNamespace(positions=self._positions)):
            self.evaluator.check()
        return self

    def _launch(self, name, inputs):
        with _stream(SimpleNamespace(positions=self._positions)):
            output='ac_momentum' if name=='shift' and self.acsph_shifting else 'viscosity' if name in ('noslip_viscosity','noslip_complement_viscosity') else name
            wp.launch(getattr(self.k,name), self.n, inputs+[self.outputs[output]], device=self.device)
            self.evaluator.check_output_device(self.outputs[output])
        return self.output_views[output]

    def prepare_contact_geometry(self):
        """Expose the evaluator's contact results as caller-visible Torch views.

        contact_geometry(state) computes them on demand for the current update.
        """
        if not self.acsph_pressure:
            raise ValueError('ACSPH contact preparation requires an ACSPH consumer')
        if not self.has_contact:
            raise ValueError('ACSPH contacts were not requested at construction')
        if not hasattr(self,'contact_views'):
            c = self.evaluator.contact
            self.contact_views={'distance':wp.to_torch(c.distance),'normal':wp.to_torch(c.normal),
                                'feature':wp.to_torch(c.feature),'solid_support':wp.to_torch(c.solid_support)}
        return self

    def contact_geometry(self, state):
        """Requested nearest geometry and positive-measure solid support.

        Distance is positive in fluid; a boundary has zero penetration. Normals
        point into fluid and the first directed edge wins exact nearest ties.
        These results do not impose bounce, cavitation or isolation policies.
        """
        if not hasattr(self,'contact_views'):
            raise ValueError('Prepare ACSPH contacts explicitly before requesting them')
        self._require(state)
        with _stream(state):
            self._contact()
        return self.contact_views

    def _require(self, state):
        if state.positions is not self._positions:
            raise RuntimeError('the FluxBridge wall was not updated for this particle state; call updateFluxBridgeWall first')

    def pressure_rate(self, state, divergence, k1, k2, diffusion, taper=None):
        """ACSPH Eq. (23), with analytic fixed-wall velocity divergence."""
        if not self.acsph_pressure:
            raise ValueError('Pressure evolution requires the ACSPH gradient request layout')
        vectors=((state.positions,(self.n,2)),(state.velocities,(self.n,2)))
        scalars=((state.pressures,(self.n,)),(state.supports,(self.n,)),(state.densities,(self.n,)),(divergence,(self.n,)),(k1,(self.n,)),
                 (k2,(self.n,)),(diffusion,(self.n,)))
        if taper is not None: scalars += ((taper,(self.n,)),)
        for array,shape in vectors+scalars:
            if (not isinstance(array,torch.Tensor) or array.shape!=shape or array.dtype!=self.dtype
                    or array.device!=self.torch_device or not array.is_contiguous()):
                raise ValueError('ACSPH rate inputs require matching contiguous dtype/device/layout')
        return self._launch('pressure_rate',[wp.from_torch(state.velocities),wp.from_torch(state.densities),
            wp.from_torch(divergence),wp.from_torch(k1),wp.from_torch(k2),wp.from_torch(diffusion),
            wp.from_torch(diffusion if taper is None else taper),taper is not None,
            self.terms,wp.from_torch(state.positions),wp.from_torch(state.pressures),wp.from_torch(state.supports),
            self.plan,self.edges,self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),
            self.k.vec(self.scheme.gravityConfig.direction[0],self.scheme.gravityConfig.direction[1],0.),
            self.k.real(self.scheme.gravityConfig.magnitude if self.scheme.gravityConfig.active else 0.)])

    def momentum(self, state, nu, fluid_pressure, fluid_viscosity, body_force, *, edge_factor=None, adjacency=None):
        """Configured ACSPH pressure and matching physical fluid/wall viscosity."""
        if not self.acsph_momentum:
            raise ValueError('ACSPH momentum must be requested during preparation')
        self._validate_ac_inputs(((state.positions,(self.n,2)),(state.velocities,(self.n,2)),
            (state.pressures,(self.n,)),(state.densities,(self.n,)),(nu,(self.n,)),
            (fluid_pressure,(self.n,2)),(fluid_viscosity,(self.n,2)),(body_force,(self.n,2))))
        if self.edge_relax:
            if edge_factor is None:raise ValueError('Edge-relaxed standalone momentum requires its physical contact-trace factor')
            self._validate_ac_inputs(((edge_factor,(self.n,)),))
        normal,distance,neighbors,offsets,counts=None,None,None,None,None
        if self.moment_viscosity:
            self.contact_geometry(state)
            normal,distance=self.normal,self.distance
            if self.complement_moments:
                from warpSPHCore import AdjacencyList
                if not isinstance(adjacency,AdjacencyList) or adjacency.numRows!=self.n or adjacency.numCols!=self.n:
                    raise ValueError('Morris complement requires the existing square fluid CSR')
                neighbors,offsets,counts=(wp.from_torch(a) for a in (adjacency.paddedJ,adjacency.edgeOffsets,adjacency.numNeighbors))
        g=self.scheme.gravityConfig
        direction=self.k.vec(g.direction[0],g.direction[1],0.)
        return self._launch('ac_momentum',[wp.from_torch(a) for a in
            (state.positions,state.velocities,state.pressures,state.densities,nu,state.supports)]+[self.plan]+[
             wp.from_torch(a) for a in (fluid_pressure,fluid_viscosity,body_force)]+[self.terms,self.edges,
            wp.from_torch(self.pressure_mask(state)),wp.int32(self.ac_pressure_term),wp.from_torch(state.pressures if edge_factor is None else edge_factor),
            self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),direction,
            self.k.real(g.magnitude if g.active else 0.),normal,distance,neighbors,offsets,counts,
            wp.from_torch(state.masses),self.k.real(self.calibration),self.complement_moments])

    def pressure_mask(self,state):
        """Use the actual surface/sign field; absent masks mean interior rows."""
        masks=getattr(state,'surfaceIndicators',None)
        if masks is None:
            from warpSPHCore import getCachedDummyTensor
            return getCachedDummyTensor((1,),dtype=torch.int32,device=self.torch_device)
        if (masks.shape!=(self.n,) or masks.dtype not in (torch.int32,torch.bool) or masks.device!=self.torch_device
                or not masks.is_contiguous()):
            raise ValueError('ACSPH pressure mask requires contiguous bool/int32 query rows on the same device')
        return masks

    def _validate_ac_inputs(self, inputs):
        for array,shape in inputs:
            if (not isinstance(array,torch.Tensor) or array.shape!=shape or array.dtype!=self.dtype
                    or array.device!=self.torch_device or not array.is_contiguous()):
                raise ValueError('ACSPH inputs require matching contiguous dtype/device/layout')
            if array.requires_grad:
                raise NotImplementedError('Canonical ACSPH is primal only')

    def continuity(self, rho, velocity):
        if self.rigid_bodies:
            if not self._rhs_ready:
                raise RuntimeError('Prepare the current rigid RHS before reading continuity')
            return self.output_views['continuity']
        return self._launch('continuity',[wp.from_torch(velocity),wp.from_torch(rho),self.terms,self.k.real(self.wm)])

    def _live_gravity_direction(self, direction):
        if (not isinstance(direction, torch.Tensor) or direction.shape != (2,)
                or direction.dtype != self.dtype or direction.device != self.torch_device
                or not direction.is_contiguous() or direction.requires_grad):
            raise ValueError('Live wall gravity requires a contiguous primal 2-vector on the state dtype/device')
        return wp.from_torch(direction, requires_grad=False)

    def _body_law(self, kernel, output, inputs, per_body=False, return_parts=False):
        """Apply a nonlinear wall law to each body's own terms and normal, then sum."""
        total = self.output_views[output]
        with _stream(SimpleNamespace(positions=self._positions)):
            if self.bodies.count == 1:
                wp.launch(kernel, self.n, inputs(self.terms, self.evaluator.contact) + [self.outputs[output]],
                          device=self.device)
                self.evaluator.check_output_device(self.outputs[output])
                parts = total[None]
            else:
                parts = total.new_empty((self.bodies.count, *total.shape)) if per_body or return_parts else None
                scratch = torch.empty_like(total) if parts is None else None
                total.zero_()
                for body in range(self.bodies.count):
                    values, contact = self.evaluator.body_terms_device(body)
                    terms = terms_struct(self.precision)()
                    for name, view in values.items():
                        setattr(terms, name, view)
                    terms.lattice = self.terms.lattice
                    result = scratch if parts is None else parts[body]
                    dest = wp.from_torch(result)
                    wp.launch(kernel, self.n, inputs(terms, contact) + [dest], device=self.device)
                    self.evaluator.check_output_device(dest)
                    total.add_(result)
                self.evaluator.check_output_device(self.outputs[output])
        if return_parts:
            return total, parts
        return parts if per_body else total

    def pressure(self, pressure, switch, rho, clamp=True, perBody=False):
        if self.rigid_bodies:
            if not self._rhs_ready:
                raise RuntimeError('Prepare the current rigid RHS before reading pressure')
            if not perBody:
                return self.output_views['pressure']
            parts = pressure.new_empty((self.bodies.count, self.n, 2))
            with _stream(SimpleNamespace(positions=self._positions)):
                for body in range(self.bodies.count):
                    self.evaluator.rigid_moments_device(self._rigid_affine_direction, self._moments,
                                                        body=body, packing=self.wm)
                    dest = wp.from_torch(parts[body])
                    wp.launch(self._rigid_k.pressure_part, self.n, [self._moments, wp.from_torch(self.support),
                              wp.from_torch(pressure), wp.from_torch(switch), wp.from_torch(rho),
                              self.k.real(self.wm), self.terms.lattice, clamp, dest], device=self.device)
                    self.evaluator.check_output_device(dest)
            return parts
        g = self.scheme.gravityConfig
        fx, fy = self.wall_body_force
        direction, magnitude = None, 0.
        if self.live_delta_gravity:
            direction = self._live_gravity_direction(g.direction)
            magnitude = g.magnitude if g.active else 0.
        elif g.active:
            fx += g.direction[0]*g.magnitude
            fy += g.direction[1]*g.magnitude
        gravity = self.k.vec(fx, fy, 0.)
        def inputs(terms, contact):
            return [wp.from_torch(pressure), wp.from_torch(switch), wp.from_torch(rho),
                    wp.from_torch(self.support), terms, self.k.real(self.wm),
                    self.k.real(self.scheme.fluid.restDensity), gravity, direction, self.k.real(magnitude), clamp]
        return self._body_law(self.k.pressure, 'pressure', inputs, perBody)

    def contacts(self, state):
        if not self.contact_pressure: raise ValueError('Contact pressure was not requested during construction')
        self._require(state)
        with _stream(state):
            self.coverage_failure.zero_()
            wp.launch(self.k.contacts,self.n,[wp.from_torch(state.positions),wp.from_torch(state.kinds),
                self.distance,self.normal,self.feature,self.coverage_failure,self.outputs['contacts']],device=self.device)
            self.evaluator.check_output_device(self.outputs['contacts'])
        return self.output_views['contacts'],self.coverage_failure_view[0]

    def pressure_gravity(self, state, contactPoints, gravity, massFactor, contactGravity=True):
        body = self.wall_body_force
        if contactPoints is None or not contactGravity:
            gravity = None
        if body == (0., 0.) and gravity is None:
            with _stream(state):
                self.outputs['pressure_gravity'].zero_()
            return self.output_views['pressure_gravity']
        positions = wp.from_torch(state.positions)
        return self._launch('pressure_gravity',[positions,wp.from_torch(state.kinds),
            positions if contactPoints is None else wp.from_torch(contactPoints),
            None if gravity is None else wp.from_torch(gravity),self.terms,
            self.k.real(massFactor),self.k.vec(*body,0.)])

    def density(self, massDensity):
        if isinstance(massDensity,torch.Tensor): raise NotImplementedError('Tensor massDensity requires an explicit typed input contract')
        return self._launch('density',[self.terms,self.k.real(massDensity),self.k.real(self.wm)])

    def gradient(self, massFactor):
        if isinstance(massFactor,torch.Tensor): raise NotImplementedError('Tensor massFactor requires an explicit typed input contract')
        return self._launch('gradient',[self.terms,self.k.real(massFactor)])

    def viscosity(self, state, approachOnly, *, perBody=False, returnParts=False):
        from .wallTerms import XI
        from warpSPHCore.kernels import sphKernel_xi
        dp = self.scheme.diffusionParams
        from ...enumTypes import ViscosityTerm
        current_morris=not dp.inviscid and getattr(dp,'viscousTerm',ViscosityTerm.monaghanGingold)==ViscosityTerm.morris1997
        if current_morris!=self.morris:raise ValueError('Viscosity law changed; construct a new consumer')
        if self.moment_viscosity: raise ValueError('noslipMoment requires the current fluid-only acceleration')
        if self.morris:
            def inputs(terms, contact):
                return [wp.from_torch(state.velocities), terms, contact.normal,
                        self.k.real(self.wm), self.k.real(dp.viscidNu)]
            return self._body_law(self.k.morris_viscosity, 'viscosity', inputs, perBody, returnParts)
        xi = XI.get(self.config.kernel)
        if xi is None:
            xi = float(sphKernel_xi(self.config.kernel.value, 2))
        controls = (self.scheme.fluid.restDensity,dp.inviscidAlpha,self.scheme.fluid.fixedSoundSpeed,
                    getattr(dp,'viscidNu',0.),xi)
        if any(isinstance(value,torch.Tensor) for value in controls):
            raise NotImplementedError('Tensor viscosity controls need an explicit typed input contract')
        name = 'alpha_viscosity' if self.alpha_viscosity else 'viscosity'
        def inputs(terms, contact):
            return [wp.from_torch(state.velocities), wp.from_torch(state.densities), wp.from_torch(self.support),
                    terms, contact.normal, self.k.real(self.wm), *[self.k.real(value) for value in controls],
                    dp.inviscid, approachOnly]
        return self._body_law(getattr(self.k, name), 'viscosity', inputs, perBody, returnParts)

    def no_slip_viscosity(self,state,fluid_acceleration,adjacency=None):
        if not self.moment_viscosity:raise ValueError('noslipMoment was not prepared')
        if (fluid_acceleration.shape!=(self.n,2) or fluid_acceleration.dtype!=self.dtype or fluid_acceleration.device!=self.torch_device):
            raise TypeError('Fluid acceleration must match state shape, precision and device')
        if self.complement_moments:
            from warpSPHCore import AdjacencyList
            if not isinstance(adjacency,AdjacencyList) or adjacency.numRows!=self.n or adjacency.numCols!=self.n:
                raise TypeError('Morris complement closure requires the existing square fluid CSR adjacency')
            if self.rigid_bodies:
                from ._fluxbridge_morris import apply_rigid
                with _stream(state):
                    apply_rigid(self,state,fluid_acceleration,adjacency)
                return self.output_views['viscosity']
            lo, hi, periodic = self.domain
            def inputs(terms, contact):
                return [wp.from_torch(state.positions), wp.from_torch(state.velocities), wp.from_torch(state.densities),
                        wp.from_torch(state.masses), wp.from_torch(self.support), wp.from_torch(fluid_acceleration),
                        terms, contact.normal, contact.distance, wp.from_torch(adjacency.paddedJ),
                        wp.from_torch(adjacency.edgeOffsets), wp.from_torch(adjacency.numNeighbors),
                        lo, hi, periodic, self.k.real(self.wm), self.k.real(self.scheme.diffusionParams.viscidNu),
                        self.k.real(self.calibration)]
            return self._body_law(self.k.noslip_complement_viscosity, 'viscosity', inputs)
        def inputs(terms, contact):
            return [wp.from_torch(state.velocities), wp.from_torch(state.densities), wp.from_torch(fluid_acceleration),
                    terms, contact.normal, contact.distance, wp.from_torch(self.support), self.k.real(self.wm),
                    self.k.real(self.scheme.fluid.restDensity), self.k.real(self.scheme.diffusionParams.viscidNu),
                    self.k.real(self.calibration)]
        return self._body_law(self.k.noslip_viscosity, 'viscosity', inputs)

    def shift(self, state, R, volumeWeighted=False):
        if isinstance(R,torch.Tensor):raise TypeError('Wall tensile coefficient requires fixed numeric configuration')
        if self.acsph_pressure and not self.acsph_shifting:
            raise NotImplementedError('ACSPH shifting requires its explicit powered-gradient request')
        if not (self.delta_shifting or self.acsph_shifting):
            raise NotImplementedError('This wall was prepared without shifting')
        return self._launch('shift',[wp.from_torch(state.masses),wp.from_torch(state.densities),
            wp.from_torch(self.support),self.terms,self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),
            self.k.real(R),self.k.real(1. if volumeWeighted else .25)])

    def particle_adjacency(self,state):
        """Refresh Core's typed particle CSR for the external shift/remap.

        It shares the current wall hash, sizes pairs from the scanned count,
        and owns an independent list so frozen solver adjacency is untouched.
        One list per wall update.
        """
        from warpSPHCore.radiusSearch.compactHash.search import radiusSearchOnCompactHashMap
        from warpSPHCore._models import CapacityPolicy
        self._require(state)
        with _stream(state):
            if getattr(self,'_shift_adjacency_generation',None)==self.generation:return self.shift_adjacency
            seed=getattr(self,'shift_adjacency',None)
            result=radiusSearchOnCompactHashMap(self.grid,state.positions,state.positions,state.supports,state.supports,
                self.config_domain.periodic,self.config_domain,mode=self.slots.mode,capacity=CapacityPolicy(inPlace=True),reuse=seed,storeI=False)
            self.evaluator.record_status_device(result.deviceStatus)
            self.shift_adjacency=result
            self._shift_adjacency_generation=self.generation
        return result

    def characteristic(self,state,*,fluid=None):
        """Merge the fixed wall into fluid U_char, or return the AC wall speed."""
        self._require(state)
        if fluid is not None:
            if not self.delta_shifting or self.rigid_bodies:
                raise ValueError('Michel wall characteristics require the fixed wall shifting bundle')
            self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.supports,(self.n,)),(fluid,(self.n,))))
            with _stream(state):
                wp.launch(self.k.fixed_ghost_velocity, self.n, [
                    wp.from_torch(state.velocities), wp.from_torch(state.supports), self.distance,
                    self.normal, self.terms, self.k.real(self.wm), self.evaluator.status, self.axes],
                    device=self.device)
                self.evaluator.directional_speed_device(self.axes, wp.from_torch(fluid))
            return fluid
        if not self.acsph_shifting: raise ValueError('Prepare the ACSPH shifting bundle')
        self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.supports,(self.n,))))
        with _stream(state):
            wp.launch(self.k.characteristic,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                wp.from_torch(state.supports),self.edges,self.k.real(self.wm),self.evaluator.status,self.outputs['pressure_rate']],device=self.device)
            self.evaluator.check_output_device(self.outputs['pressure_rate'])
        return self.output_views['pressure_rate']

    def remap(self,state,delta,pressure,velocity,*,do_p=True,do_v=True):
        """Add the wall Taylor correction into the caller's physical outputs.

        All inputs are the unshifted accepted state. No gradient tensor or
        contact result is retained. A fixed wall has the accepted nearest-
        feature reflection, and signed affine hydrostatic pressure.
        """
        if not self.acsph_momentum:raise ValueError('Remap requires first gradient moments')
        self._validate_ac_inputs(((state.velocities,(self.n,2)),(state.densities,(self.n,)),(delta,(self.n,2)),(pressure,(self.n,)),(velocity,(self.n,2))))
        self._require(state)
        g=self.scheme.gravityConfig
        with _stream(state):
            wp.launch(self.k.remap,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                wp.from_torch(state.densities),wp.from_torch(delta),self.terms,self.edges,
                self.k.real(self.wm),self.k.real(self.scheme.fluid.restDensity),self.k.vec(*g.direction,0.),
                self.k.real(g.magnitude if g.active else 0.),do_p,do_v,
                wp.from_torch(pressure),wp.from_torch(velocity)],device=self.device)
            if do_p:
                self.evaluator.check_output_device(wp.from_torch(pressure))
            if do_v:
                self.evaluator.check_output_device(wp.from_torch(velocity))
        return pressure,velocity

    def bounce(self,positions,velocities,dx,distance,ramp):
        """Requested live stage velocity; no per-face or analytic workspace."""
        self._validate_ac_inputs(((positions,(self.n,2)),(velocities,(self.n,2))))
        out=torch.empty_like(velocities)
        with _stream(SimpleNamespace(positions=positions)):
            wp.launch(self.k.ac_contact_velocity,self.n,[wp.from_torch(positions),wp.from_torch(velocities),
                wp.from_torch(self.support),self.edges,self.evaluator.status,self.k.real(self.wm),
                self.k.real(dx),self.k.real(distance),self.k.real(ramp),True,wp.from_torch(out)],device=self.device)
            self.evaluator.check_output_device(wp.from_torch(out))
        return out

    def impulse(self, state, dx):
        self._require(state)
        if self.acsph_pressure:
            if not self.acsph_momentum:raise ValueError('ACSPH no-penetration requires the physical acceleration output')
            self._validate_ac_inputs(((state.velocities,(self.n,2)),))
            with _stream(state):
                wp.launch(self.k.ac_contact_velocity,self.n,[wp.from_torch(state.positions),wp.from_torch(state.velocities),
                    wp.from_torch(state.supports),self.edges,self.evaluator.status,self.k.real(self.wm),
                    self.k.real(dx),self.k.real(.25),self.k.real(0),False,self.outputs['ac_momentum']],device=self.device)
                self.evaluator.check_output_device(self.outputs['ac_momentum'])
            return self.output_views['ac_momentum']
        return self._launch('impulse',[wp.from_torch(state.velocities),self.distance,self.normal,self.feature,
            self.terms,self.k.real(self.wm),self.k.real(dx),self.evaluator.contact.velocity])


def _rigid_kernels(precision):
    from ._rigid_triangle import kernels
    return kernels(precision)


def _construct(state, config, scheme, *, acsph_momentum=False, acsph_smoothing=False, acsph_contacts=False):
    """Bind immutable geometry and solver capabilities once per simulation."""
    with _stream(state):
        wall = getattr(scheme, '_fluxbridgeWall', None)
        created = wall is None
        if created:
            wall = FluxBridgeWall(state, config, scheme, acsph_momentum=acsph_momentum,
                                  acsph_smoothing=acsph_smoothing, acsph_contacts=acsph_contacts)
            scheme._fluxbridgeWall = wall
        else:
            declarations = (*getattr(scheme, 'fluxbridgeBodies', ()),
                            *(body.representation for body in (getattr(scheme, 'rigidBodies', ()) or ())
                              if getattr(body, 'representation', None) is not None))
            if declarations != wall._declared_geometry or config.kernel != wall.config.kernel:
                raise ValueError('Wall geometry and kernel are fixed at setup; start a new simulation to change them')
        if wall.acsph_pressure:
            if not created and (wall.ac_viscosity_key != _ac_viscosity_key(scheme)
                                or wall.unilateral != (scheme.acParams.cavitationProjection == 'wall')
                                or wall.edge_relax != ('off','zero','lambda').index(scheme.acParams.wallPressureEdgeRelax)):
                raise ValueError('Wall closure is fixed at setup; start a new simulation to change it')
            if (acsph_momentum and not wall.acsph_momentum) or (acsph_smoothing and not wall.acsph_smoothing):
                raise ValueError('Request the required ACSPH wall terms at setup')
            wall.ac_pressure_term = scheme.pressureForceTerm.value
        if acsph_contacts or (wall.acsph_momentum and wall.moment_viscosity):
            wall.prepare_contact_geometry()
    return wall, created


def updateFluxBridgeWall(state, config, scheme, **requests):
    """Explicitly evaluate the scheme's wall for this particle state.

    Solvers call this where a stage fixes its particle positions and supports;
    every later wall use for that state takes :func:`resolveFluxBridgeWall`.
    """
    wall, created = _construct(state, config, scheme, **requests)
    if not created:
        wall.update(state)
    return wall


def resolveFluxBridgeWall(state, config, scheme, **requests):
    """The scheme's wall as last updated for this particle state; no update.

    Raises if the wall was evaluated for another particle state.
    """
    wall, _ = _construct(state, config, scheme, **requests)
    wall._require(state)
    return wall


def checkFluxBridgeWall(scheme):
    """The one per-step status read of the scheme's wall, if it has one."""
    wall = getattr(scheme, '_fluxbridgeWall', None)
    if wall is not None:
        wall.check()


def detectFluxBridgeSurface(state, config, scheme, surfaceConfig, adjacency, returnNormals, wall):
    """The existing Barecasco decisions with selected-type canonical wall sums."""
    from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties, RenormalizationState,
        SupportScheme, WarpOperation, warpOperation)
    from ..surfaceDetection.dilation import dilateSurface
    from ..surfaceDetection.lambdaGrad import computeLambdaGrad
    from ..surfaceDetection.wp_barecascoCover import computeBarecascoCoverWarp
    from ..surfaceDetection.wp_barecascoCone import computeBarecascoConeCountWarp
    from ..util import countNeighbors
    from warpSPHCore.type_config import scalar_t
    wall._require(state)
    op = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
        operationMode=OperationDirection.AllToAll, gradientMode=GradientScheme.Naive)
    mu,dx = wall.k.real(wall.wm),wall.k.real(config.dx)
    C = computeBarecascoCoverWarp(state, op, config.domain, adjacency=adjacency)
    with _stream(state):
        wp.launch(wall.k.cover,wall.n,[wp.from_torch(C),wp.from_torch(state.supports),wall.terms,wall.near_wp,mu,dx,
            wall.outputs['cover'],wall.axes,wall.use_cone],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['cover'])
        wall.evaluator.sector_area_device(wall.axes,wall.halves,wall.area)
    count = computeBarecascoConeCountWarp(state,op,config.domain,coverAxes=wall.output_views['cover'],
        halfAngle=scalar_t(surfaceConfig.barecascoThreshold/2),adjacency=adjacency)
    allcount = countNeighbors(state,config,scheme,adjacency)
    with _stream(state):
        wp.launch(wall.k.detect,wall.n,[wp.from_torch(count),wp.from_torch(allcount),wall.area,wall.terms,
            wall.near_wp,wall.use_cone,mu,dx,wall.raw_surface,wall.outputs['mask']],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['mask'])
    fs = wall.output_views['mask']
    for _ in range(surfaceConfig.expansionIterations):
        fs = dilateSurface(state,fs,config,scheme,surfaceConfig,adjacency,overrideIterations=1)
    Mf = warpOperation(state,replace(op,operation=WarpOperation.Covariance),config.domain,
        adjacency=adjacency,covarianceReturnNumNeighbors=True)[0]
    with _stream(state):
        wp.launch(wall.k.pinv,wall.n,[wp.from_torch(Mf),wall.terms,wall.k.real(wall.wm),
            wall.outputs['lambda'],wall.outputs['renorm']],device=wall.device)
        for name in ('lambda', 'renorm'):
            wall.evaluator.check_output_device(wall.outputs[name])
    lam = wall.output_views['lambda']
    renorm = RenormalizationState(renormalizationMatrices=wall.output_views['renorm'])
    if not returnNormals: return wall.raw_surface_view,fs,renorm,lam
    gradient = computeLambdaGrad(state,config,scheme,surfaceConfig,adjacency,lambdas=lam,renormalizationState=renorm)
    with _stream(state):
        wp.launch(wall.k.normals,wall.n,[wp.from_torch(gradient),wall.outputs['normals']],device=wall.device)
        wall.evaluator.check_output_device(wall.outputs['normals'])
    return wall.raw_surface_view,fs,wall.output_views['normals'],renorm,lam
