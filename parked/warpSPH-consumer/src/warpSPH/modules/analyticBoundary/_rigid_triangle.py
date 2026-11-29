"""Physical pressure and continuity assembly from rigid body-set moments."""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

@lru_cache(None)
def kernels(precision):
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d

    @wp.kernel(module='unique', enable_backward=False)
    def affine_direction(gravity: vec, direction: wp.array(dtype=real), magnitude: real,
                         rho0: real, out: wp.array(dtype=real)):
        if direction.shape[0]:
            gravity += magnitude*vec(direction[0],direction[1])
        out[0] = rho0*gravity[0]
        out[1] = rho0*gravity[1]

    @wp.func
    def pressure_factor(p: real, sign: real, G: vec, A: vec, eps: real, clamp: bool):
        pp = wp.max(p, real(0))
        factor = pp + sign*p
        if clamp and wp.dot(G,G) > real(0):
            normal = wp.dot(A,G)/wp.max(wp.dot(G,G),eps*eps)
            factor -= wp.min(wp.min(normal,real(0))+pp,real(0))
        return factor

    @wp.kernel(module='unique', enable_backward=False)
    def pressure_part(moments: wp.array2d(dtype=real), support: wp.array(dtype=real),
                      p: wp.array(dtype=real), sign: wp.array(dtype=real), rho: wp.array(dtype=real),
                      mass: real, lattice: wp.array(dtype=real), clamp: bool, out: wp.array2d(dtype=real)):
        i = wp.tid()
        G = lattice[0]*vec(moments[i,0],moments[i,1])
        A = lattice[0]*vec(moments[i,3],moments[i,4])
        factor = pressure_factor(p[i],sign[i],G,A,real(1.e-5)*mass*lattice[0]/support[i],clamp)
        value = -(factor*G+A)/rho[i]
        out[i,0] = value[0]
        out[i,1] = value[1]

    @wp.kernel(module='unique', enable_backward=False)
    def rhs(moments: wp.array2d(dtype=real), body: int, supports: wp.array(dtype=real),
            linear: wp.array2d(dtype=real), spin: wp.array(dtype=real),
            p: wp.array(dtype=real), rho: wp.array(dtype=real), mass: wp.array(dtype=real),
            velocity: wp.array2d(dtype=real), kinds: wp.array(dtype=int), surface: wp.array(dtype=int),
            packing: real, lattice: wp.array(dtype=real), out: wp.array2d(dtype=real), rate: wp.array(dtype=real),
            loads: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        q = wp.tid()
        if status[0] != 0 or kinds[q] != 0:
            return
        G = lattice[0]*vec(moments[q,0],moments[q,1])
        A = lattice[0]*vec(moments[q,3],moments[q,4])
        momentG, momentA = lattice[0]*moments[q,2], lattice[0]*moments[q,5]
        if G == vec(real(0)) and A == vec(real(0)) and momentG == real(0) and momentA == real(0):
            return
        sign = real(1) if p[q] >= real(0) or surface[q] == 1 else real(-1)
        eps = real(1.e-5)*packing*lattice[0]/supports[q]
        factor = pressure_factor(p[q],sign,G,A,eps,True)
        contribution = (factor*G+A)/rho[q]
        relative = vec(velocity[q,0]-linear[body,0],velocity[q,1]-linear[body,1])
        rate[q] += wp.dot(relative,G)-spin[body]*momentG
        out[q,0] -= contribution[0]
        out[q,1] -= contribution[1]
        wp.atomic_add(loads,body,0,mass[q]*contribution[0])
        wp.atomic_add(loads,body,1,mass[q]*contribution[1])
        wp.atomic_add(loads,body,2,mass[q]*(factor*momentG+momentA)/rho[q])

    @wp.kernel(module='unique', enable_backward=False)
    def finish_rhs(rho: wp.array(dtype=real), out: wp.array2d(dtype=real), rate: wp.array(dtype=real),
                   loads: wp.array2d(dtype=real), status: wp.array(dtype=int)):
        i = wp.tid()
        if i < rate.shape[0]:
            if status[0] != 0:
                out[i,0] = real(wp.nan)
                out[i,1] = real(wp.nan)
                rate[i] = real(wp.nan)
            else:
                rate[i] *= real(2)*rho[i]
        if status[0] != 0 and i < loads.shape[0]:
            for j in range(3):
                loads[i,j] = real(0)

    return SimpleNamespace(**locals())
