"""Direct analytic resistance forces from original triangle controls.

Constant-case pipeline: first integrate the kernel to one scalar, then apply
the current constant resistance and velocity difference. No prepared material
products, coefficient expansion, moment vectors, workspace, AD or quadrature.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._triangle_direct_scalar import functions as integral_functions


@lru_cache(None)
def functions(precision, resistance_degree=0, velocity_degree=0, support_power=8, velocity_basis='bernstein'):
    """Return the direct constant-element force function.

    The kernel integral is evaluated first from vertices/query/support. Then
    reaction = mass * integral * D * (particle_velocity-boundary_velocity).
    No material coefficient, geometry inverse or saved integral is consumed.
    """
    if precision not in ('float32', 'float64'):
        raise ValueError('ordinary float32/float64 required')
    if type(resistance_degree) is not int or resistance_degree not in (0, 1, 3):
        raise ValueError('resistance must be constant, linear or cubic')
    if type(velocity_degree) is not int or velocity_degree not in (0, 1, 3):
        raise ValueError('boundary velocity must be constant, linear or cubic')
    if velocity_basis not in ('bernstein', 'lagrange'):
        raise ValueError('unknown velocity control basis')
    if type(support_power) is not int or support_power not in (3, 4, 6, 8):
        raise ValueError('support power must be three, four, six or eight')
    if resistance_degree != 0 or velocity_degree != 0:
        raise ValueError('the direct physical pipeline currently supports constant resistance and velocity only')
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d
    resistance = wp.mat22 if precision == 'float32' else wp.mat22d
    boundary = vec
    polynomial = wp.types.vector(length=4, dtype=real)
    result = vec
    if support_power == 3:
        from ._triangle_cubic_material import functions as cubic_functions
        kernel_integral = cubic_functions(precision).integral
    else:
        kernel_integral = integral_functions(precision, support_power).integral
    from ._device_fields import kernels as field_kernels
    psd = field_kernels(precision).psd2

    @wp.func
    def loads(a: vec, b: vec, c: vec, q: vec, h: real,
              resistance: resistance, boundary: boundary, velocity: vec, mass: real,
              radial: polynomial, normalization: real):
        weight = kernel_integral(a,b,c,q,h,radial,normalization)
        valid = wp.isfinite(mass) and mass >= real(0.0) and wp.isfinite(weight)
        valid = valid and wp.isfinite(velocity[0]) and wp.isfinite(velocity[1])
        valid = valid and wp.isfinite(boundary[0]) and wp.isfinite(boundary[1])
        valid = valid and psd(resistance[0,0],resistance[0,1],resistance[1,0],resistance[1,1])
        if not valid:return result(real(wp.nan))
        reaction = (mass*weight)*(resistance*(velocity-boundary))
        if not wp.isfinite(reaction[0]) or not wp.isfinite(reaction[1]):return result(real(wp.nan))
        return reaction

    return SimpleNamespace(loads=loads, real=real, vec=vec, resistance=resistance,
                           boundary=boundary, polynomial=polynomial, result=result, count=1)
