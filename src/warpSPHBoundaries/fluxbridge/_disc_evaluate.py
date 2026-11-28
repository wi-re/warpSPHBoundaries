"""Additive disc occupancy, query derivatives and area on canonical adjacency."""
from functools import lru_cache
from math import comb, factorial, pi
from types import SimpleNamespace

import warp as wp

from ._disc_scalar import exterior_depth_function, mass_function
from ._disc_tail import tail_function
from .wp_func import functions


RATIO_STATUS = 8
RATIO_ERROR = 'partial disc evaluation requires 0.125 <= radius/support <= 16'
SECOND_MOMENT_STATUS = 15
SECOND_MOMENT_ERROR = 'noncentric disc second moments require radius/support >= 1'
THIRD_MOMENT_STATUS = 19
THIRD_MOMENT_ERROR = 'noncentric disc third moments require radius/support >= 1'
FIRST_HESSIAN_STATUS = 20
FIRST_HESSIAN_ERROR = 'noncentric C4/C6/cubic disc first Hessian moments require radius/support >= 1'
HIGHER_TENSILE_STATUS = 21
HIGHER_TENSILE_ERROR = 'noncentric C4/C6/cubic disc fifth-power gradients require radius/support >= 1'
POWER5_HESSIAN_STATUS = 22
POWER5_HESSIAN_ERROR = 'noncentric disc fifth-power Hessians require radius/support >= 1'
POWER5_MASS_STATUS = 23
POWER5_MASS_ERROR = 'noncentric disc fifth-power occupancy requires radius/support >= 1'
POWER5_FIRST_STATUS = 24
POWER5_FIRST_ERROR = 'noncentric disc fifth-power first moments require radius/support >= 1'
POWER5_XY_STATUS = 25
FOURTH_MOMENT_STATUS = 26
FOURTH_MOMENT_ERROR = 'noncentric disc fourth moments require radius/support >= 1'
HIGHER_MOMENT_STATUS = 27
HIGHER_MOMENT_ERROR = 'noncentric disc fifth and sixth moments require radius/support >= 1'
POWER5_XY_ERROR = 'noncentric disc fifth-power cross moments require radius/support >= 1'


def disc_status_error(code):
    return {RATIO_STATUS:RATIO_ERROR,SECOND_MOMENT_STATUS:SECOND_MOMENT_ERROR,
            THIRD_MOMENT_STATUS:THIRD_MOMENT_ERROR,FIRST_HESSIAN_STATUS:FIRST_HESSIAN_ERROR,
            HIGHER_TENSILE_STATUS:HIGHER_TENSILE_ERROR,POWER5_HESSIAN_STATUS:POWER5_HESSIAN_ERROR,
            POWER5_MASS_STATUS:POWER5_MASS_ERROR,POWER5_FIRST_STATUS:POWER5_FIRST_ERROR,
            POWER5_XY_STATUS:POWER5_XY_ERROR,FOURTH_MOMENT_STATUS:FOURTH_MOMENT_ERROR,
            HIGHER_MOMENT_STATUS:HIGHER_MOMENT_ERROR}.get(code)


SECOND_GRADIENT_CHANNELS = tuple(('kernel',a,(j,)) for a in ((2,0),(1,1),(0,2)) for j in (0,1))
THIRD_MOMENT_CHANNELS = tuple(('kernel',a,()) for a in ((3,0),(2,1),(1,2),(0,3)))
THIRD_GRADIENT_CHANNELS=tuple(('kernel',a,(j,)) for a in ((3,0),(2,1),(1,2),(0,3)) for j in (0,1))
THIRD_HESSIAN_CHANNELS=tuple(('kernel',a,d) for a in ((3,0),(2,1),(1,2),(0,3)) for d in ((0,0),(0,1),(1,1)))
FOURTH_MOMENT_CHANNELS=tuple(('kernel',a,()) for a in ((4,0),(3,1),(2,2),(1,3),(0,4)))
FIFTH_MOMENT_CHANNELS=tuple(('kernel',(5-j,j),()) for j in range(6))
SIXTH_MOMENT_CHANNELS=tuple(('kernel',(6-j,j),()) for j in range(7))
FIRST_ALPHA_CHANNELS=tuple(('viscosity_alpha',(3-i,i),()) for i in range(4))
SECOND_ALPHA_CHANNELS=tuple(('viscosity_alpha',(4-i,i),()) for i in range(5))
FIRST_MORRIS_CHANNELS = tuple(('viscosity_morris',a,()) for a in ((1,0),(0,1)))
SECOND_MORRIS_CHANNELS = tuple(('viscosity_morris',a,()) for a in ((2,0),(1,1),(0,2)))
POWER5_HESSIAN_CHANNELS=tuple(('kernel_power5',(0,0),jk) for jk in ((0,0),(0,1),(1,1)))
POWER5_XY=('kernel_power5',(1,1),())
POWER5_FIRST_HESSIAN_CHANNELS=tuple(('kernel_power5',a,d) for a in ((1,0),(0,1)) for d in ((0,0),(0,1),(1,1)))
POWER5_FIRST_CHANNELS=tuple(('kernel_power5',a,d) for a in ((1,0),(0,1)) for d in ((),(0,),(1,)))
FIRST_HESSIAN_CHANNELS = tuple(('kernel',a,jk) for a in ((1,0),(0,1)) for jk in ((0,0),(0,1),(1,1)))
SECOND_HESSIAN_CHANNELS = tuple(('kernel',a,jk) for a in ((2,0),(1,1),(0,2)) for jk in ((0,0),(0,1),(1,1)))

BASE_CHANNELS = (
    ('kernel',(0,0),()), ('support',(0,0),()), ('kernel',(0,0),(0,)), ('kernel',(0,0),(1,)),
    ('kernel',(0,0),(0,0)), ('kernel',(0,0),(0,1)), ('kernel',(0,0),(1,1)),
    ('cone',(0,0),(0,)), ('cone',(0,0),(1,)),
    ('kernel',(1,0),()), ('kernel',(0,1),()),
    ('kernel',(1,0),(0,)), ('kernel',(1,0),(1,)), ('kernel',(0,1),(0,)), ('kernel',(0,1),(1,)),
    ('kernel_power5',(0,0),(0,)), ('kernel_power5',(0,0),(1,)),
    ('kernel',(2,0),()), ('kernel',(1,1),()), ('kernel',(0,2),()),
    ('viscosity_alpha',(2,0),()), ('viscosity_alpha',(1,1),()), ('viscosity_alpha',(0,2),()),
    ('viscosity_morris',(0,0),()),
)
CHANNELS = (BASE_CHANNELS + SECOND_GRADIENT_CHANNELS + THIRD_MOMENT_CHANNELS + THIRD_GRADIENT_CHANNELS + THIRD_HESSIAN_CHANNELS + FOURTH_MOMENT_CHANNELS + FIFTH_MOMENT_CHANNELS + SIXTH_MOMENT_CHANNELS +
            FIRST_HESSIAN_CHANNELS + SECOND_HESSIAN_CHANNELS + FIRST_MORRIS_CHANNELS + SECOND_MORRIS_CHANNELS +
            FIRST_ALPHA_CHANNELS + SECOND_ALPHA_CHANNELS + POWER5_HESSIAN_CHANNELS + (('kernel_power5',(0,0),()),POWER5_XY) + POWER5_FIRST_CHANNELS + POWER5_FIRST_HESSIAN_CHANNELS)


@lru_cache(None)
def terms(precision, requested, kernel_name="w2", periodic=False, *, outside=False):
    api = functions(precision)
    real, vec = api.real, api.vec
    live = tuple(channel for channel in CHANNELS if channel in requested)
    if outside:
        from ._device_polygon import full_moment
        from .contract import Request
        full_requests = tuple(Request(alpha, derivative, profile) for profile,alpha,derivative in live)
        full_values = tuple(full_moment(req,kernel_name) for req in full_requests)
        full_scales = tuple(req.scale for req in full_requests)
        unset_basis = tuple((profile=='kernel' and (not any(alpha) and not derivative or
                            sum(alpha)==1 and len(derivative)==1))
                            for profile,alpha,derivative in live)
    def slots(channels):
        return tuple(live.index(channel) if channel in live else -1 for channel in channels)

    mass_slot, area_slot, gx_slot, gy_slot, xx_slot, xy_slot, yy_slot, cx_slot, cy_slot, mx, my, cxx, cxy, cyx, cyy, tx, ty, mxx, mxy, myy, axx, axy, ayy, morris_slot = slots(BASE_CHANNELS)
    quadratic_slots = slots(SECOND_GRADIENT_CHANNELS)
    third_slots = slots(THIRD_MOMENT_CHANNELS)
    third_gradient_slots=slots(THIRD_GRADIENT_CHANNELS)
    fourth_slots=slots(FOURTH_MOMENT_CHANNELS)
    fourth=any(i>=0 for i in fourth_slots)
    fifth_slots,sixth_slots=slots(FIFTH_MOMENT_CHANNELS),slots(SIXTH_MOMENT_CHANNELS)
    fifth=any(i>=0 for i in fifth_slots)
    sixth=any(i>=0 for i in sixth_slots)
    higher=fifth or sixth
    third_hessian_slots=slots(THIRD_HESSIAN_CHANNELS)
    third_hessian=any(slot>=0 for slot in third_hessian_slots)
    first_hessian_slots = slots(FIRST_HESSIAN_CHANNELS)
    second_hessian_slots = slots(SECOND_HESSIAN_CHANNELS)
    quadratic_hessian=any(slot>=0 for slot in second_hessian_slots)
    weighted, area = mass_slot >= 0, area_slot >= 0
    gradient = gx_slot >= 0 or gy_slot >= 0
    limit = 1.4 if kernel_name=='w4' else 1.5
    hessian = xx_slot >= 0 or xy_slot >= 0 or yy_slot >= 0
    higher_gradient = (gradient or hessian) and kernel_name!='w2'
    cubic = kernel_name=='cubic'
    cone = cx_slot >= 0 or cy_slot >= 0
    first_moment = mx >= 0 or my >= 0
    covariance = cxx >= 0 or cxy >= 0 or cyx >= 0 or cyy >= 0 or quadratic_hessian
    weights = first_moment or covariance
    higher_first = weights and kernel_name!='w2'
    needs_mass = weighted or covariance
    wide_c2_covariance=covariance and kernel_name=='w2' and precision=='float32'
    if wide_c2_covariance:
        from ._disc_wide_arc import wide_function
        covariance_occupancy=wide_function(precision,'w2',occupancy=True,gradient=False,hessian=False)
    second = mxx>=0 or mxy>=0 or myy>=0
    quadratic_gradient = any(slot>=0 for slot in quadratic_slots) or third_hessian
    third = any(slot>=0 for slot in third_slots)
    third_gradient=any(slot>=0 for slot in third_gradient_slots)
    needs_quadratic_values=second or third_gradient
    linear_hessian = any(slot>=0 for slot in first_hessian_slots)
    high_order_weights = needs_quadratic_values or quadratic_gradient or third or fourth or higher or linear_hessian or quadratic_hessian
    alpha0=axx>=0 or axy>=0 or ayy>=0
    alpha1_slots=slots(FIRST_ALPHA_CHANNELS)
    alpha2_slots=slots(SECOND_ALPHA_CHANNELS)
    alpha1=any(i>=0 for i in alpha1_slots)
    alpha2=any(i>=0 for i in alpha2_slots)
    alpha = alpha0 or alpha1 or alpha2
    morris_x,morris_y=slots(FIRST_MORRIS_CHANNELS)
    morris_first=morris_x>=0 or morris_y>=0
    morris_xx,morris_xy,morris_yy=slots(SECOND_MORRIS_CHANNELS)
    morris_second=morris_xx>=0 or morris_xy>=0 or morris_yy>=0
    morris = morris_slot>=0 or morris_first or morris_second
    cubic_mass = cubic and needs_mass
    wendland_mass = needs_mass and kernel_name in ('w4','w6')
    wide_polynomial = (higher_first or (kernel_name in ('w4','w6') and
                       (wendland_mass or hessian or (gradient and precision=='float64')))
                       or (cubic and (cubic_mass or higher_gradient)))
    if wide_polynomial:
        from ._disc_wide_arc import wide_function
        wide_circle=wide_function(precision,kernel_name,occupancy=needs_mass,gradient=gradient,hessian=hessian,
                                  first=higher_first,covariance=covariance)
    txx,txy,tyy=slots(POWER5_HESSIAN_CHANNELS)
    (powered_slot,)=slots((('kernel_power5',(0,0),()),))
    power_x,power_xx,power_xy,power_y,power_yx,power_yy=slots(POWER5_FIRST_CHANNELS)
    power_covariance=any(i>=0 for i in (power_xx,power_xy,power_yx,power_yy))
    power_spatial=power_x>=0 or power_y>=0 or power_covariance
    needs_powered_mass=powered_slot>=0 or power_covariance
    (powered_cross,)=slots((POWER5_XY,))
    powered_linear_slots=slots(POWER5_FIRST_HESSIAN_CHANNELS)
    power_linear=any(slot>=0 for slot in powered_linear_slots)
    power_integrals=needs_powered_mass or power_spatial or powered_cross>=0 or power_linear
    if power_linear:
        from ._disc_quadratic_boundary_moments import powered_linear_hessian
        power_linear_factors=powered_linear_hessian(precision,kernel_name)
        power_linear_indices=((0,0,0),(0,0,1),(0,1,1),(1,0,0),(1,0,1),(1,1,1))
    if powered_cross>=0:
        from ._disc_tensile import magnitude_function
        kind=('cubic_outer' if cubic else kernel_name)+'_power5_second'
        power_second=magnitude_function(precision,kind,resolved=True)
        if cubic:
            power_second_inner=magnitude_function(precision,'cubic_inner_power5_second',resolved=True)
    if power_spatial:
        from ._disc_tensile import magnitude_function
        outer_kind=('cubic_outer' if cubic else kernel_name)+'_power5_first'
        power_magnitude=magnitude_function(precision,outer_kind,resolved=True)
        if cubic:
            power_inner_magnitude=magnitude_function(precision,'cubic_inner_power5_first',resolved=True)
        if power_covariance:
            power_flux=magnitude_function(precision,outer_kind,trace=True,resolved=True)
            if cubic:
                power_inner_flux=magnitude_function(precision,'cubic_inner_power5_first',trace=True,resolved=True)
    if needs_powered_mass:
        from ._disc_powered_mass import powered_mass
        mass5=powered_mass(precision,'cubic_outer' if cubic else kernel_name)
        if cubic:
            inner_mass5=powered_mass(precision,'cubic_inner')
        if outside:
            outside_mass5=powered_mass(precision,'cubic_outer' if cubic else kernel_name,complement=True)

        @wp.func
        def powered_unit_mass(r:real,d:real,gap:real,depth:real):
            value=mass5(r,d,gap,depth)
            if wp.static(cubic):
                doubled=real(2.)*gap
                inner_depth=real(1.)-wp.abs(doubled)
                if doubled<real(1.):
                    inner=inner_mass5(real(2.)*r,real(2.)*d,doubled,inner_depth)
                    value=fma(real(-.25),inner,value)
            return value

    powered_hessian=txx>=0 or txy>=0 or tyy>=0
    tensile = tx>=0 or ty>=0 or powered_hessian
    higher_tensile=tensile and kernel_name!='w2'
    exterior_chart = higher_tensile or power_integrals or precision=='float32' or cubic_mass or wendland_mass or higher_first
    exterior = exterior_depth_function(precision) if exterior_chart or high_order_weights or alpha or morris or wide_polynomial else None
    grazing_start = (.375 if precision=='float32' else .75) if cubic_mass else .5
    if wendland_mass:
        grazing_start = .34375 if precision=='float32' else .5625
    small_hessian = hessian and kernel_name in ('w4','w6')
    small_mass_gradient = wendland_mass and gradient and not hessian
    whole_gradient = kernel_name in ('w4','w6') and gradient and not hessian and not wendland_mass
    if whole_gradient:
        from ._disc_contained_tensile import whole_arc_function
        contained_gradient=whole_arc_function(precision,kernel_name)
    if power_linear and not powered_hessian and precision=='float32':
        from ._disc_scalar import surface_gap_function
        powered_surface_gap=surface_gap_function(precision)
    if tensile:
        from ._disc_contained_tensile import whole_arc_function
        from ._disc_tensile import cubic_power5_function,magnitude_function
        tensile_magnitude = (cubic_power5_function(precision) if cubic else
                             magnitude_function(precision,kernel_name+'_power5',resolved=higher_tensile))
        whole_tensile = whole_arc_function(precision) if not higher_tensile else None
        power = api.power
        if powered_hessian:
            if precision=='float32':
                from ._disc_scalar import surface_gap_function
                powered_surface_gap=surface_gap_function(precision)
            if cubic:
                from ._disc_quadratic_boundary_moments import cubic_power5_axes
                powered_axes=cubic_power5_axes(precision)
            else:
                powered_trace=magnitude_function(precision,kernel_name+'_power5',trace=True,resolved=True)
    if higher_first:
        from ._disc_tensile import magnitude_function
        first_magnitude=magnitude_function(precision,kernel_name+'_first',resolved=True)
        first_magnitude_small=magnitude_function(precision,kernel_name+'_first',extended_arc=True)
        if covariance:
            first_flux=magnitude_function(precision,kernel_name+'_first',trace=True,resolved=True)
            first_flux_small=magnitude_function(precision,kernel_name+'_first',trace=True,extended_arc=True)
    elif weights:
        from ._disc_first_weight import traces
        weighted_boundary = traces(precision,covariance=covariance)
    if needs_quadratic_values:
        from ._disc_wendland_mass import _coefficients,mass_functions
        from ._disc_tensile import magnitude_function
        second_profile=kernel_name+'_radial2'
        second_outer_full=_coefficients(second_profile,1)[2]
        second_full=second_outer_full*(31./32.) if cubic else second_outer_full
        second_outer_trace,_=mass_functions(precision,second_profile)
        second_outer_anisotropy=magnitude_function(precision,kernel_name+'_second',resolved=True)

        @wp.func
        def second_trace(r:real,d:real,gap:real,depth:real):
            value=second_outer_trace(r,d,gap,depth)
            if wp.static(cubic):
                doubled=real(2.)*gap
                inner_depth=real(1.)-wp.abs(doubled)
                if doubled<=real(-1.):
                    value-=real(wp.static(second_outer_full/32.))
                elif inner_depth>real(0.):
                    inner=second_outer_trace(real(2.)*r,real(2.)*d,doubled,inner_depth)
                    value=fma(real(-1./32.),inner,value)
            return value

        @wp.func
        def second_anisotropy(r:real,d:real,gap:real,depth:real):
            value=second_outer_anisotropy(r,d,gap,depth)
            if wp.static(cubic):
                doubled=real(2.)*gap
                inner_depth=real(1.)-wp.abs(doubled)
                if inner_depth>real(0.):
                    inner=second_outer_anisotropy(real(2.)*r,real(2.)*d,doubled,inner_depth)
                    value=fma(real(-1./64.),inner,value)
            return value
    if quadratic_gradient:
        from ._disc_tensile import magnitude_function
        outer_quadratic_trace=magnitude_function(precision,kernel_name+'_second_gradient_trace',resolved=True)
        outer_quadratic_cross=magnitude_function(precision,kernel_name+'_second_gradient_cross',resolved=True)
        if cubic:
            def spline_gradient(outer,scale):
                @wp.func
                def angular(r:real,d:real,gap:real,depth:real):
                    value=outer(r,d,gap,depth)
                    doubled=real(2.)*gap
                    inner_depth=real(1.)-wp.abs(doubled)
                    if inner_depth>real(0.):
                        inner=outer(real(2.)*r,real(2.)*d,doubled,inner_depth)
                        value=fma(real(wp.static(-scale)),inner,value)
                    return value

                return angular

            quadratic_trace=spline_gradient(outer_quadratic_trace,1./16.)
            quadratic_cross=spline_gradient(outer_quadratic_cross,1./64.)
        else:
            quadratic_trace,quadratic_cross=outer_quadratic_trace,outer_quadratic_cross
    if higher:
        from ._disc_higher_moments import higher_moments
        from ._disc_quadratic_boundary_moments import slope_moments
        higher_count=8 if sixth else 7
        higher_moment_type=wp.types.vector(length=higher_count,dtype=real)
        higher_circle=slope_moments(precision,kernel_name+'_value',higher_count)
        if fourth:
            fourth_shared=higher_moments(precision,kernel_name,4,higher_count)
        if fifth:
            fifth_read=higher_moments(precision,kernel_name,5,higher_count)
        if sixth:
            sixth_read=higher_moments(precision,kernel_name,6,higher_count)
    if fourth and not higher:
        from ._disc_fourth_weights import moments as fourth_moments
        fourth_read=fourth_moments(precision,kernel_name)
        fourth_axes=((0,0,0,0),(0,0,0,1),(0,0,1,1),(0,1,1,1),(1,1,1,1))
    if third_hessian:
        from ._disc_third_hessian import cubic_hessian_flux
        third_hessian_flux=cubic_hessian_flux(precision,kernel_name)
        third_hessian_axes=tuple((a,b,c,j,k) for a,b,c in ((0,0,0),(0,0,1),(0,1,1),(1,1,1)) for j,k in ((0,0),(0,1),(1,1)))
    if third_gradient:
        vec4=wp.vec4 if precision=='float32' else wp.vec4d
        from ._disc_second_hessian import quadratic_boundary
        third_gradient_flux=quadratic_boundary(precision,kernel_name,value_profile=True)
        third_gradient_axes=tuple((a,b,c,j) for a,b,c in ((0,0,0),(0,0,1),(0,1,1),(1,1,1)) for j in (0,1))
    if third:
        from ._disc_tensile import magnitude_function
        outer_third_trace=magnitude_function(precision,kernel_name+'_third_trace',resolved=True)
        outer_third_cross=magnitude_function(precision,kernel_name+'_third_cross',resolved=True)
        if cubic:
            def half_third(outer,factor):
                @wp.func
                def moments(r:real,d:real,gap:real,depth:real):
                    value=outer(r,d,gap,depth)
                    inner_depth=real(1.)-real(2.)*wp.abs(gap)
                    if inner_depth>real(0.):
                        inner=outer(real(2.)*r,real(2.)*d,real(2.)*gap,inner_depth)
                        value=fma(real(wp.static(-factor)),inner,value)
                    return value

                return moments

            third_trace=half_third(outer_third_trace,1./64.)
            third_cross=half_third(outer_third_cross,1./256.)
        else:
            third_trace,third_cross=outer_third_trace,outer_third_cross
    if linear_hessian:
        from ._disc_first_hessian import small_linear_hessian
        from ._disc_tensile import magnitude_function
        first_hessian_trace=first_hessian_cross=first_hessian_isotropic=None
        if cubic:
            from ._disc_cubic_first_hessian import cubic_linear_factors
            cubic_first_hessian=cubic_linear_factors(precision)
        else:
            first_hessian_trace=magnitude_function(precision,kernel_name+'_first_hessian_trace',resolved=True)
            first_hessian_cross=magnitude_function(precision,kernel_name+'_first_hessian_cross',resolved=True)
            isotropic_profile='cubic_first' if kernel_name=='w2' else kernel_name
            isotropic_scale=-14. if kernel_name=='w2' else -1.
            first_hessian_isotropic=magnitude_function(precision,isotropic_profile,resolved=True)
        small_first_boundary=small_linear_hessian(precision) if kernel_name=='w2' else None
    if quadratic_hessian:
        from ._disc_second_hessian import quadratic_boundary
        quadratic_flux=quadratic_boundary(precision,kernel_name)
        vec4=wp.vec4 if precision=='float32' else wp.vec4d
        second_hessian_axes=tuple((a,b,j,k) for a,b in ((0,0),(0,1),(1,1)) for j,k in ((0,0),(0,1),(1,1)))
    if alpha0:
        projected_full=-14.
        if kernel_name=='w2':
            from ._disc_alpha import tensor_function
            projected = tensor_function(precision)
        elif cubic:
            from ._disc_alpha_cubic import cubic_projection
            projected=cubic_projection(precision)
            projected_full=-80./7.
        else:
            from ._disc_alpha_moments import alpha_harmonics
            from ._disc_wendland_mass import _coefficients,mass_functions
            from ._disc_wide_arc import wide_function
            alpha_kind=kernel_name+'_alpha'
            projected_mass,_=mass_functions(precision,alpha_kind)
            projected_wide=wide_function(precision,alpha_kind,occupancy=True,gradient=False,hessian=False)
            projected_angular=alpha_harmonics(precision,False,False,kernel_name)
            projected_full=-_coefficients(alpha_kind,1)[2]
            projected_pair=wp.vec2 if precision=='float32' else wp.vec2d

            @wp.func
            def projected(r:real,d:real,gap:real,depth:real):
                total=real(0.)
                anisotropic=real(0.)
                if d>real(0.) and r<real(1.) and fma(r,r,d*d)<real(1.):
                    total=-projected_wide(r,d,gap,depth)[0]
                else:
                    total=-projected_mass(r,d,gap,depth)
                if d>real(0.):
                    anisotropic=projected_angular(r,d,gap,depth)[0]
                return projected_pair(total,anisotropic)
    if alpha1 or alpha2:
        from ._disc_alpha_moments import alpha_harmonics
        projected_harmonics=alpha_harmonics(precision,alpha1,alpha2,kernel_name)
        projected_vector=wp.vec4 if precision=='float32' else wp.vec4d
        axes3=tuple((0,)*(3-i)+(1,)*i for i in range(4))
        axes4=tuple((0,)*(4-i)+(1,)*i for i in range(5))
        isotropic4=(3,0,1,0,3)
        combinations=((0,1,2,3),(0,2,1,3),(0,3,1,2),(1,2,0,3),(1,3,0,2),(2,3,0,1))
    if alpha2:
        from ._disc_wendland_mass import _coefficients,mass_functions
        from ._disc_wide_arc import wide_function
        kind='w2_morris_trace' if kernel_name=='w2' else kernel_name+'_alpha_radial2'
        projected_scale2=-2. if kernel_name=='w2' else -1.
        projected_full2=projected_scale2*_coefficients(kind,1)[2]
        projected_radial2,_=mass_functions(precision,kind)
        projected_radial2_wide=wide_function(precision,kind,occupancy=True,gradient=False,hessian=False)

        @wp.func
        def projected_trace_square(r:real,d:real,gap:real,depth:real):
            if depth<=real(0.):
                if gap<real(0.):
                    return real(wp.static(projected_full2))
                return real(0.)
            if d>real(0.) and r<real(1.) and fma(r,r,d*d)<real(1.):
                return real(wp.static(projected_scale2))*projected_radial2_wide(r,d,gap,depth)[0]
            return real(wp.static(projected_scale2))*projected_radial2(r,d,gap,depth)
    if morris_slot>=0 or morris_second:
        from ._disc_morris import scalar_function
        morris_arc,morris_centered,morris_small=scalar_function(precision,'cubic_outer' if cubic else kernel_name)
        if cubic:
            morris_inner,morris_inner_centered,morris_inner_small=scalar_function(precision,'cubic_inner')
    if morris_first or morris_second:
        from ._disc_morris_moments import morris_harmonics
        morris_weighted=morris_harmonics(precision,morris_first,morris_second,'cubic_outer' if cubic else kernel_name)
        if cubic:
            morris_inner_weighted=morris_harmonics(precision,morris_first,morris_second,'cubic_inner')
        morris_pair=wp.vec2 if precision=='float32' else wp.vec2d
    if morris_second:
        from ._disc_wendland_mass import _coefficients,mass_functions
        from ._disc_wide_arc import wide_function
        trace_kind='w2_morris_trace' if kernel_name=='w2' else kernel_name+'_alpha_radial2'
        morris_axis_scale=-2. if kernel_name=='w2' else -1.
        morris_full_trace=_coefficients(trace_kind,1)[2]
        morris_trace,_=mass_functions(precision,trace_kind)
        morris_trace_wide=wide_function(precision,trace_kind,occupancy=True,gradient=False,hessian=False)

        @wp.func
        def morris_polynomial_trace(r:real,d:real,gap:real,depth:real):
            if depth<=real(0.):
                if gap<real(0.):
                    return real(wp.static(morris_full_trace))
                return real(0.)
            if d>real(0.) and r<real(1.) and fma(r,r,d*d)<real(1.):
                return morris_trace_wide(r,d,gap,depth)[0]
            return morris_trace(r,d,gap,depth)
    if cone:
        from ._disc_cone import magnitude_function
        cone_magnitude = magnitude_function(precision)
    if higher_gradient:
        from ._disc_tensile import cubic_function,magnitude_function
        if cubic:
            gradient_magnitude = cubic_function(precision)
            small_cubic_gradient = cubic_function(precision,extended_arc=True)
            if hessian:
                trace = cubic_function(precision,trace=True)
                small_cubic_trace = cubic_function(precision,trace=True,extended_arc=True)
        else:
            gradient_magnitude = magnitude_function(precision,kernel_name,resolved=hessian or wendland_mass)
            if hessian:
                trace = magnitude_function(precision,kernel_name,trace=True,resolved=True)
            if small_mass_gradient or small_hessian or (whole_gradient and precision=='float64'):
                small_gradient = magnitude_function(precision,kernel_name)
            if small_hessian:
                small_trace = magnitude_function(precision,kernel_name,trace=True)
    elif hessian:
        from ._disc_gradient_small import gradient_function
        boundary = gradient_function(precision, hessian=True)
        if precision == 'float32':
            from ._disc_scalar import surface_gap_function
            surface_gap = surface_gap_function(precision)
    elif gradient:
        from ._disc_gradient_small import gradient_function
        gradient_magnitude = gradient_function(precision)
    if needs_mass:
        if cubic:
            from ._disc_scalar import cubic_mass_functions
            mass,tail = cubic_mass_functions(precision)
        elif wendland_mass:
            from ._disc_wendland_mass import mass_functions
            mass,tail = mass_functions(precision,kernel_name)
        else:
            mass = mass_function(precision)
            tail = tail_function(precision)
        if outside:
            from ..edge.kernels import KERNELS
            from ._disc_wide_arc import wide_function
            missing_wide=wide_function(precision,kernel_name,occupancy=True,gradient=False,hessian=False)
            outer = KERNELS[kernel_name].pieces[-1][2]
            # The centred remainder is the integral of the last kernel piece
            # in depth z = 1-r, multiplied by the radial Jacobian 2(1-z).
            depth_coeff = tuple(sum(outer[n]*comb(n,j)*(-1)**j for n in range(j,len(outer)))
                                for j in range(len(outer)))
            annulus = tuple(float(2*(coeff-previous)/(j+1)) for j,(coeff,previous) in enumerate(
                zip(depth_coeff+(0,),(0,)+depth_coeff)))
            low_order = next(i+1 for i,x in enumerate(annulus) if x != 0.)
            annulus = annulus[low_order-1:]
            if kernel_name in ('w4','w6'):
                from ._disc_wendland_mass import mass_functions
                _,missing_tail=mass_functions(precision,kernel_name,support_deficit=True)
            else:
                missing_tail=tail_function(precision,cubic_basis=cubic,complement=True)
    columns = tuple(live.index(channel) for channel in requested)
    result = wp.types.vector(length=len(live), dtype=real)
    degree = 4 if precision == 'float32' else 8
    series = tuple((-1)**(k+1)*2**(2*k)/factorial(2*k+1) for k in range(1,degree+1))
    from ._disc_circle import circle_functions
    circle = circle_functions(precision)
    fma,contains_support,distance = circle.fma,circle.contains_support,circle.distance
    circle_signed_distance = circle.signed_distance

    @wp.func
    def segment(numerator: real, denominator: real):
        # The half-angle tangent is numerator/denominator. Its two factors
        # also give sin(angle)*cos(angle) without evaluating trigonometry twice.
        angle = real(2)*wp.atan2(numerator,denominator)
        if angle >= real(.5):
            a, b = numerator*numerator, denominator*denominator
            inverse = real(1)/(a+b)
            sine = real(2)*numerator*denominator*inverse
            cosine = (b-a)*inverse
            return angle-sine*cosine
        square = angle*angle
        polynomial = real(wp.static(series[-1]))
        for i in range(wp.static(degree-1)):
            polynomial = fma(square,polynomial,real(wp.static(series[degree-2-i])))
        return angle*square*polynomial

    @wp.func
    def lens_area(r: real, h: real, d: real, exterior_depth: real):
        rr = r/h
        # Internal tangency includes the entire smaller circle.
        near = (d-wp.max(r,h))+wp.min(r,h)
        if near <= real(0):
            smaller = wp.min(r,h)
            return smaller*(real(pi)*smaller)
        # Half-angle factors (d+r-h) and (d+h-r), in support units.
        inner = near/h
        outer = d/h+wp.abs(rr-real(1))
        disc_chord, support_chord = inner, outer
        if r >= h:
            disc_chord, support_chord = outer, inner
        span = rr+real(1)+d/h
        disc_segment = segment(wp.sqrt(exterior_depth*support_chord),wp.sqrt(span*disc_chord))
        support_segment = segment(wp.sqrt(exterior_depth*disc_chord),wp.sqrt(span*support_chord))
        return h*(h*(rr*rr*disc_segment+support_segment))

    @wp.func
    def exterior_area(r:real, h:real, d:real):
        rr = r/h
        annulus = real(pi)*((h-r)/h)*(real(1.)+rr)
        inner = ((d-wp.max(r,h))+wp.min(r,h))/h
        if inner<=real(0.):
            return h*(h*wp.max(real(0.),annulus))
        overlap = ((wp.max(r,h)-d)+wp.min(r,h))/h
        span = rr+real(1.)+d/h
        outer = d/h+wp.abs((r-h)/h)
        u,v = wp.sqrt(overlap*inner),wp.sqrt(span*outer)
        w,z = wp.sqrt(overlap*outer),wp.sqrt(span*inner)
        if r>=h:
            # The cavity and support arcs share their chord. Evaluate the
            # missing support segment directly instead of subtracting two balls.
            return h*(h*fma(-rr*rr,segment(u,v),segment(z,w)))
        return h*(h*fma(rr*rr,segment(z,w),annulus-segment(u,v)))

    @wp.func
    def derivatives(values: result, q: vec, center: vec, d: real, radius: real,
                    h: real, signed_gap: real, depth: real):
        if depth > real(0) and d > real(0):
            remainder=real(0.)
            if wp.static(whole_gradient):
                scaled_distance=d/h
                remainder=(real(1.)-wp.max(radius,scaled_distance))-wp.min(radius,scaled_distance)
            inward_x, inward_y = (center[0]-q[0])/d,(center[1]-q[1])/d
            strength = real(0)
            if wp.static(hessian):
                trace_value,isotropic=real(0.),real(0.)
                if wp.static(higher_gradient):
                    d_u=d/h
                    magnitude=real(0.)
                    if wp.static(small_hessian):
                        if radius<real(1.):
                            magnitude=small_gradient(radius,d_u,signed_gap,depth)
                            trace_value=small_trace(radius,d_u,signed_gap,depth)
                        else:
                            magnitude=gradient_magnitude(radius,d_u,signed_gap,depth)
                            trace_value=trace(radius,d_u,signed_gap,depth)
                    else:
                        if radius<real(1.) and depth>wp.min(radius,d_u):
                            magnitude=small_cubic_gradient(radius,d_u,signed_gap,depth)
                            trace_value=small_cubic_trace(radius,d_u,signed_gap,depth)
                        else:
                            magnitude=gradient_magnitude(radius,d_u,signed_gap,depth)
                            trace_value=trace(radius,d_u,signed_gap,depth)
                    isotropic=-magnitude/d_u
                    strength=magnitude/h
                else:
                    terms = boundary(radius,d/h,signed_gap,depth)
                    trace_value,isotropic=terms[0],terms[1]
                    strength=terms[2]/h
                radial = trace_value-real(2)*isotropic
                if wp.static(xx_slot >= 0):
                    values[wp.static(xx_slot)] = fma(radial,inward_x*inward_x,isotropic)/h/h
                if wp.static(xy_slot >= 0):
                    values[wp.static(xy_slot)] = (radial*inward_x*inward_y)/h/h
                if wp.static(yy_slot >= 0):
                    values[wp.static(yy_slot)] = fma(radial,inward_y*inward_y,isotropic)/h/h
            elif wp.static(gradient):
                if wp.static(whole_gradient):
                    if remainder>=real(0.):
                        strength=contained_gradient(radius,d/h,wp.abs(signed_gap),depth,remainder)/h
                    else:
                        if wp.static(precision=='float64'):
                            if radius<real(1.) and depth>real(wp.static(limit))*wp.min(radius,d/h):
                                strength=small_gradient(radius,d/h,wp.abs(signed_gap),depth)/h
                            else:
                                strength=gradient_magnitude(radius,d/h,wp.abs(signed_gap),depth)/h
                        else:
                            strength=gradient_magnitude(radius,d/h,wp.abs(signed_gap),depth)/h
                elif wp.static(small_mass_gradient):
                    if radius<real(1.):
                        strength=small_gradient(radius,d/h,wp.abs(signed_gap),depth)/h
                    else:
                        strength=gradient_magnitude(radius,d/h,wp.abs(signed_gap),depth)/h
                elif wp.static(cubic):
                    scaled_distance=d/h
                    if radius<real(1.) and depth>wp.min(radius,scaled_distance):
                        strength=small_cubic_gradient(radius,scaled_distance,wp.abs(signed_gap),depth)/h
                    else:
                        strength=gradient_magnitude(radius,scaled_distance,wp.abs(signed_gap),depth)/h
                else:
                    strength=gradient_magnitude(radius,d/h,wp.abs(signed_gap),depth)/h
            if wp.static(gx_slot >= 0):
                values[wp.static(gx_slot)] = strength*inward_x
            if wp.static(gy_slot >= 0):
                values[wp.static(gy_slot)] = strength*inward_y
            if wp.static(cone):
                cone_strength = cone_magnitude(radius,d/h,wp.abs(signed_gap),depth)/h
                if wp.static(cx_slot >= 0):
                    values[wp.static(cx_slot)] = cone_strength*inward_x
                if wp.static(cy_slot >= 0):
                    values[wp.static(cy_slot)] = cone_strength*inward_y
        if wp.static(hessian):
            if d == real(0) and radius < real(1):
                gap = real(1)-radius
                gap2=gap*gap
                profile=real(-140)*gap2*gap
                if wp.static(kernel_name=='w4'):
                    profile=real(-168)*gap2*gap2*gap*fma(real(5.),radius,real(1.))
                elif wp.static(kernel_name=='w6'):
                    profile=real(wp.static(-1716./7))*gap2*gap2*gap2*gap*fma(radius,fma(real(16.),radius,real(7.)),real(1.))
                isotropic=(profile*radius*radius)/h/h
                if wp.static(cubic):
                    slope=gap2
                    if radius<real(.5):
                        slope=radius*fma(real(-3.),radius,real(2.))
                    isotropic=(-real(wp.static(240./7.))*radius*slope)/h/h
                if wp.static(xx_slot >= 0):
                    values[wp.static(xx_slot)] = isotropic
                if wp.static(yy_slot >= 0):
                    values[wp.static(yy_slot)] = isotropic
        return values

    @wp.func
    def pack_first(values:result,axis:vec,physical_moment:real,isotropic:real,anisotropic:real):
        if wp.static(mx >= 0):
            values[wp.static(mx)] = physical_moment*axis[0]
        if wp.static(my >= 0):
            values[wp.static(my)] = physical_moment*axis[1]
        if wp.static(cxx >= 0):
            values[wp.static(cxx)] = fma(anisotropic,axis[0]*axis[0],isotropic)
        if wp.static(cyy >= 0):
            values[wp.static(cyy)] = fma(anisotropic,axis[1]*axis[1],isotropic)
        cross = (anisotropic*axis[0])*axis[1]
        if wp.static(cxy >= 0):
            values[wp.static(cxy)] = cross
        if wp.static(cyx >= 0):
            values[wp.static(cyx)] = cross
        return values

    @wp.func
    def second_hessians(values:result,axis:vec,distance:real,radius:real,gap:real,depth:real,
                        covariance_iso:real,covariance_aniso:real):
        flux=vec4(real(0.))
        central=real(0.)
        orthogonal=vec(-axis[1],axis[0],real(0.))
        if depth>real(0.):
            if distance>real(0.):
                flux=quadratic_flux(radius,distance,gap,depth)
            else:
                r2=radius*radius
                e=real(1.)-radius
                central=real(-35.)*(r2*r2)*(e*e*e)
                if wp.static(kernel_name=='w4'):
                    central=real(-42.)*(r2*r2)*(e*e*e*e*e)*fma(real(5.),radius,real(1.))
                elif wp.static(kernel_name=='w6'):
                    shape=fma(fma(real(16.),radius,real(7.)),radius,real(1.))
                    central=real(wp.static(-429./7.))*(r2*r2)*(e*e*e*e*e*e*e)*shape
                elif wp.static(cubic):
                    shape=e*e/radius
                    if radius<real(.5):
                        shape=fma(real(-3.),radius,real(2.))
                    central=real(wp.static(-60./7.))*(r2*r2)*shape
        for i in range(9):
            if wp.static(second_hessian_slots[i]>=0):
                a,b,j,k=wp.static(second_hessian_axes[i][0]),wp.static(second_hessian_axes[i][1]),wp.static(second_hessian_axes[i][2]),wp.static(second_hessian_axes[i][3])
                normal=axis[a]*axis[b]*axis[j]
                two=axis[a]*orthogonal[b]*orthogonal[j]+orthogonal[a]*(axis[b]*orthogonal[j]+orthogonal[b]*axis[j])
                one=orthogonal[a]*axis[b]*axis[j]+axis[a]*(orthogonal[b]*axis[j]+axis[b]*orthogonal[j])
                tangent=orthogonal[a]*orthogonal[b]*orthogonal[j]
                value=fma(axis[k],fma(flux[0],normal,flux[1]*two),
                          orthogonal[k]*fma(flux[2],one,flux[3]*tangent))
                if wp.static((a==b and j==k) or (a==j and b==k) or (a==k and b==j)):
                    multiplicity=wp.static(int(a==b and j==k)+int(a==j and b==k)+int(a==k and b==j))
                    value=fma(real(wp.static(multiplicity)),central,value)
                if wp.static(a==k):
                    value=fma(covariance_aniso,axis[b]*axis[j],value)
                    if wp.static(b==j):
                        value+=covariance_iso
                if wp.static(b==k):
                    value=fma(covariance_aniso,axis[a]*axis[j],value)
                    if wp.static(a==j):
                        value+=covariance_iso
                values[wp.static(second_hessian_slots[i])]=value
        return values

    @wp.func
    def first_weights(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real,occupancy:real,
                      mass_baseline:real):
        axis = vec(real(0.))
        terms = vec(real(0.))
        magnitude=real(0.)
        radial_flux=real(0.)
        if d > real(0.) and depth > real(0.):
            axis = vec((center[0]-q[0])/d,(center[1]-q[1])/d,real(0.))
            if wp.static(higher_first):
                distance=d/h
                if r<real(1.) and depth>wp.min(r,distance):
                    magnitude=first_magnitude_small(r,distance,gap,depth)
                    if wp.static(covariance):
                        radial_flux=first_flux_small(r,distance,gap,depth)
                else:
                    magnitude=first_magnitude(r,distance,gap,depth)
                    if wp.static(covariance):
                        radial_flux=first_flux(r,distance,gap,depth)
                if wp.static(cubic):
                    inner_depth=real(1.)-real(2.)*wp.abs(gap)
                    inner=real(0.)
                    if inner_depth>real(0.):
                        inner=first_magnitude(real(2.)*r,real(2.)*distance,real(2.)*gap,inner_depth)
                    if wp.static(covariance):
                        inner_flux=real(0.)
                        if inner_depth>real(0.):
                            inner_flux=first_flux(real(2.)*r,real(2.)*distance,real(2.)*gap,inner_depth)
                        radial_flux=fma(real(8.),radial_flux,-inner_flux)/real(7.)
                    magnitude=fma(real(8.),magnitude,-real(.5)*inner)/real(7.)
            else:
                terms = weighted_boundary(r,d/h,gap,depth)
                magnitude=terms[2]
        isotropic,anisotropic = occupancy,real(0.)
        if wp.static(covariance):
            if wp.static(higher_first):
                if d>real(0.) and depth>real(0.):
                    tangent=magnitude/(d/h)
                    isotropic-=tangent
                    anisotropic=fma(real(2.),tangent,radial_flux)
                elif d==real(0.) and r<real(1.):
                    e=real(1.)-r
                    e2=e*e
                    profile=real(0.)
                    if wp.static(kernel_name=='w4'):
                        profile=real(9.)*e2*e2*e2*fma(r,fma(real(wp.static(35./3.)),r,real(6.)),real(1.))
                    elif wp.static(kernel_name=='w6'):
                        p=fma(r,fma(r,fma(real(32.),r,real(25.)),real(8.)),real(1.))
                        profile=real(wp.static(78./7.))*e2*e2*e2*e2*p
                    else:
                        inner=wp.max(real(.5)-r,real(0.))
                        profile=real(wp.static(80./7.))*fma(e2,e,-real(4.)*inner*inner*inner)
                    isotropic=fma(-r*r,profile,isotropic)
            else:
                isotropic += terms[1]
                anisotropic = terms[0]-real(2.)*terms[1]
                if d == real(0.) and r < real(1.):
                    e = real(1.)-r
                    isotropic -= real(7.)*r*r*(e*e)*(e*e)*(real(1.)+real(4.)*r)
        if wp.static(quadratic_hessian):
            values=second_hessians(values,axis,d/h,r,gap,depth,isotropic+mass_baseline,anisotropic)
        return pack_first(values,axis,h*magnitude,isotropic,anisotropic)

    @wp.func
    def second_weights(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
        trace_value=real(0.)
        anisotropy=real(0.)
        e=vec(real(0.))
        if depth<=real(0.):
            if gap<real(0.):
                trace_value=real(wp.static(second_full))
        else:
            trace_value=second_trace(r,d/h,gap,depth)
            if d>real(0.):
                e=(center-q)/d
                anisotropy=second_anisotropy(r,d/h,gap,depth)/(d/h)
        tangent=real(.5)*(trace_value-anisotropy)
        if wp.static(mxx>=0):
            values[wp.static(mxx)]=h*(h*fma(anisotropy,e[0]*e[0],tangent))
        if wp.static(mxy>=0):
            values[wp.static(mxy)]=h*(h*(anisotropy*e[0]*e[1]))
        if wp.static(myy>=0):
            values[wp.static(myy)]=h*(h*fma(anisotropy,e[1]*e[1],tangent))
        if wp.static(third_gradient):
            inward=e
            orthogonal=vec(-inward[1],inward[0],real(0.))
            flux=vec4(real(0.))
            centre_flux=real(0.)
            if depth>real(0.):
                if d>real(0.):
                    flux=third_gradient_flux(r,d/h,gap,depth)
                else:
                    e1=real(1.)-r
                    if wp.static(kernel_name=='w2'):
                        profile=real(7.)*api.power(e1,4)*fma(real(4.),r,real(1.))
                    elif wp.static(kernel_name=='w4'):
                        profile=real(9.)*api.power(e1,6)*fma(r,fma(real(wp.static(35./3.)),r,real(6.)),real(1.))
                    elif wp.static(kernel_name=='w6'):
                        profile=real(wp.static(78./7.))*api.power(e1,8)*fma(r,fma(r,fma(real(32.),r,real(25.)),real(8.)),real(1.))
                    else:
                        half=wp.max(real(.5)-r,real(0.))
                        profile=real(wp.static(80./7.))*fma(e1*e1,e1,-real(4.)*half*half*half)
                    r2=r*r
                    centre_flux=-real(.25)*r2*r2*profile
            for i in range(8):
                if wp.static(third_gradient_slots[i]>=0):
                    a,b,c,j=(wp.static(third_gradient_axes[i][0]),wp.static(third_gradient_axes[i][1]),
                             wp.static(third_gradient_axes[i][2]),wp.static(third_gradient_axes[i][3]))
                    normal=inward[a]*inward[b]*inward[c]
                    two=inward[a]*orthogonal[b]*orthogonal[c]+orthogonal[a]*(inward[b]*orthogonal[c]+orthogonal[b]*inward[c])
                    one=orthogonal[a]*inward[b]*inward[c]+inward[a]*(orthogonal[b]*inward[c]+inward[b]*orthogonal[c])
                    transverse=orthogonal[a]*orthogonal[b]*orthogonal[c]
                    value=fma(inward[j],fma(flux[0],normal,flux[1]*two),orthogonal[j]*fma(flux[2],one,flux[3]*transverse))
                    if wp.static(a==j):
                        value=fma(anisotropy,inward[b]*inward[c],value)
                        if wp.static(b==c):
                            value+=tangent+centre_flux
                    if wp.static(b==j):
                        value=fma(anisotropy,inward[a]*inward[c],value)
                        if wp.static(a==c):
                            value+=tangent+centre_flux
                    if wp.static(c==j):
                        value=fma(anisotropy,inward[a]*inward[b],value)
                        if wp.static(a==b):
                            value+=tangent+centre_flux
                    values[wp.static(third_gradient_slots[i])]=h*(h*value)
        return values

    @wp.func
    def higher_weights(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
        axis=vec(real(1.),real(0.),real(0.))
        if d>real(0.):
            axis=(center-q)/d
        h2=h*h
        h4=h2*h2
        radius=d/h
        circle=higher_moment_type(real(0.))
        if d>real(0.) and depth>real(0.):
            absolute=wp.abs(gap)
            circle=higher_circle(r,radius,absolute,depth*(real(1.)+absolute))
        if wp.static(fourth):
            raw4=fourth_shared(r,radius,gap,depth,axis,circle)
            for i in range(5):
                if wp.static(fourth_slots[i]>=0):
                    values[wp.static(fourth_slots[i])]=h4*raw4[i]
        if wp.static(fifth):
            raw=fifth_read(r,radius,gap,depth,axis,circle)
            for i in range(6):
                if wp.static(fifth_slots[i]>=0):
                    values[wp.static(fifth_slots[i])]=h*(h4*raw[i])
        if wp.static(sixth):
            raw6=sixth_read(r,radius,gap,depth,axis,circle)
            for i in range(7):
                if wp.static(sixth_slots[i]>=0):
                    values[wp.static(sixth_slots[i])]=h2*(h4*raw6[i])
        return values

    @wp.func
    def fourth_weights(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
        axis=vec(real(1.),real(0.),real(0.))
        if d>real(0.):
            axis=(center-q)/d
        orthogonal=vec(-axis[1],axis[0],real(0.))
        components=fourth_read(r,d/h,gap,depth)
        hh=h*h
        for i in range(5):
            if wp.static(fourth_slots[i]>=0):
                a,b,c,k=(wp.static(fourth_axes[i][0]),wp.static(fourth_axes[i][1]),
                         wp.static(fourth_axes[i][2]),wp.static(fourth_axes[i][3]))
                x0=axis[a]*axis[b]
                x1=fma(axis[a],orthogonal[b],orthogonal[a]*axis[b])
                x2=orthogonal[a]*orthogonal[b]
                y0=axis[c]*axis[k]
                y1=fma(axis[c],orthogonal[k],orthogonal[c]*axis[k])
                y2=orthogonal[c]*orthogonal[k]
                mixed=fma(x0,y2,fma(x1,y1,x2*y0))
                value=fma(components[0],x0*y0,fma(components[1],mixed,components[2]*(x2*y2)))
                values[wp.static(fourth_slots[i])]=hh*(hh*value)
        return values

    @wp.func
    def quadratic_gradient_entry(e:vec,tangent:real,anisotropy:real,a:int,b:int,j:int):
        isotropy=real(0.)
        if a==b:
            isotropy+=e[j]
        if a==j:
            isotropy+=e[b]
        if b==j:
            isotropy+=e[a]
        return fma(anisotropy,e[a]*e[b]*e[j],tangent*isotropy)

    @wp.func
    def third_hessian_weights(values:result,e:vec,r:real,distance:real,h:real,gap:real,depth:real,tangent:real,anisotropy:real):
        orthogonal=vec(-e[1],e[0],real(0.))
        flux=third_hessian_flux(r,distance,gap,depth)
        for i in range(12):
            if wp.static(third_hessian_slots[i]>=0):
                a,b,c=wp.static(third_hessian_axes[i][0]),wp.static(third_hessian_axes[i][1]),wp.static(third_hessian_axes[i][2])
                j,k=wp.static(third_hessian_axes[i][3]),wp.static(third_hessian_axes[i][4])
                x0=e[a]*e[b]
                x1=fma(e[a],orthogonal[b],orthogonal[a]*e[b])
                x2=orthogonal[a]*orthogonal[b]
                y0=e[c]*e[j]
                y1=fma(e[c],orthogonal[j],orthogonal[c]*e[j])
                y2=orthogonal[c]*orthogonal[j]
                c0=x0*y0
                c1=fma(x0,y1,x1*y0)
                c2=fma(x0,y2,fma(x1,y1,x2*y0))
                c3=fma(x1,y2,x2*y1)
                c4=x2*y2
                value=fma(e[k],fma(flux[0],c0,fma(flux[1],c2,flux[2]*c4)),orthogonal[k]*fma(flux[3],c1,flux[4]*c3))
                if wp.static(a==k):
                    value+=quadratic_gradient_entry(e,tangent,anisotropy,b,c,j)
                if wp.static(b==k):
                    value+=quadratic_gradient_entry(e,tangent,anisotropy,a,c,j)
                if wp.static(c==k):
                    value+=quadratic_gradient_entry(e,tangent,anisotropy,a,b,j)
                values[wp.static(third_hessian_slots[i])]=h*value
        return values

    def third_rank_components(indices,targets,trace,cross,scale_power,linear_isotropic=None):
        @wp.func
        def components(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
            if depth>real(0.) and d>real(0.):
                e=(center-q)/d
                distance=d/h
                tangent,anisotropy,extra,scale=real(0.),real(0.),real(0.),h
                if wp.static(scale_power==3):
                    scale=h*(h*h)
                if wp.static(scale_power!=-1):
                    tangent=cross(r,distance,gap,depth)/(real(12.)*distance*distance)
                    anisotropy=fma(real(-4.),tangent,trace(r,distance,gap,depth))
                else:
                    scale=real(1.)/h
                    if wp.static(kernel_name=='w2'):
                        if r<real(1.):
                            radial=small_first_boundary(r,distance,gap,depth)
                            tangent=radial[2]
                            extra=radial[1]-tangent
                            anisotropy=fma(real(-2.),tangent,radial[0]-radial[1])
                        else:
                            tangent=cross(r,distance,gap,depth)/(real(12.)*distance*distance)
                            anisotropy=fma(real(-4.),tangent,trace(r,distance,gap,depth))
                            extra=real(-14.)*linear_isotropic(r,distance,gap,depth)
                    elif wp.static(cubic):
                        angular=cubic_first_hessian(r,distance,gap,depth)
                        tangent,extra=angular[1],angular[2]
                        anisotropy=fma(real(-4.),tangent,angular[0])
                    else:
                        tangent=cross(r,distance,gap,depth)/(real(12.)*distance*distance)
                        anisotropy=fma(real(-4.),tangent,trace(r,distance,gap,depth))
                        extra=real(isotropic_scale)*linear_isotropic(r,distance,gap,depth)
                for k in range(wp.static(len(indices))):
                    if wp.static(targets[k]>=0):
                        i=wp.static(indices[k][0])
                        j=wp.static(indices[k][1])
                        a=wp.static(indices[k][2])
                        isotropy=real(0.)
                        if wp.static(i==j):isotropy+=e[a]
                        if wp.static(i==a):isotropy+=e[j]
                        if wp.static(j==a):isotropy+=e[i]
                        isotropic=tangent*isotropy
                        if wp.static(scale_power==-1 and j==a):
                            isotropic=fma(extra,e[i],isotropic)
                        values[wp.static(targets[k])]=scale*fma(anisotropy,e[i]*e[j]*e[a],isotropic)
                if wp.static(third_hessian and scale_power==1):
                    values=third_hessian_weights(values,e,r,distance,h,gap,depth,tangent,anisotropy)
            return values

        return components

    if quadratic_gradient:
        indices=((0,0,0),(0,0,1),(0,1,0),(0,1,1),(1,1,0),(1,1,1))
        second_weight_derivatives=third_rank_components(indices,quadratic_slots,quadratic_trace,quadratic_cross,1)
    if third:
        indices=((0,0,0),(0,0,1),(0,1,1),(1,1,1))
        third_weights=third_rank_components(indices,third_slots,third_trace,third_cross,3)
    if linear_hessian:
        indices=((0,0,0),(0,0,1),(0,1,1),(1,0,0),(1,0,1),(1,1,1))
        first_hessian_weights=third_rank_components(indices,first_hessian_slots,first_hessian_trace,
                                                    first_hessian_cross,-1,first_hessian_isotropic)

    @wp.func
    def projected_viscosity(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
        trace=real(0.)
        delta=real(0.)
        e=vec(real(0.))
        if depth<=real(0.):
            if gap<real(0.):
                trace=real(wp.static(projected_full))
        else:
            terms=projected(r,d/h,gap,depth)
            trace,delta=terms[0],terms[1]
            if d>real(0.):
                e=(center-q)/d
        tangent=real(.5)*(trace-delta)
        if wp.static(axx>=0):
            values[wp.static(axx)]=fma(delta,e[0]*e[0],tangent)/h/h
        if wp.static(axy>=0):
            values[wp.static(axy)]=(delta*e[0]*e[1])/h/h
        if wp.static(ayy>=0):
            values[wp.static(ayy)]=fma(delta,e[1]*e[1],tangent)/h/h
        return values

    @wp.func
    def weighted_projection(values:result,q:vec,center:vec,r:real,d:real,h:real,gap:real,depth:real):
        e=vec(real(0.))
        part=projected_vector(real(0.))
        distance=d/h
        active=d>real(0.) and depth>real(0.)
        if active:
            e=(center-q)/d
            part=projected_harmonics(r,distance,gap,depth)
            if wp.static(cubic):
                twice=real(2.)*gap
                inner_depth=real(1.)-wp.abs(twice)
                if inner_depth>real(0.):
                    inner=projected_harmonics(real(2.)*r,real(2.)*distance,twice,inner_depth)
                    alpha_scale=projected_vector(real(.25),real(.25),real(.125),real(.125))
                    part-=wp.cw_mul(alpha_scale,inner)
        if wp.static(alpha1):
            trace,cross=part[0],part[1]
            radial=fma(real(-4.),cross,trace)
            for j in range(4):
                if wp.static(alpha1_slots[j]>=0):
                    a,b,c=wp.static(axes3[j][0]),wp.static(axes3[j][1]),wp.static(axes3[j][2])
                    isotropic=real(0.)
                    if wp.static(a==b):isotropic+=e[c]
                    if wp.static(a==c):isotropic+=e[b]
                    if wp.static(b==c):isotropic+=e[a]
                    values[wp.static(alpha1_slots[j])]=fma(radial,e[a]*e[b]*e[c],cross*isotropic)/h
        if wp.static(alpha2):
            total=projected_trace_square(r,distance,gap,depth)
            if wp.static(cubic):
                twice=real(2.)*gap
                total-=real(.125)*projected_trace_square(real(2.)*r,real(2.)*distance,
                                                        twice,real(1.)-wp.abs(twice))
            isotropic_amount=real(.125)*total
            second,fourth=part[2],part[2]+part[3]
            cross=fma(real(-.125),fourth,isotropic_amount)
            shared=fma(real(.125),fourth,real(3.)*isotropic_amount)
            major=fma(real(.5),second,shared)
            minor=fma(real(-.5),second,shared)
            t=vec(-e[1],e[0],real(0.))
            for j in range(5):
                if wp.static(alpha2_slots[j]>=0):
                    a,b,c,last=wp.static(axes4[j][0]),wp.static(axes4[j][1]),wp.static(axes4[j][2]),wp.static(axes4[j][3])
                    value=isotropic_amount*real(wp.static(isotropic4[j]))
                    if active:
                        mixed=real(0.)
                        for k in range(6):
                            ma,mb=wp.static(axes4[j][combinations[k][0]]),wp.static(axes4[j][combinations[k][1]])
                            mc,md=wp.static(axes4[j][combinations[k][2]]),wp.static(axes4[j][combinations[k][3]])
                            mixed+=e[ma]*e[mb]*t[mc]*t[md]
                        value=fma(major,e[a]*e[b]*e[c]*e[last],
                                  fma(minor,t[a]*t[b]*t[c]*t[last],cross*mixed))
                    values[wp.static(alpha2_slots[j])]=value
        return values

    @wp.func
    def morris_viscosity(values:result,q:vec,center:vec,r:real,d:real,h:real,gap:real,depth:real):
        value=real(0.)
        if wp.static(morris_slot>=0 or morris_second):
            if depth<=real(0.):
                if gap<real(0.):
                    value=morris_centered(real(1.))
            elif d==real(0.):
                value=morris_centered(r)
            elif r>=real(1.):
                value=morris_arc(r,d/h,gap,depth)
            else:
                value=morris_small(r,d/h,gap,depth)
            if wp.static(cubic):
                inner=real(0.)
                twice=real(2.)*gap
                inner_depth=real(1.)-wp.abs(twice)
                if d==real(0.) or twice<=real(-1.):
                    inner=morris_inner_centered(wp.min(real(1.),real(2.)*r))
                elif inner_depth>real(0.):
                    if r<real(.5):
                        inner=morris_inner_small(real(2.)*r,real(2.)*(d/h),twice,inner_depth)
                    else:
                        inner=morris_inner(real(2.)*r,real(2.)*(d/h),twice,inner_depth)
                value=fma(real(-.5),inner,value)
        if wp.static(morris_slot>=0):
            values[wp.static(morris_slot)]=value/h/h
        if wp.static(morris_first or morris_second):
            axis=vec(real(0.))
            harmonics=morris_pair(real(0.))
            distance=d/h
            if d>real(0.) and depth>real(0.):
                axis=(center-q)/d
                harmonics=morris_weighted(r,distance,gap,depth)
                if wp.static(cubic):
                    twice=real(2.)*gap
                    inner_depth=real(1.)-wp.abs(twice)
                    if inner_depth>real(0.):
                        inner_harmonics=morris_inner_weighted(real(2.)*r,real(2.)*distance,twice,inner_depth)
                        harmonics-=wp.cw_mul(morris_pair(real(.25),real(.125)),inner_harmonics)
                if wp.static(morris_x>=0):
                    values[wp.static(morris_x)]=(harmonics[0]/h)*axis[0]
                if wp.static(morris_y>=0):
                    values[wp.static(morris_y)]=(harmonics[0]/h)*axis[1]
        if wp.static(morris_second):
            delta=harmonics[1]
            occupancy=morris_polynomial_trace(r,distance,gap,depth)
            if wp.static(cubic):
                twice=real(2.)*gap
                occupancy-=real(.125)*morris_polynomial_trace(real(2.)*r,real(2.)*distance,
                                                               twice,real(1.)-wp.abs(twice))
            trace=fma(real(-.0025),value,real(wp.static(morris_axis_scale))*occupancy)
            half=real(.5)*(trace-delta)
            if wp.static(morris_xx>=0):
                values[wp.static(morris_xx)]=fma(delta,axis[0]*axis[0],half)
            if wp.static(morris_xy>=0):
                values[wp.static(morris_xy)]=(delta*axis[0])*axis[1]
            if wp.static(morris_yy>=0):
                values[wp.static(morris_yy)]=fma(delta,axis[1]*axis[1],half)
        return values

    @wp.func
    def tensile_values(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real):
        if d>real(0.) and depth>real(0.):
            distance=d/h
            magnitude=real(0.)
            if wp.static(tx>=0 or ty>=0 or not cubic):
                if wp.static(higher_tensile):
                    magnitude=tensile_magnitude(r,distance,wp.abs(gap),depth)
                else:
                    remainder=(real(1.)-wp.max(r,distance))-wp.min(r,distance)
                    if remainder>real(0.):
                        magnitude=whole_tensile(r,distance,wp.abs(gap),depth,remainder)
                    else:
                        magnitude=tensile_magnitude(r,distance,wp.abs(gap),depth)
                strength=magnitude*power(h,-9)
                if wp.static(tx>=0):
                    values[wp.static(tx)]=strength*((center[0]-q[0])/d)
                if wp.static(ty>=0):
                    values[wp.static(ty)]=strength*((center[1]-q[1])/d)
            if wp.static(powered_hessian):
                scale=power(h,-10)
                x,y=(center[0]-q[0])/d,(center[1]-q[1])/d
                if wp.static(cubic):
                    axes=powered_axes(r,distance,gap,depth)
                    if wp.static(txx>=0):
                        values[wp.static(txx)]=fma(axes[0],x*x,axes[1]*(y*y))*scale
                    if wp.static(txy>=0):
                        values[wp.static(txy)]=((axes[0]-axes[1])*x*y)*scale
                    if wp.static(tyy>=0):
                        values[wp.static(tyy)]=fma(axes[0],y*y,axes[1]*(x*x))*scale
                else:
                    tangent=-magnitude/distance
                    trace=powered_trace(r,distance,gap,depth)
                    radial=trace-real(2.)*tangent
                    if wp.static(txx>=0):
                        values[wp.static(txx)]=fma(radial,x*x,tangent)*scale
                    if wp.static(txy>=0):
                        values[wp.static(txy)]=(radial*x*y)*scale
                    if wp.static(tyy>=0):
                        values[wp.static(tyy)]=fma(radial,y*y,tangent)*scale
        if wp.static(powered_hessian):
            if d==real(0.) and r<real(1.):
                tail=real(1.)-r
                if wp.static(cubic):
                    w=real(wp.static(80./(7*pi)))*tail*tail*tail
                    slope=real(wp.static(-240./7.))*tail*tail
                    if r<real(.5):
                        w=real(wp.static(80./(7*pi)))*fma(real(3.)*(r-real(1.)),r*r,real(.5))
                        slope=real(wp.static(-240./7.))*r*fma(real(-3.),r,real(2.))
                elif wp.static(kernel_name=='w2'):
                    w=real(wp.static(7./pi))*power(tail,4)*fma(real(4.),r,real(1.))
                    slope=real(-140.)*r*power(tail,3)
                elif wp.static(kernel_name=='w4'):
                    w=real(wp.static(9./pi))*power(tail,6)*fma(r,fma(real(wp.static(35./3.)),r,real(6.)),real(1.))
                    slope=real(-168.)*r*power(tail,5)*fma(real(5.),r,real(1.))
                else:
                    w=real(wp.static(78./(7*pi)))*power(tail,8)*fma(r,fma(r,fma(real(32.),r,real(25.)),real(8.)),real(1.))
                    slope=real(wp.static(-1716./7.))*r*power(tail,7)*fma(r,fma(real(16.),r,real(7.)),real(1.))
                t2=w*w
                value=((real(5.)*r*slope)*(t2*t2))*power(h,-10)
                if wp.static(txx>=0):
                    values[wp.static(txx)]=value
                if wp.static(tyy>=0):
                    values[wp.static(tyy)]=value
        return values

    @wp.func
    def wide_values(values:result,q:vec,center:vec,r:real,h:real,d:real,
                    mass_deficit:bool,cap_gap:real,cap_depth:real):
        radius,scaled_distance=r/h,d/h
        gap=(d-r)/h
        depth=((h-wp.max(r,d))+wp.min(r,d))/h
        if wp.static(precision=='float32'):
            if wp.abs(gap)<real(.5):
                gap=circle_signed_distance(q,center,r,d)/h
                depth=real(1.)-wp.abs(gap)
        if gap>=real(.5):
            depth=exterior(q,center,r,h,d)
            gap=real(1.)-depth
        if mass_deficit:
            gap,depth=cap_gap,cap_depth
        arc=wide_circle(radius,scaled_distance,gap,depth,mass_deficit)
        if wp.static(weighted):
            values[wp.static(mass_slot)]=arc[0]
        e=(center-q)/d
        if wp.static(higher_first):
            values=pack_first(values,e,-d*arc[4],arc[0]+arc[4],fma(real(-2.),arc[4],arc[3]))
        if wp.static(gradient):
            strength=-arc[2]*scaled_distance/h
            if wp.static(gx_slot>=0):values[wp.static(gx_slot)]=strength*e[0]
            if wp.static(gy_slot>=0):values[wp.static(gy_slot)]=strength*e[1]
        if wp.static(hessian):
            tangent=arc[2]
            difference=fma(real(-2.),tangent,arc[1])
            if wp.static(xx_slot>=0):values[wp.static(xx_slot)]=fma(difference,e[0]*e[0],tangent)/h/h
            if wp.static(xy_slot>=0):values[wp.static(xy_slot)]=(difference*e[0]*e[1])/h/h
            if wp.static(yy_slot>=0):values[wp.static(yy_slot)]=fma(difference,e[1]*e[1],tangent)/h/h
        if wp.static(cone):
            strength=cone_magnitude(radius,scaled_distance,wp.abs(gap),depth)/h
            if wp.static(cx_slot>=0):values[wp.static(cx_slot)]=strength*e[0]
            if wp.static(cy_slot>=0):values[wp.static(cy_slot)]=strength*e[1]
        if wp.static(area and not outside):
            overlap=((wp.max(h,r)-d)+wp.min(h,r))/h
            values[wp.static(area_slot)]=lens_area(r,h,d,overlap)
        if wp.static(morris):
            values=morris_viscosity(values,q,center,radius,d,h,gap,depth)
        if wp.static(alpha0 and kernel_name!='w2'):
            values=projected_viscosity(values,q,center,d,radius,h,gap,depth)
        if wp.static(alpha1 or alpha2):
            values=weighted_projection(values,q,center,radius,d,h,gap,depth)
        return values

    @wp.func
    def powered_values(values:result,q:vec,center:vec,d:real,r:real,h:real,gap:real,depth:real,
                       powered_deficit:bool=False):
        h2=h*h
        if wp.static(powered_cross>=0):
            if d>real(0.) and depth>real(0.):
                distance=d/h
                difference=power_second(r,distance,gap,depth)
                if wp.static(cubic):
                    twice=real(2.)*gap
                    inner_depth=real(1.)-wp.abs(twice)
                    if inner_depth>real(0.):
                        correction=power_second_inner(real(2.)*r,real(2.)*distance,twice,inner_depth)
                        difference=fma(real(-.03125),correction,difference)
                axis=(center-q)/d
                value=(difference/distance)*axis[0]*axis[1]
                values[wp.static(powered_cross)]=value/h2/h2/h2
        if wp.static(power_linear):
            if d>real(0.) and depth>real(0.):
                axis=(center-q)/d
                tangent_axis=vec(-axis[1],axis[0],real(0.))
                factors=power_linear_factors(r,d/h,gap,depth)
                for i in range(6):
                    if wp.static(powered_linear_slots[i]>=0):
                        a,j,k=wp.static(power_linear_indices[i][0]),wp.static(power_linear_indices[i][1]),wp.static(power_linear_indices[i][2])
                        axial=axis[a]*axis[j]*axis[k]
                        transverse=axis[a]*tangent_axis[j]*tangent_axis[k]
                        mixed=tangent_axis[a]*fma(tangent_axis[j],axis[k],axis[j]*tangent_axis[k])
                        value=fma(factors[0],axial,fma(factors[1],transverse,factors[2]*mixed))
                        values[wp.static(powered_linear_slots[i])]=value/h2/h2/h2/h2/h
        M=real(0.)
        if wp.static(needs_powered_mass):
            if wp.static(outside):
                if powered_deficit:
                    M=-outside_mass5(r,d/h,gap,depth)
                else:
                    M=powered_unit_mass(r,d/h,gap,depth)
            else:
                M=powered_unit_mass(r,d/h,gap,depth)
            M=M/h2/h2/h2/h2
        if wp.static(powered_slot>=0):
            values[wp.static(powered_slot)]=M
        if wp.static(power_spatial):
            amount,anisotropy=real(0.),real(0.)
            axis=vec(real(0.))
            iso=M
            if d>real(0.) and depth>real(0.):
                axis=(center-q)/d
                distance=d/h
                amount=power_magnitude(r,distance,gap,depth)
                if wp.static(power_covariance):
                    anisotropy=power_flux(r,distance,gap,depth)
                if wp.static(cubic):
                    twice=real(2.)*gap
                    inner_depth=real(1.)-wp.abs(twice)
                    if inner_depth>real(0.):
                        rm,dm=real(2.)*r,real(2.)*distance
                        amount=fma(real(-.125),power_inner_magnitude(rm,dm,twice,inner_depth),amount)
                        if wp.static(power_covariance):
                            anisotropy=fma(real(-.25),power_inner_flux(rm,dm,twice,inner_depth),anisotropy)
                if wp.static(power_covariance):
                    tangent=amount/distance
                    iso-=tangent/h2/h2/h2/h2
                    anisotropy=fma(real(2.),tangent,anisotropy)/h2/h2/h2/h2
            elif wp.static(power_covariance):
                if depth>real(0.) and d==real(0.) and r<real(1.):
                    e=real(1.)-r
                    e2=e*e
                    p=real(0.)
                    if wp.static(kernel_name=='w2'):
                        p=real(wp.static(7./pi))*e2*e2*fma(real(4.),r,real(1.))
                    elif wp.static(kernel_name=='w4'):
                        p=real(wp.static(9./pi))*e2*e2*e2*fma(r,fma(real(wp.static(35./3.)),r,real(6.)),real(1.))
                    elif wp.static(kernel_name=='w6'):
                        p=real(wp.static(78./(7.*pi)))*e2*e2*e2*e2*fma(r,fma(r,fma(real(32.),r,real(25.)),real(8.)),real(1.))
                    else:
                        t=wp.max(real(0.),real(1.)-real(2.)*r)
                        p=real(wp.static(80./(7.*pi)))*fma(real(-.5)*t,t*t,e2*e)
                    p2=p*p
                    flux=real(pi)*r*r*p2*p2*p
                    iso-=flux/h2/h2/h2/h2
            if wp.static(power_x>=0):
                values[wp.static(power_x)]=(amount/h2/h2/h2/h)*axis[0]
            if wp.static(power_y>=0):
                values[wp.static(power_y)]=(amount/h2/h2/h2/h)*axis[1]
            if wp.static(power_xx>=0):
                values[wp.static(power_xx)]=fma(anisotropy,axis[0]*axis[0],iso)
            if wp.static(power_yy>=0):
                values[wp.static(power_yy)]=fma(anisotropy,axis[1]*axis[1],iso)
            if wp.static(power_xy>=0):
                values[wp.static(power_xy)]=(anisotropy*axis[0])*axis[1]
            if wp.static(power_yx>=0):
                values[wp.static(power_yx)]=(anisotropy*axis[0])*axis[1]
        return values

    @wp.func
    def inside_contribution(q: vec, center: vec, r: real, h: real, status: wp.array(dtype=int),
                            mass_deficit:bool, powered_deficit:bool,
                            d:real, cap_gap:real, cap_depth:real):
        values = result(real(0))
        rr = r/h
        if wp.static(gradient or hessian or cone or weights or tensile):
            centered = q[0] == center[0] and q[1] == center[1]
            if wp.static(not needs_mass and not area and not hessian and not powered_hessian and not high_order_weights and not alpha and not morris and not power_integrals):
                if centered:
                    return values
        if rr < real(.125) or rr > real(16):
            if rr > real(16) and contains_support(q,center,r,h):
                if wp.static(weighted):
                    values[wp.static(mass_slot)] = real(1)
                if wp.static(area):
                    values[wp.static(area_slot)] = h*(real(pi)*h)
                if wp.static(cxx >= 0):
                    values[wp.static(cxx)] = real(1.)
                if wp.static(cyy >= 0):
                    values[wp.static(cyy)] = real(1.)
                if wp.static(mxx>=0):
                    values[wp.static(mxx)]=h*(h*real(wp.static(.5*second_full)))
                if wp.static(myy>=0):
                    values[wp.static(myy)]=h*(h*real(wp.static(.5*second_full)))
                if wp.static(axx>=0):
                    values[wp.static(axx)]=real(wp.static(.5*projected_full))/h/h
                if wp.static(ayy>=0):
                    values[wp.static(ayy)]=real(wp.static(.5*projected_full))/h/h
                if wp.static(fourth and not higher):
                    values=fourth_weights(values,q,center,real(0.),rr,h,real(-1.),real(0.))
                if wp.static(higher):
                    values=higher_weights(values,q,center,real(0.),rr,h,real(-1.),real(0.))
                if wp.static(third_gradient):
                    values=second_weights(values,q,center,real(0.),rr,h,real(-1.),real(0.))
                if wp.static(quadratic_hessian):
                    values=second_hessians(values,vec(real(0.)),real(0.),rr,real(-1.),real(0.),real(1.),real(0.))
                if wp.static(alpha1 or alpha2):
                    values=weighted_projection(values,q,center,rr,real(0.),h,real(-1.),real(0.))
                if wp.static(morris):
                    values=morris_viscosity(values,q,center,rr,real(0.),h,real(-1.),real(0.))
                if wp.static(power_integrals):
                    values=powered_values(values,q,center,real(0.),rr,h,real(-1.),real(0.))
                return values
            if wp.static(area and not (weighted or gradient or hessian or cone or weights or tensile or
                                       high_order_weights or alpha or morris or power_integrals)):
                if rr < real(.125) and contains_support(center,q,h,r):
                    values[wp.static(area_slot)] = r*(real(pi)*r)
                    return values
            wp.atomic_max(status,0,wp.static(RATIO_STATUS))
            return values

        if wp.static(not outside):
            d = distance(center,q)
        if wp.static(powered_slot>=0):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(POWER5_MASS_STATUS))
                return values
        if wp.static(power_spatial or power_linear):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(POWER5_FIRST_STATUS))
                return values
        if wp.static(powered_cross>=0):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(POWER5_XY_STATUS))
                return values
        if wp.static(powered_hessian):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(POWER5_HESSIAN_STATUS))
                return values
        if wp.static(higher_tensile):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(HIGHER_TENSILE_STATUS))
                return values
        if wp.static(second or quadratic_gradient or quadratic_hessian):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(SECOND_MOMENT_STATUS))
                return values
        if wp.static(higher):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(HIGHER_MOMENT_STATUS))
                return values
        if wp.static(fourth):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(FOURTH_MOMENT_STATUS))
                return values
        if wp.static(third or third_gradient or third_hessian):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(THIRD_MOMENT_STATUS))
                return values
        if wp.static(linear_hessian and kernel_name!='w2'):
            if rr<real(1.) and d>real(0.):
                wp.atomic_max(status,0,wp.static(FIRST_HESSIAN_STATUS))
                return values
        if wp.static(wide_polynomial):
            if rr<real(1.) and d>real(0.):
                scaled_distance=d/h
                if fma(scaled_distance,scaled_distance,rr*rr)<real(1.):
                    if wp.static(cubic or wendland_mass or hessian or higher_first):
                        return wide_values(values,q,center,r,h,d,mass_deficit,cap_gap,cap_depth)
                    else:
                        clipped=(wp.max(r,d)-h)+wp.min(r,d)
                        if clipped>real(0.) and (h-wp.abs(d-r))>real(wp.static(limit))*wp.min(r,d):
                            return wide_values(values,q,center,r,h,d,mass_deficit,cap_gap,cap_depth)
        grazing = d >= r and d-r >= real(wp.static(grazing_start))*h
        if wp.static(exterior_chart):
            if grazing:
                depth = exterior(q,center,r,h,d)
                if depth > real(0):
                    occupancy = real(0.)
                    if wp.static(needs_mass):
                        occupancy = tail(rr,d/h,real(1)-depth,depth)
                    if wp.static(weighted):
                        values[wp.static(mass_slot)] = occupancy
                    if wp.static(weights):
                        values = first_weights(values,q,center,d,rr,h,real(1.)-depth,depth,occupancy,real(0.))
                    if wp.static(needs_quadratic_values):
                        values = second_weights(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(quadratic_gradient):
                        values=second_weight_derivatives(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(third):
                        values=third_weights(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(fourth and not higher):
                        values=fourth_weights(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(higher):
                        values=higher_weights(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(linear_hessian):
                        values=first_hessian_weights(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(alpha0):
                        values = projected_viscosity(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(alpha1 or alpha2):
                        values = weighted_projection(values,q,center,rr,d,h,real(1.)-depth,depth)
                    if wp.static(morris):
                        values=morris_viscosity(values,q,center,rr,d,h,real(1.)-depth,depth)
                    if wp.static(tensile):
                        values = tensile_values(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(power_integrals):
                        values=powered_values(values,q,center,d,rr,h,real(1.)-depth,depth)
                    if wp.static(area and not outside):
                        values[wp.static(area_slot)] = lens_area(r,h,d,depth)
                    if wp.static(gradient or hessian or cone):
                        values = derivatives(values,q,center,d,rr,h,real(1)-depth,depth)
                return values

        far, near = wp.max(r,d), wp.min(r,d)
        depth = h-(far-near)
        if near < real(.5)*far:
            depth = (h-far)+near
        occupancy = real(0.)
        if wp.static(needs_mass):
            if wp.static(outside):
                if mass_deficit:
                    # Relative to full support, the mass and first-gradient
                    # diagonal retain their small cap and boundary fluxes.
                    if d==real(0.):
                        occupancy=real(wp.static(annulus[-1]))
                        for j in range(wp.static(len(annulus)-1)):
                            occupancy=fma(cap_depth,occupancy,real(wp.static(annulus[len(annulus)-2-j])))
                        occupancy=-occupancy*api.power(cap_depth,wp.static(low_order))
                    else:
                        scale=real(4.)*rr*(d/h)
                        extent=cap_depth*(real(1.)-cap_gap)
                        if scale<real(2.)*extent:
                            occupancy=missing_wide(rr,d/h,cap_gap,cap_depth,True)[0]
                        elif wp.static(cubic):
                            occupancy=real(wp.static(-8./7.))*missing_tail(rr,d/h,-cap_gap,cap_depth)
                        elif wp.static(kernel_name=='w2'):
                            occupancy=-missing_tail(rr,d/h,-cap_gap,cap_depth)
                        else:
                            occupancy=-missing_tail(rr,d/h,cap_gap,cap_depth)
            if not mass_deficit and depth <= real(0):
                occupancy = real(1) if r > d else real(0)
            elif not mass_deficit:
                if wp.static(wendland_mass):
                    gap=(d-r)/h
                    mass_depth=depth/h
                    if wp.static(precision=='float32'):
                        if wp.abs(gap)<real(.5):
                            gap=circle_signed_distance(q,center,r,d)/h
                            mass_depth=real(1)-wp.abs(gap)
                    occupancy = mass(rr,d/h,gap,mass_depth)
                elif wp.static(wide_c2_covariance):
                    scaled_distance=d/h
                    if rr<real(1.) and d>real(0.) and fma(rr,rr,scaled_distance*scaled_distance)<real(1.):
                        gap=circle_signed_distance(q,center,r,d)/h
                        occupancy=covariance_occupancy(rr,scaled_distance,gap,real(1.)-wp.abs(gap))[0]
                    else:
                        occupancy=mass(rr,scaled_distance)
                else:
                    occupancy = mass(rr,d/h)
        if wp.static(weighted):
            values[wp.static(mass_slot)] = occupancy
        if wp.static(weights):
            baseline=real(1.) if mass_deficit else real(0.)
            values = first_weights(values,q,center,d,rr,h,(d-r)/h,depth/h,occupancy,baseline)
        if wp.static(high_order_weights):
            gap,second_depth=(d-r)/h,depth/h
            if wp.static(precision=='float32'):
                if wp.abs(gap)<real(.5):
                    gap=circle_signed_distance(q,center,r,d)/h
                    second_depth=real(1.)-wp.abs(gap)
            else:
                if gap>=real(.75):
                    second_depth=exterior(q,center,r,h,d)
                    gap=real(1.)-second_depth
            if wp.static(needs_quadratic_values):
                values = second_weights(values,q,center,d,rr,h,gap,second_depth)
            if wp.static(quadratic_gradient):
                values=second_weight_derivatives(values,q,center,d,rr,h,gap,second_depth)
            if wp.static(third):
                values=third_weights(values,q,center,d,rr,h,gap,second_depth)
            if wp.static(fourth and not higher):
                values=fourth_weights(values,q,center,d,rr,h,gap,second_depth)
            if wp.static(higher):
                values=higher_weights(values,q,center,d,rr,h,gap,second_depth)
            if wp.static(linear_hessian):
                values=first_hessian_weights(values,q,center,d,rr,h,gap,second_depth)
        if wp.static(alpha or morris):
            gap,arc_depth=(d-r)/h,depth/h
            if wp.static(precision=='float32'):
                if wp.abs(gap)<real(.5):
                    gap=circle_signed_distance(q,center,r,d)/h
                    arc_depth=real(1.)-wp.abs(gap)
            else:
                if gap>=real(.75):
                    arc_depth=exterior(q,center,r,h,d)
                    gap=real(1.)-arc_depth
            if wp.static(alpha0):
                values = projected_viscosity(values,q,center,d,rr,h,gap,arc_depth)
            if wp.static(alpha1 or alpha2):
                values = weighted_projection(values,q,center,rr,d,h,gap,arc_depth)
            if wp.static(morris):
                values=morris_viscosity(values,q,center,rr,d,h,gap,arc_depth)
        if wp.static(tensile or power_integrals):
            gap = (d-r)/h
            tensile_depth = depth/h
            if wp.static(precision=='float32'):
                if wp.abs(gap)<real(.5):
                    if wp.static(powered_hessian or power_linear):
                        gap=powered_surface_gap(q,center,r,h,d)
                    else:
                        gap=circle_signed_distance(q,center,r,d)/h
                    tensile_depth=real(1.)-wp.abs(gap)
            if wp.static(tensile):
                values = tensile_values(values,q,center,d,rr,h,gap,tensile_depth)
            if wp.static(power_integrals):
                if powered_deficit:
                    gap,tensile_depth=cap_gap,cap_depth
                values=powered_values(values,q,center,d,rr,h,gap,tensile_depth,powered_deficit)
        if wp.static(gradient or hessian or cone):
            gap_u, depth_u = (d-r)/h,depth/h
            if wp.static(hessian and not higher_gradient and precision == 'float32'):
                if rr >= real(1) and wp.abs(gap_u)<real(.5):
                    gap_u = surface_gap(q,center,r,h,d)
                    depth_u = real(1)-wp.abs(gap_u)
            if wp.static(higher_gradient and precision=='float32'):
                if wp.abs(gap_u)<real(.5):
                    gap_u = circle_signed_distance(q,center,r,d)/h
                    depth_u = real(1.)-wp.abs(gap_u)
            values = derivatives(values,q,center,d,rr,h,gap_u,depth_u)
        if wp.static(area and not outside):
            # External penetration is h+r-d, including on the interior side
            # of the disc. Subtract the two similar lengths first.
            overlap = (wp.max(h,r)-d)+wp.min(h,r)
            if overlap > real(0):
                values[wp.static(area_slot)] = lens_area(r,h,d,overlap/h)
        return values

    if outside:
        powered_basis = tuple(profile=='kernel_power5' and
                              (not any(alpha) and not derivative or sum(alpha)==1 and len(derivative)==1)
                              for profile,alpha,derivative in live)

        @wp.func
        def full_support(h:real):
            values=result(real(0.))
            for j in range(wp.static(len(live))):
                if wp.static(full_values[j]!=0.):
                    values[wp.static(j)]=real(wp.static(full_values[j]))*api.power(h,wp.static(full_scales[j]))
            return values

        @wp.func
        def contribution(q:vec, center:vec, r:real, h:real, status:wp.array(dtype=int)):
            if contains_support(q,center,r,h):
                return result(real(0.))
            if not circle.overlap(q,center,h,r):
                return full_support(h)
            mass_deficit,powered_deficit=False,False
            d=distance(q,center)
            gap,cap_depth=real(0.),real(0.)
            if wp.static(needs_mass or needs_powered_mass):
                physical_gap=circle_signed_distance(q,center,r,d)
                gap,cap_depth=physical_gap/h,(h+physical_gap)/h
                extent=cap_depth*(real(1.)-gap)
                # The short cap chart has eta=extent/(4 R D) <= 1/2.
                # Centred annuli use the last polynomial piece directly.
                short_cap=gap<=real(-.625) and real(4.)*(r/h)*(d/h)>=real(2.)*extent
                if wp.static(needs_mass):
                    mass_deficit=gap<=real(-.625)
                if wp.static(needs_powered_mass):
                    powered_deficit=short_cap or (d==real(0.) and r>=real(.625)*h)
            inside=inside_contribution(q,center,r,h,status,mass_deficit,powered_deficit,d,gap,cap_depth)
            if status[0]!=0:
                return result(real(0.))
            whole=full_support(h)
            for j in range(wp.static(len(live))):
                if wp.static(unset_basis[j]):
                    if mass_deficit:
                        whole[wp.static(j)]=real(0.)
                if wp.static(powered_basis[j]):
                    if powered_deficit:
                        whole[wp.static(j)]=real(0.)
            values=whole-inside
            if wp.static(area):
                values[wp.static(area_slot)]=exterior_area(r,h,d)
            return values
    else:
        @wp.func
        def contribution(q:vec, center:vec, r:real, h:real, status:wp.array(dtype=int)):
            return inside_contribution(q,center,r,h,status,False,False,real(0.),real(0.),real(0.))

    @wp.kernel(module='unique',enable_backward=False)
    def integrate(queries: wp.array(dtype=vec), supports: wp.array(dtype=real),
                  centers: wp.array(dtype=vec), radii: wp.array(dtype=real),
                  offsets: wp.array(dtype=int), discs: wp.array(dtype=int),
                  shifts:wp.array(dtype=vec),status: wp.array(dtype=int), out: wp.array2d(dtype=real)):
        i = wp.tid()
        total, correction = result(real(0)), result(real(0))
        if status[0] == 0:
            q, h = queries[i], supports[i]
            if wp.static(outside):
                total=full_support(h)
                if offsets[i]<offsets[i+1]:
                    total=contribution(q,centers[0],radii[0],h,status)
            else:
                for index in range(offsets[i],offsets[i+1]):
                    disc = discs[index]
                    center=centers[disc]
                    if wp.static(periodic):
                        center+=shifts[index]
                    term = contribution(q,center,radii[disc],h,status)-correction
                    updated = total+term
                    correction = (updated-total)-term
                    total = updated
        for column in range(wp.static(len(columns))):
            out[i,column] = total[wp.static(columns[column])]

    wp.set_module_options({'fuse_fp':False},module=integrate.module)
    return SimpleNamespace(integrate=integrate,contribution=contribution,columns=columns)


def kernel(precision, requested, kernel_name='w2', periodic=False, *, outside=False):
    return terms(precision,requested,kernel_name,periodic,outside=outside).integrate


def launch(batch, out, status):
    evaluator = batch.evaluator
    geometry = evaluator.geometry
    if batch.query_count:
        wp.launch(evaluator.disc_action,batch.query_count,inputs=[
            batch.q,batch.h,geometry.centers,geometry.radii,batch.offsets,batch.pe,batch.shifts,status,out],
            device=evaluator.device)
