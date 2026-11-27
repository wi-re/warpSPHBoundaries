"""Owned selected-type polynomial fields and exact symbolic index metadata."""
from math import prod
import operator
from numbers import Integral
import warp as wp
from .contract import monomials
from .geometry import require_geometry
from .device_buffers import require_array


def _require_field_geometry(geometry):
    require_geometry(geometry)


class PolynomialField:
    """Physical monomials about geometry.origins, not absolute world powers.

    For typed 2D triangles that origin is the same-type element centroid.
    For a polygon, supply one typed planar origin and one body-local constant
    polynomial for the entire domain, including all its loops.
    from_controls/basis perform this conversion; raw coefficients must already
    use that frame. Internal expanded material fields declare coordinates=
    'barycentric' (homogeneous monomials) or 'bernstein' (the final packed basis)
    instead. Their evaluator shares the analytic material producer; they are
    never interpreted as physical coefficients. Physical derivative requests
    on those internal layouts are rejected.
    """
    def __init__(self,geometry,coefficients,*,degree=None,origin=None):
        _require_field_geometry(geometry)
        polygon = getattr(geometry,'boundary_edges',False)
        discs = getattr(geometry,'is_discs',False)
        real = geometry.radii.dtype if discs else geometry.elements.dtype
        count = 1 if polygon else geometry.element_count
        if polygon and origin is None:
            raise NotImplementedError('polygon edges do not define an interior field; supply one polynomial and its planar origin')
        if not polygon and origin is not None:
            raise ValueError('element fields use their geometry origins')
        if not isinstance(coefficients,wp.array):
            raise ValueError('PolynomialField requires typed device coefficients; host dictionaries/conversion are removed')
        if not isinstance(degree,Integral):raise ValueError('device polynomial degree must be static integer metadata in [0,9]')
        try:degree=operator.index(degree)
        except TypeError:raise ValueError('device polynomial degree must be specified in [0,9]') from None
        if degree not in range(10):raise ValueError('device polynomial degree must be specified in [0,9]')
        if discs and degree>3:raise NotImplementedError('disc fields support physical degrees zero through three')
        if polygon:
            require_array(origin,(2,),geometry.elements.dtype,geometry.device,'polygon field origin')
        if coefficients.ndim<2 or coefficients.shape[:2]!=(count,len(monomials(geometry.dimension,degree))):
            raise ValueError('device coefficients require (elements, full_monomial_count, components...) layout')
        require_array(coefficients,coefficients.shape,real,geometry.device,'coefficients')
        from ._device_geometry import coefficient_guard
        self.geometry=geometry;self.degree=degree;self.shape=coefficients.shape[2:]
        self.coordinates='physical'
        self.coefficients=wp.clone(coefficients,requires_grad=False).reshape((count,coefficients.shape[1],prod(self.shape)))
        self.origins=wp.clone(origin,requires_grad=False) if polygon else (geometry.centers if discs else geometry.origins);self.device_resident=True;self.status=wp.clone(geometry.status,requires_grad=False)
        self.geometry_generation=wp.clone(geometry.generation,requires_grad=False)
        if polygon:
            wp.launch(coefficient_guard(geometry.precision),(1,1,2),
                      inputs=[self.origins.reshape((1,1,2)),self.status],device=geometry.device)
        if self.coefficients.size:
            wp.launch(coefficient_guard(geometry.precision),self.coefficients.shape,inputs=[self.coefficients,self.status],device=geometry.device)

    @classmethod
    def constant(cls,geometry,values,*,origin=None):
        _require_field_geometry(geometry)
        if not isinstance(values,wp.array) or not values.ndim:
            raise ValueError('device constant field requires typed Warp values')
        real=geometry.radii.dtype if getattr(geometry,'is_discs',False) else geometry.elements.dtype
        require_array(values,values.shape,real,geometry.device,'constant values')
        count=1 if getattr(geometry,'boundary_edges',False) else geometry.element_count
        if values.shape[0]!=count:raise ValueError('one constant value per material domain or simplex element required')
        return cls(geometry,values.reshape((values.shape[0],1)+values.shape[1:]),degree=0,origin=origin)

    @classmethod
    def basis(cls,geometry,degree=1,kind='lagrange'):
        _require_field_geometry(geometry)
        if getattr(geometry,'boundary_edges',False) or getattr(geometry,'is_discs',False):
            raise NotImplementedError('polygon and disc geometries have no simplex interior basis')
        from ._device_fields import Basis
        return Basis(geometry,degree,kind).out

    @classmethod
    def from_controls(cls,geometry,controls,degree=1,kind='bernstein'):
        _require_field_geometry(geometry)
        if getattr(geometry,'boundary_edges',False) or getattr(geometry,'is_discs',False):
            raise NotImplementedError('polygon and disc geometries have no simplex interior basis')
        from ._device_fields import Controls
        return Controls(geometry,controls,degree,kind).out

    def product(self,other,action=None):
        if not isinstance(other,PolynomialField):raise ValueError('products require typed PolynomialField operands')
        from ._device_fields import Product
        return Product(self,other,action).out

    def update_controls_device(self,controls):
        """Update this control snapshot; derived products/evaluators are snapshots.

        Material/evaluator updates explicitly rebuild their retained dependencies.
        This operation changes this field only, never separately created owners.
        """
        from ._device_fields import Controls
        plan=getattr(self,'_device_plan',None)
        if not isinstance(plan,Controls):raise ValueError('requires a device field prepared from controls')
        plan.validate(controls);wp.copy(plan.controls,controls);plan.run()
        return self
