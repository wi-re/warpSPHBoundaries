"""Owned selected-type polynomial fields and exact symbolic index metadata."""
from math import prod
import operator
from numbers import Integral
import warp as wp
from .contract import monomials
from .geometry import require_geometry
from .device_buffers import require_array


class PolynomialField:
    """Physical monomials about geometry.origins, not absolute world powers.

    For typed 2D triangles that origin is the same-type element centroid.
    from_controls/basis perform this conversion; raw coefficients must already
    use that frame. Request moments remain query-centred.
    """
    def __init__(self,geometry,coefficients,*,degree=None):
        require_geometry(geometry)
        if not isinstance(coefficients,wp.array):
            raise ValueError('PolynomialField requires typed device coefficients; host dictionaries/conversion are removed')
        if not isinstance(degree,Integral):raise ValueError('device polynomial degree must be static integer metadata in [0,9]')
        try:degree=operator.index(degree)
        except TypeError:raise ValueError('device polynomial degree must be specified in [0,9]') from None
        if degree not in range(10):raise ValueError('device polynomial degree must be specified in [0,9]')
        if coefficients.ndim<2 or coefficients.shape[:2]!=(geometry.element_count,len(monomials(geometry.dimension,degree))):
            raise ValueError('device coefficients require (elements, full_monomial_count, components...) layout')
        require_array(coefficients,coefficients.shape,geometry.elements.dtype,geometry.device,'coefficients')
        from ._device_geometry import coefficient_guard
        self.geometry=geometry;self.degree=degree;self.shape=coefficients.shape[2:]
        self.coefficients=wp.clone(coefficients,requires_grad=False).reshape((geometry.element_count,coefficients.shape[1],prod(self.shape)))
        self.origins=geometry.origins;self.device_resident=True;self.status=wp.clone(geometry.status,requires_grad=False)
        self.geometry_generation=wp.clone(geometry.generation,requires_grad=False)
        if self.coefficients.size:
            wp.launch(coefficient_guard(geometry.precision),self.coefficients.shape,inputs=[self.coefficients,self.status],device=geometry.device)

    @classmethod
    def constant(cls,geometry,values):
        require_geometry(geometry)
        if not isinstance(values,wp.array) or not values.ndim:
            raise ValueError('device constant field requires typed Warp values')
        require_array(values,values.shape,geometry.elements.dtype,geometry.device,'constant values')
        if values.shape[0]!=geometry.element_count:raise ValueError('one constant value per element required')
        return cls(geometry,values.reshape((values.shape[0],1)+values.shape[1:]),degree=0)

    @classmethod
    def basis(cls,geometry,degree=1,kind='lagrange'):
        require_geometry(geometry)
        from ._device_fields import Basis
        return Basis(geometry,degree,kind).out

    @classmethod
    def from_controls(cls,geometry,controls,degree=1,kind='bernstein'):
        require_geometry(geometry)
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
