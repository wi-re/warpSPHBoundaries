"""Pure element-local polynomial fields and exact translation metadata."""
from fractions import Fraction
from itertools import product
from math import comb,factorial,prod
import numpy as np
import warp as wp
from ..mesh3d.fem import expansion,_lattice
from ..mesh3d.reference import _poly_mul
from .contract import Request,monomials

class PolynomialField:
    def __init__(self,geometry,coefficients,*,degree=None):
        if getattr(geometry,'device_resident',False):
            if not isinstance(coefficients,wp.array):
                raise ValueError('device geometry requires typed device field coefficients')
            if degree not in range(10):raise ValueError('device polynomial degree must be specified in [0,9]')
            from .device_buffers import require_array
            from ._device_geometry import coefficient_guard
            if coefficients.ndim<2 or coefficients.shape[:2]!=(geometry.element_count,len(monomials(geometry.dimension,degree))):
                raise ValueError('device coefficients require (elements, full_monomial_count, components...) layout')
            require_array(coefficients,coefficients.shape,geometry.elements.dtype,geometry.device,'coefficients')
            self.geometry=geometry;self.degree=degree;self.shape=coefficients.shape[2:]
            self.coefficients=wp.clone(coefficients).reshape((geometry.element_count,coefficients.shape[1],prod(self.shape)))
            self.origins=geometry.origins;self.device_resident=True;self.status=wp.clone(geometry.status)
            if self.coefficients.size:
                wp.launch(coefficient_guard(geometry.precision),self.coefficients.shape,inputs=[self.coefficients,self.status],device=geometry.device)
            return
        if degree is not None:raise ValueError('degree metadata is only needed for packed device coefficients')
        self.device_resident=False
        if len(coefficients)!=len(geometry.elements):
            raise ValueError("one polynomial per element required")
        self.geometry=geometry
        self.coefficients=[]
        self.shape=None
        d=geometry.dimension
        for poly in coefficients:
            packed={}
            for a,c in poly.items():
                Request(a)
                if len(a)!=d:
                    raise ValueError("field dimension mismatch")
                value=np.array(c,dtype=np.float64,copy=True)
                if self.shape is None:
                    self.shape=value.shape
                if value.shape!=self.shape or not np.isfinite(value).all():
                    raise ValueError("finite consistent field coefficient shapes required")
                value.flags.writeable=False
                packed[tuple(a)]=value
            self.coefficients.append(packed)
        if self.shape is None:
            raise ValueError("field must contain a coefficient")
        # Remove exact zeros only. This reduces the requested moment degree for
        # constant/zero fields without thresholding small physical coefficients.
        for poly in self.coefficients:
            for a in tuple(poly):
                if not np.any(poly[a]):
                    del poly[a]
            if not poly:
                zero=np.zeros(self.shape,dtype=np.float64)
                zero.flags.writeable=False
                poly[(0,)*d]=zero
        self.degree=max(sum(a) for p in self.coefficients for a in p)
        self.origins=np.array([v[0] for v in geometry.elements])

    @classmethod
    def constant(cls,geometry,values):
        if getattr(geometry,'device_resident',False):
            if not isinstance(values,wp.array) or not values.ndim:
                raise ValueError('device constant field requires typed Warp values')
            return cls(geometry,values.reshape((values.shape[0],1)+values.shape[1:]),degree=0)
        values=np.asarray(values)
        if len(values)!=len(geometry.elements):
            raise ValueError("one constant value per element required")
        return cls(geometry,[{(0,)*geometry.dimension:v} for v in values])

    @classmethod
    def basis(cls,geometry,degree=1,kind="lagrange"):
        if getattr(geometry,'device_resident',False):
            from ._device_fields import Basis
            return Basis(geometry,degree,kind).out
        if degree not in range(4) or kind not in ("lagrange","bernstein"):
            raise ValueError("simplex basis must be P0–P3 Lagrange or Bernstein")
        polynomials=[]
        for verts in geometry.elements:
            if len(verts)!= (3 if geometry.dimension==2 or geometry.measure=="surface" else 4):
                raise ValueError("FEM basis requires straight simplices")
            v=np.pad(verts,((0,0),(0,3-geometry.dimension))).tolist()
            origin=v[0]
            _,lag=expansion(v,origin,degree)
            if kind=="bernstein":
                _,linear=expansion(v,origin,1)
                lag=[]
                for b in _lattice(degree,len(v)) if degree else [(0,)*len(v)]:
                    p={(0,0,0):Fraction(factorial(degree))}
                    for i,bi in enumerate(b):
                        for _ in range(bi):
                            p=_poly_mul(p,linear[i])
                        p={a:c/factorial(bi) for a,c in p.items()}
                    lag.append(p)
            out={}
            for i,p in enumerate(lag):
                for a,c in p.items():
                    key=a[:geometry.dimension]
                    if geometry.dimension==2 and a[2]:
                        continue
                    if key not in out:
                        out[key]=np.zeros(len(lag))
                    out[key][i]+=float(c)
            polynomials.append(out)
        return cls(geometry,polynomials)

    @classmethod
    def from_controls(cls,geometry,controls,degree=1,kind="bernstein"):
        if getattr(geometry,'device_resident',False):
            from ._device_fields import Controls
            return Controls(geometry,controls,degree,kind).out
        basis=cls.basis(geometry,degree,kind)
        controls=np.asarray(controls,dtype=np.float64)
        if controls.ndim<2 or controls.shape[:2]!=(len(geometry.elements),basis.shape[0]):
            raise ValueError("controls must have shape [element,basis,...]")
        return cls(geometry,[{a:np.tensordot(c,controls[e],axes=(0,0)) for a,c in poly.items()} for e,poly in enumerate(basis.coefficients)])

    def product(self,other,action=None):
        if self.device_resident or getattr(other,'device_resident',False):
            from ._device_fields import Product
            return Product(self,other,action).out
        if action is None:action=np.multiply
        if other.geometry is not self.geometry:
            raise ValueError("field products require the same geometry snapshot and origin")
        out=[]
        for p,q in zip(self.coefficients,other.coefficients):
            r={}
            for a,c in p.items():
                for b,d in q.items():
                    key=tuple(i+j for i,j in zip(a,b))
                    Request(key)
                    value=action(c,d)
                    r[key]=r.get(key,0)+value
            out.append(r)
        return PolynomialField(self.geometry,out)

    def update_controls_device(self,controls):
        """Replace a control snapshot in place; derived products need rebuilding.

        Material/evaluator updates rebuild their complete retained dependency
        graph. This field-only operation changes just this control field.
        """
        from ._device_fields import Controls
        plan=getattr(self,'_device_plan',None)
        if not isinstance(plan,Controls):raise ValueError('requires a device field prepared from controls')
        plan.validate(controls);wp.copy(plan.controls,controls);plan.run()
        return self



class FieldPlan:
    def __init__(self,field,derivative=()):
        self.alphas=monomials(field.geometry.dimension,field.degree)
        self.requests=tuple(Request(a,derivative) for a in self.alphas)
        terms=[];factors=[];ids={a:i for i,a in enumerate(self.alphas)}
        for i,a in enumerate(self.alphas):
            for beta in product(*(range(t+1) for t in a)):
                terms.append([i,ids[beta]]+[x-y for x,y in zip(a,beta)]+[0]*(3-len(a)))
                factors.append(np.prod([comb(x,y) for x,y in zip(a,beta)]))
        self.terms=np.array(terms,dtype=np.int32);self.factors=np.array(factors,dtype=np.float64)
        self.components=int(np.prod(field.shape))
        self.coefficients=np.zeros((len(field.coefficients),len(self.alphas),self.components))
        for e,poly in enumerate(field.coefficients):
            for a,c in poly.items():self.coefficients[e,ids[a]]=np.ravel(c)
