"""Pure element-local polynomial fields and exact translation metadata."""
from fractions import Fraction
from itertools import product
from math import comb,factorial
import numpy as np
from ..mesh3d.fem import expansion,_lattice
from ..mesh3d.reference import _poly_mul
from .contract import Request,monomials

class PolynomialField:
    def __init__(self,geometry,coefficients):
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
        values=np.asarray(values)
        if len(values)!=len(geometry.elements):
            raise ValueError("one constant value per element required")
        return cls(geometry,[{(0,)*geometry.dimension:v} for v in values])

    @classmethod
    def basis(cls,geometry,degree=1,kind="lagrange"):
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
        basis=cls.basis(geometry,degree,kind)
        controls=np.asarray(controls,dtype=np.float64)
        if controls.ndim<2 or controls.shape[:2]!=(len(geometry.elements),basis.shape[0]):
            raise ValueError("controls must have shape [element,basis,...]")
        return cls(geometry,[{a:np.tensordot(c,controls[e],axes=(0,0)) for a,c in poly.items()} for e,poly in enumerate(basis.coefficients)])

    def product(self,other,action=np.multiply):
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
