"""Explicit conditioned polygon boundary quadrature, ordinary fp32/fp64.

Euler's radial flux uses cumulative profiles combined in exact arithmetic
before rounding. Angle integration retains the complete exterior flux. This
is numerical integration of straight polygon geometry, not an analytic port
or a hidden precision fallback. All requested moments/derivatives are retained.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from types import SimpleNamespace
import numpy as np
import warp as wp
from ..edge.kernels import KERNELS
from ..edge.np2d import cheb_coeffs
from .contract import Request
from .conditioned_plan import ConditionedData,ELEMENT

wp.set_module_options({"enable_backward":False,"fuse_fp":False})


class ConditionedPlan(ConditionedData):
    def upload(self,plan,api,device,nodes):
        width=max((len(c) for p in self.coefficients for c in p),default=1)
        coeff=np.zeros((len(self.profiles),len(self.bounds),width));lengths=np.zeros(coeff.shape[:2],np.int32)
        for i,ps in enumerate(self.coefficients):
            for j,c in enumerate(ps):coeff[i,j,:len(c)]=c;lengths[i,j]=len(c)
        kw=dict(device=device)
        plan.requests=wp.array(np.array(self.metadata,np.int32).reshape(-1,8),dtype=int,**kw)
        plan.coefficients=wp.array(coeff,dtype=api.real,**kw);plan.lengths=wp.array(lengths,dtype=int,**kw)
        plan.bounds=wp.array(self.bounds,dtype=api.real,**kw)
        plan.constants=wp.array(self.constants,dtype=api.real,**kw)
        points,weights=np.polynomial.legendre.leggauss(nodes)
        plan.nodes=wp.array(points,dtype=api.real,**kw);plan.weights=wp.array(weights,dtype=api.real,**kw)



@lru_cache(None)
def functions(precision="float32",nodes=16):
    if precision not in ('float32','float64'):raise ValueError("conditioned quadrature supports ordinary fp32/fp64 only")
    if not isinstance(nodes,int) or not 8<=nodes<=64:raise ValueError("quadrature nodes must be an integer in [8,64]")
    real=wp.float32 if precision=='float32' else wp.float64
    vec=wp.types.vector(length=3,dtype=real)
    @wp.struct
    class Plan:
        f:wp.array2d(dtype=int)
        dep:wp.array2d(dtype=int)
        fr:wp.array(dtype=real)
        b:wp.array2d(dtype=int)
        br:wp.array(dtype=real)
        v:wp.array2d(dtype=int)
        vr:wp.array(dtype=real)
        term_kind:wp.array(dtype=int)
        term_index:wp.array(dtype=int)
        term_value:wp.array(dtype=real)
        offsets:wp.array(dtype=int)
        dimension:int
        surface:int
        compact:int
        requests:wp.array2d(dtype=int)
        coefficients:wp.array3d(dtype=real)
        lengths:wp.array2d(dtype=int)
        bounds:wp.array2d(dtype=real)
        constants:wp.array(dtype=real)
        nodes:wp.array(dtype=real)
        weights:wp.array(dtype=real)

    scalar='float' if precision=='float32' else 'double';suffix='f' if precision=='float32' else ''
    epsilon='1.1920928955078125e-7' if precision=='float32' else '2.220446049250313e-16'
    code=ELEMENT.replace('SCALAR',scalar).replace('SQRT','sqrt'+suffix).replace('ATAN2','atan2'+suffix).replace('FMA','fma'+suffix).replace('EPSILON',epsilon)
    @wp.func_native(code)
    def element(query:vec,h:real,facets:wp.array2d(dtype=vec),first:int,last:int,plan:Plan,
                work:wp.array2d(dtype=real),row:int): ...
    @wp.func
    def output(plan:Plan,work:wp.array2d(dtype=real),row:int,column:int):
        return work[row,column]+work[row,plan.requests.shape[0]+column]
    @wp.func
    def power(x:real,n:int):
        result=real(1.)
        for k in range(wp.abs(n)):result=result*x
        if n<0:result=real(1.)/result
        return result
    @wp.kernel
    def batch(queries:wp.array(dtype=vec),supports:wp.array(dtype=real),facets:wp.array2d(dtype=vec),
              starts:wp.array(dtype=int),pq:wp.array(dtype=int),pe:wp.array(dtype=int),shifts:wp.array(dtype=vec),
              plan:Plan,scales:wp.array(dtype=int),work:wp.array2d(dtype=real),out:wp.array2d(dtype=real)):
        row=wp.tid();qi=pq[row];ei=pe[row]
        element(queries[row],supports[qi],facets,starts[ei],starts[ei+1],plan,work,row)
        for col in range(out.shape[1]):out[row,col]=output(plan,work,row,col)*power(supports[qi],scales[col])
    return SimpleNamespace(real=real,vec=vec,Plan=Plan,element=element,output=output,power=power,batch=batch,
        work_dtype=real,coefficient_dtype=real,field_dtype=real,output_cache=True,cache_columns=2,local_geometry=True)
