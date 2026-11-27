"""Selected-type physical polynomial preparation; host work is exact metadata.

Reference-simplex coefficients and convolution/channel indices are static.
Geometry inverses, control transforms, products and validation execute in Warp.
Plans retain their inputs and scratch for allocation-free same-layout updates.
"""
from fractions import Fraction
from numbers import Integral
from functools import lru_cache
from math import comb, factorial, prod
from types import SimpleNamespace
import warp as wp
from ._static_array import static_array
from .contract import monomials
from .device_buffers import require_array
from .wp_func import functions
from ._device_geometry import coefficient_guard

wp.set_module_options({'enable_backward':False,'fuse_fp':False})


def lattice(n, size=3):
    if size == 1:return [(n,)]
    return [(i,)+b for i in range(n,-1,-1) for b in lattice(n-i,size-1)]


def _basis_polynomials(degree,kind):
    if not isinstance(degree,Integral) or not isinstance(kind,str) or degree not in range(4) or kind not in ('lagrange','bernstein'):
        raise ValueError('simplex basis must be P0–P3 Lagrange or Bernstein')
    lam=({(0,0):1,(1,0):-1,(0,1):-1},{(1,0):1},{(0,1):1})
    polys=[]
    for b in lattice(degree):
        p={(0,0):Fraction(factorial(degree) if kind=='bernstein' else 1)}
        for i,bi in enumerate(b):
            for k in range(bi):
                factor={a:Fraction(c if kind=='bernstein' else degree*c,k+1) for a,c in lam[i].items()}
                if kind=='lagrange':factor[(0,0)]=factor.get((0,0),0)-Fraction(k,k+1)
                out={}
                for a,c in p.items():
                    for z,v in factor.items():
                        key=(a[0]+z[0],a[1]+z[1]);out[key]=out.get(key,0)+c*v
                p=out
        polys.append({a:c for a,c in p.items() if c})
    return polys


@lru_cache(None)
def basis_schedule(degree, kind):
    """Exact reference basis followed by the symbolic linear substitution."""
    polys=_basis_polynomials(degree,kind)
    offsets=[0];powers=[];factors=[]
    for a,b in monomials(2,degree):
        for p in polys:
            for (i,j),c in p.items():
                # u = c1 + g1x*x + g1y*y, v = c2 + g2x*x + g2y*y.
                # Include constants at the shared element-centred origin.
                for k in range(min(i,a)+1):
                    l=a-k
                    for r in range(min(i-k,b)+1):
                        t=b-r
                        if 0<=l<=j and 0<=t<=j-l:
                            powers.append((k,r,l,t,i-k-r,j-l-t))
                            factors.append(c*comb(i,k)*comb(i-k,r)*comb(j,l)*comb(j-l,t))
            offsets.append(len(powers))
    return tuple(offsets),tuple(powers),tuple(factors)


@lru_cache(None)
def reference_basis_kernel(precision,degree,kind):
    """Compile homogeneous barycentric coefficients, with no geometry inverse.

    The implicit lambda0 exponent is degree-a-b. Ordinary 2D convolution
    therefore remains valid for the existing product kernel. Lagrange factors
    use p*lambda_i-k*(lambda0+lambda1+lambda2), not a Cartesian expansion.
    """
    real=getattr(wp,precision);polys=[]
    for node in lattice(degree):
        polynomial={(0,0,0):Fraction(factorial(degree) if kind=='bernstein' else 1)}
        for axis,count in enumerate(node):
            for k in range(count):
                result={}
                for alpha,c in polynomial.items():
                    for j in range(3):
                        factor=Fraction(int(j==axis) if kind=='bernstein' else degree*int(j==axis)-k,k+1)
                        beta=list(alpha);beta[j]+=1;beta=tuple(beta)
                        result[beta]=result.get(beta,Fraction(0))+c*factor
                polynomial=result
        polys.append({(a[1],a[2]):c for a,c in polynomial.items() if c})
    rows=tuple(tuple(float(p.get(a,Fraction(0))) for p in polys) for a in monomials(2,degree))
    @wp.kernel(module='unique',enable_backward=False)
    def basis(out:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e=wp.tid()
        for a in range(wp.static(len(rows))):
            for c in range(wp.static(len(rows[0]))):
                value=real(wp.static(rows[a][c]))
                if status[0]!=0:value=real(wp.nan)
                out[e,wp.static(a),wp.static(c)]=value
    return basis


@lru_cache(None)
def reference_pack_kernel(precision,low,high):
    """Degree-elevate homogeneous coefficients and normalize into Bernstein.

    Sparse exact integer compiler metadata; no material values or geometry
    participate. This writes the existing final pack directly, with no second
    element pack and no interaction-local conversion.
    """
    real=getattr(wp,precision);sources=monomials(2,low);targets=lattice(high)
    indices=[];multipliers=[];offsets=[0];normalizers=[]
    for alpha in targets:
        normalizers.append(factorial(high)//prod(factorial(i) for i in alpha))
        for j,(a,b) in enumerate(sources):
            beta=(low-a-b,a,b);delta=tuple(x-y for x,y in zip(alpha,beta))
            if min(delta)>=0:
                indices.append(j);multipliers.append(factorial(high-low)//prod(factorial(i) for i in delta))
        offsets.append(len(indices))
    def table(values):return wp.constant(wp.types.vector(length=len(values),dtype=int)(values))
    offsets=table(offsets);indices=table(indices);multipliers=table(multipliers);normalizers=table(normalizers)
    @wp.kernel(module='unique',enable_backward=False)
    def pack(source:wp.array3d(dtype=real),out:wp.array3d(dtype=real),offset:int):
        e,a,c=wp.tid();total=real(0);residual=real(0)
        for k in range(offsets[a],offsets[a+1]):
            value=real(multipliers[k])*source[e,indices[k],c];new=total+value
            if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
            else:residual=residual+((value-new)+total)
            total=new
        out[e,a,offset+c]=(total+residual)/real(normalizers[a])
    return pack


@lru_cache(None)
def kernels(precision):
    api=functions(precision);real=api.real
    grad=wp.types.vector(length=6,dtype=real);power=api.power

    @wp.kernel(module='unique',enable_backward=False)
    def gradients(v:wp.array3d(dtype=real),origins:wp.array(dtype=api.vec),out:wp.array(dtype=grad),status:wp.array(dtype=int),current:wp.array(dtype=wp.int64),saved:wp.array(dtype=wp.int64)):
        if current[0]==saved[0]:return
        e=wp.tid();g=grad(real(0.0))
        if status[0]==0:
            ux=v[e,1,0]-v[e,0,0];uy=v[e,1,1]-v[e,0,1]
            vx=v[e,2,0]-v[e,0,0];vy=v[e,2,1]-v[e,0,1]
            scale=wp.max(wp.max(wp.abs(ux),wp.abs(uy)),wp.max(wp.abs(vx),wp.abs(vy)))
            ux=ux/scale;uy=uy/scale;vx=vx/scale;vy=vy/scale
            det=ux*vy-uy*vx
            g[0]=(vy/det)/scale;g[1]=(-vx/det)/scale
            g[2]=(-uy/det)/scale;g[3]=(ux/det)/scale
            x=origins[e][0]-v[e,0,0];y=origins[e][1]-v[e,0,1]
            g[4]=g[0]*x+g[1]*y;g[5]=g[2]*x+g[3]*y
        out[e]=g

    @wp.kernel(module='unique',enable_backward=False)
    def basis(g:wp.array(dtype=grad),offsets:wp.array(dtype=int),powers:wp.array2d(dtype=int),
              factors:wp.array(dtype=real),out:wp.array3d(dtype=real),status:wp.array(dtype=int),current:wp.array(dtype=wp.int64),saved:wp.array(dtype=wp.int64)):
        if current[0]==saved[0]:return
        e,a,c=wp.tid();value=real(0.0);index=a*out.shape[2]+c
        if status[0]==0:
            for t in range(offsets[index],offsets[index+1]):
                term=factors[t]
                for j in range(6):term=term*power(g[e][j],powers[t,j])
                value=value+term
        else:value=real(wp.nan)
        out[e,a,c]=value

    @wp.kernel(module='unique',enable_backward=False)
    def join(source:wp.array(dtype=int),status:wp.array(dtype=int)):
        wp.atomic_max(status,0,source[0])

    @wp.kernel(module='unique',enable_backward=False)
    def controls(b:wp.array3d(dtype=real),v:wp.array3d(dtype=real),out:wp.array3d(dtype=real)):
        e,a,c=wp.tid();value=real(0.0);residual=real(0.0)
        for n in range(b.shape[2]):
            term=b[e,a,n]*v[e,n,c];new=value+term
            if wp.abs(value)>=wp.abs(term):residual=residual+((value-new)+term)
            else:residual=residual+((term-new)+value)
            value=new
        out[e,a,c]=value+residual

    @wp.kernel(module='unique',enable_backward=False)
    def binary(p:wp.array3d(dtype=real),q:wp.array3d(dtype=real),pairs:wp.array2d(dtype=int),
               offsets:wp.array(dtype=int),channels:wp.array2d(dtype=int),coffsets:wp.array(dtype=int),
               status:wp.array(dtype=int),out:wp.array3d(dtype=real)):
        e,a,c=wp.tid();value=real(0.0);residual=real(0.0)
        if status[0]!=0:
            out[e,a,c]=real(wp.nan)
            return
        for t in range(offsets[a],offsets[a+1]):
            for k in range(coffsets[c],coffsets[c+1]):
                term=p[e,pairs[t,0],channels[k,0]]*q[e,pairs[t,1],channels[k,1]];new=value+term
                if wp.abs(value)>=wp.abs(term):residual=residual+((value-new)+term)
                else:residual=residual+((term-new)+value)
                value=new
        out[e,a,c]=value+residual

    @wp.kernel(module='unique',enable_backward=False)
    def same_origin(a:wp.array(dtype=real),b:wp.array(dtype=real),status:wp.array(dtype=int)):
        if a[0]!=b[0] or a[1]!=b[1]:
            wp.atomic_max(status,0,4)

    @wp.kernel(module='unique',enable_backward=False)
    def pack(source:wp.array3d(dtype=real),out:wp.array3d(dtype=real),offset:int):
        e,a,c=wp.tid();out[e,a,offset+c]=source[e,a,c]

    @wp.kernel(module='unique',enable_backward=False)
    def position(out:wp.array3d(dtype=real)):
        e=wp.tid();out[e,1,0]=real(1.0);out[e,2,1]=real(1.0)

    @wp.kernel(module='unique',enable_backward=False)
    def reference_position(v:wp.array3d(dtype=real),origins:wp.array(dtype=api.vec),out:wp.array3d(dtype=real)):
        e=wp.tid()
        for i in range(2):
            for a in range(3):out[e,a,i]=v[e,a,i]-origins[e][i]

    @wp.func
    def psd2(a:real,b:real,c:real,d:real):
        valid=wp.isfinite(a) and wp.isfinite(b) and wp.isfinite(c) and wp.isfinite(d)
        valid=valid and wp.abs(b-c)<=real(1.e-12)+real(1.e-12)*wp.min(wp.abs(b),wp.abs(c))
        valid=valid and a>=real(0.0) and d>=real(0.0)
        if valid:
            # Compare bounded ratios, avoiding a*d and c*c overflow as well
            # as sqrt(a)*sqrt(d) rounding below an exactly semidefinite bound.
            # As in the old symmetric eigensolver, use the lower triangle.
            lo=wp.min(a,d);hi=wp.max(a,d);off=wp.abs(c)
            if off>lo:
                valid=lo>real(0.0) and off<=hi
                if valid:valid=off/hi<=lo/off
        return valid

    @wp.kernel(module='unique',enable_backward=False)
    def psd(v:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,n=wp.tid()
        if not psd2(v[e,n,0],v[e,n,1],v[e,n,2],v[e,n,3]):wp.atomic_max(status,0,4)

    return SimpleNamespace(grad=grad,gradients=gradients,basis=basis,join=join,controls=controls,
                           binary=binary,same_origin=same_origin,pack=pack,position=position,
                           reference_position=reference_position,psd=psd,psd2=psd2)


def field(geometry,degree,shape,*,reference=False,origin=None):
    from .field_plan import PolynomialField
    out=object.__new__(PolynomialField)
    out.geometry=geometry;out.degree=degree;out.shape=shape;out.device_resident=True
    discs=getattr(geometry,'is_discs',False)
    if discs and (degree>3 or reference):
        raise NotImplementedError('disc field products support physical degrees zero through three')
    real=geometry.radii.dtype if discs else geometry.elements.dtype
    local_origin=geometry.centers if discs else geometry.origins
    out.origins=local_origin if origin is None else wp.clone(origin,requires_grad=False)
    out.coordinates='barycentric' if reference else 'physical'
    count=geometry.element_count if origin is None else 1
    out.coefficients=wp.empty((count,len(monomials(2,degree)),prod(shape)),dtype=real,device=geometry.device)
    out.status=wp.empty_like(geometry.status)
    out.geometry_generation=wp.full(1,-1,dtype=wp.int64,device=geometry.device)
    return out


class Plan:
    def __init__(self,out,dependencies=()):
        self.out=out;self.dependencies=dependencies;self.geo=out.geometry;self.api=kernels(self.geo.precision)
        self.device=self.geo.device;out._device_plan=self

    def begin(self,*,update_generation=True):
        wp.copy(self.out.status,self.geo.status)
        if update_generation:wp.copy(self.out.geometry_generation,self.geo.generation)
        for dep in self.dependencies:
            wp.launch(self.api.join,1,inputs=[dep.status,self.out.status],device=self.device)
            from ._device_lifetime import validate
            wp.launch(validate,1,inputs=[self.geo.generation,dep.geometry_generation,dep.status,self.out.status],device=self.device)

    def finish(self):
        if self.out.coefficients.size:
            wp.launch(coefficient_guard(self.geo.precision),self.out.coefficients.shape,
                      inputs=[self.out.coefficients,self.out.status],device=self.device)


class Basis(Plan):
    def __init__(self,geometry,degree,kind,*,reference=False):
        if geometry.dimension!=2:raise NotImplementedError('physical field preparation currently implements 2D triangle areas only')
        offsets,powers,factors=basis_schedule(degree,kind)
        super().__init__(field(geometry,degree,(len(lattice(degree)),),reference=reference))
        self.reference=reference
        if reference:
            self.reference_kernel=reference_basis_kernel(geometry.precision,degree,kind)
            self.run();return
        self.offsets=static_array(offsets,dtype=int,device=self.device)
        self.powers=static_array(powers,dtype=int,device=self.device).reshape((len(powers),6))
        self.factors=static_array([float(c) for c in factors],dtype=geometry.elements.dtype,device=self.device)
        self.gradients=wp.empty(geometry.element_count,dtype=self.api.grad,device=self.device)
        self.run()

    def run(self):
        if self.reference:
            self.begin()
            if self.geo.element_count:wp.launch(self.reference_kernel,self.geo.element_count,inputs=[self.out.coefficients,self.out.status],device=self.device)
            self.finish();return
        self.begin(update_generation=False)
        if self.geo.element_count:
            wp.launch(self.api.gradients,self.geo.element_count,inputs=[self.geo.elements,self.geo.origins,self.gradients,self.out.status,self.geo.generation,self.out.geometry_generation],device=self.device)
            wp.launch(self.api.basis,self.out.coefficients.shape,inputs=[self.gradients,self.offsets,self.powers,self.factors,self.out.coefficients,self.out.status,self.geo.generation,self.out.geometry_generation],device=self.device)
        self.finish()
        wp.copy(self.out.geometry_generation,self.geo.generation)


class Controls(Plan):
    def __init__(self,geometry,controls,degree,kind,*,reference=False):
        if geometry.dimension!=2:raise NotImplementedError('physical field preparation currently implements 2D triangle areas only')
        basis_schedule(degree,kind) # Validate static arguments before allocation.
        if not isinstance(controls,wp.array) or controls.ndim<2 or controls.shape[:2]!=(geometry.element_count,len(lattice(degree))):
            raise ValueError('controls require (elements, simplex_basis_count, components...) layout')
        require_array(controls,controls.shape,geometry.elements.dtype,geometry.device,'controls')
        self.controls=wp.clone(controls,requires_grad=False)
        self.basis=Basis(geometry,degree,kind,reference=reference).out
        super().__init__(field(geometry,degree,controls.shape[2:],reference=reference),(self.basis,))
        self.packed=self.controls.reshape((geometry.element_count,controls.shape[1],prod(controls.shape[2:])))
        self.psd=False;self.run()

    def validate(self,controls):
        require_array(controls,self.controls.shape,self.geo.elements.dtype,self.device,'controls')

    def run(self):
        self.basis._device_plan.run()
        self.begin()
        if self.out.coefficients.size:
            wp.launch(self.api.controls,self.out.coefficients.shape,inputs=[self.basis.coefficients,self.packed,self.out.coefficients],device=self.device)
        if self.psd and self.controls.shape[0]:
            wp.launch(self.api.psd,self.controls.shape[:2],inputs=[self.packed,self.out.status],device=self.device)
        self.finish()


def channel_schedule(p,q,action):
    if action in (None,'multiply'):
        shape=[];left=(1,)*(max(len(p),len(q))-len(p))+p;right=(1,)*(max(len(p),len(q))-len(q))+q
        for a,b in zip(left,right):
            if a!=b and a!=1 and b!=1:raise ValueError('incompatible componentwise product shapes')
            shape.append(max(a,b))
        shape=tuple(shape);pairs=[];offsets=[0]
        from itertools import product
        for index in product(*(range(n) for n in shape)):
            x=y=0
            for j,a,b in zip(index,left,right):x=x*a+(j if a!=1 else 0);y=y*b+(j if b!=1 else 0)
            pairs.append((x,y));offsets.append(len(pairs))
    elif action=='outer':
        shape=p+q;pairs=[(i,j) for i in range(prod(p)) for j in range(prod(q))];offsets=list(range(len(pairs)+1))
    elif action=='matmul' and len(p)==2 and q==(p[1],):
        shape=(p[0],);pairs=[(i*p[1]+j,j) for i in range(p[0]) for j in range(p[1])];offsets=[i*p[1] for i in range(p[0]+1)]
    elif action=='dot' and len(p)==1 and p==q:
        shape=();pairs=[(i,i) for i in range(p[0])];offsets=[0,p[0]]
    else:raise ValueError('device products require multiply, outer, matrix-vector matmul or vector dot')
    return shape,pairs,offsets


class Product(Plan):
    def __init__(self,p,q,action):
        if p.geometry is not q.geometry or not p.device_resident or not q.device_resident:
            raise ValueError('device products require the same device geometry snapshot and origin')
        coordinates=getattr(p,'coordinates','physical');reference=coordinates=='barycentric'
        if coordinates=='bernstein' or coordinates!=getattr(q,'coordinates','physical'):
            raise ValueError('polynomial products require the same coordinate frame')
        degree=p.degree+q.degree;alphas=monomials(2,degree)
        polygon = getattr(p.geometry,'boundary_edges',False)
        shape,channels,coffsets=channel_schedule(p.shape,q.shape,action)
        pairs=[];offsets=[0]
        for alpha in alphas:
            for i,a in enumerate(monomials(2,p.degree)):
                for j,b in enumerate(monomials(2,q.degree)):
                    if (a[0]+b[0],a[1]+b[1])==alpha:pairs.append((i,j))
            offsets.append(len(pairs))
        super().__init__(field(p.geometry,degree,shape,reference=reference,
                               origin=p.origins if polygon else None),(p,q))
        self.p=p;self.q=q
        self.pairs=static_array(pairs,dtype=int,device=self.device).reshape((len(pairs),2))
        self.offsets=static_array(offsets,dtype=int,device=self.device)
        self.channels=static_array(channels,dtype=int,device=self.device).reshape((len(channels),2))
        self.coffsets=static_array(coffsets,dtype=int,device=self.device);self.run()

    def run(self):
        self.begin()
        if getattr(self.geo,'boundary_edges',False):
            wp.launch(self.api.same_origin,1,inputs=[self.p.origins,self.q.origins,self.out.status],device=self.device)
        if self.out.coefficients.size:
            wp.launch(self.api.binary,self.out.coefficients.shape,inputs=[self.p.coefficients,self.q.coefficients,self.pairs,
                self.offsets,self.channels,self.coffsets,self.out.status,self.out.coefficients],device=self.device)
        self.finish()


class Pack(Plan):
    def __init__(self,fields):
        geometry=fields[0].geometry
        if any(f.geometry is not geometry or not f.device_resident for f in fields):raise ValueError('pack requires same device geometry')
        coordinates=getattr(fields[0],'coordinates','physical');reference=coordinates=='barycentric'
        if coordinates=='bernstein' or any(getattr(f,'coordinates','physical')!=coordinates for f in fields):raise ValueError('pack requires the same coordinate frame')
        self.offsets=[0]
        for f in fields:self.offsets.append(self.offsets[-1]+prod(f.shape))
        self.offsets=tuple(self.offsets);self.fields=fields
        super().__init__(field(geometry,max(f.degree for f in fields),(self.offsets[-1],),reference=reference),fields)
        self.reference=reference
        if reference:
            self.out.coordinates='bernstein'
            self.pack_kernels=tuple(reference_pack_kernel(geometry.precision,f.degree,self.out.degree) for f in fields)
        self.run()

    def run(self):
        self.begin();self.out.coefficients.zero_()
        for i,(f,offset) in enumerate(zip(self.fields,self.offsets)):
            if f.coefficients.size:
                kernel=self.pack_kernels[i] if self.reference else self.api.pack
                shape=(f.coefficients.shape[0],self.out.coefficients.shape[1],f.coefficients.shape[2]) if self.reference else f.coefficients.shape
                wp.launch(kernel,shape,inputs=[f.coefficients,self.out.coefficients,offset],device=self.device)
        self.finish()


class ReferencePosition(Plan):
    def __init__(self,geometry):
        super().__init__(field(geometry,1,(2,),reference=True));self.run()

    def run(self):
        self.begin()
        if self.geo.element_count:
            wp.launch(self.api.reference_position,self.geo.element_count,inputs=[self.geo.elements,self.geo.origins,self.out.coefficients],device=self.device)
        self.finish()


def position(geometry,*,reference=False):
    if reference:return ReferencePosition(geometry).out
    out=field(geometry,1,(2,));out.coefficients.zero_();out.status=geometry.status
    out.geometry_generation=geometry.generation  # Exact relative-coordinate identity, independent of deformation.
    if geometry.element_count:wp.launch(kernels(geometry.precision).position,geometry.element_count,inputs=[out.coefficients],device=geometry.device)
    return out
