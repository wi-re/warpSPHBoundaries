"""Unchanged pure spherical-shell expressions and host plans."""
import numpy as np
from .quadrature_plan import gauss_rule
from .radial_plan import factored_profiles
from ..curvbound.kernels import KERNELS as SHAPES

COMMON = r'''
using T=SCALAR;
#define FB_LOAD(...) (*wp::address(__VA_ARGS__))
auto power=[](T x,int n) {T v=1;for(int k=0;k<(n<0?-n:n);++k)v=v*x;return n<0?T(1)/v:v;};
'''

PLANE_CUTS = r'''
T cuts[5];int pieces=0;cuts[0]=0;
T candidates[3]={lo<T(0)?-lo:lo,hi<T(0)?-hi:hi,plan.cubic?T(.5):T(1)};
for(int i=0;i<3;++i)for(int j=i+1;j<3;++j)if(candidates[j]<candidates[i]) {
    T temp=candidates[i];candidates[i]=candidates[j];candidates[j]=temp;
}
for(int i=0;i<3;++i)if(candidates[i]>cuts[pieces] && candidates[i]<T(1))cuts[++pieces]=candidates[i];
cuts[++pieces]=T(1);
int nr=plan.radial.shape[0],nt=plan.polar.shape[0],np=plan.azimuth.shape[0];
int size=nr*nt*np,count=pieces*size;
if(lo>=T(1)||hi<=T(-1)||lo>=hi)count=0;
'''

SPHERE_CUTS = r'''
T cuts[5];int pieces=0;cuts[0]=0;
// lo is signed outward distance/h, hi is radius/h. No sphere mesh is used.
T candidates[3]={wp::abs(lo),T(2)*hi+lo,plan.cubic?T(.5):T(1)};
for(int i=0;i<3;++i)for(int j=i+1;j<3;++j)if(candidates[j]<candidates[i]) {
    T temp=candidates[i];candidates[i]=candidates[j];candidates[j]=temp;
}
for(int i=0;i<3;++i)if(candidates[i]>cuts[pieces] && candidates[i]<T(1))cuts[++pieces]=candidates[i];
cuts[++pieces]=T(1);
int nr=plan.radial.shape[0],nt=plan.polar.shape[0],np=plan.azimuth.shape[0];
int size=nr*nt*np,count=pieces*size;
if(lo>=T(1))count=0;
'''

PLANE_BOUNDS = r'''
T lower=lo/r,upper=hi/r;
if(lower<T(-1))lower=T(-1);if(upper>T(1))upper=T(1);
'''

SPHERE_BOUNDS = r'''
T lower=T(-1),upper=T(1),centre=hi+lo;
if(centre==T(0)) {if(r>hi)upper=T(-1);}
else {
    // 1-(r+d)(R+c+r)/(2cr), avoiding R^2-c^2 and r^2 cancellation.
    upper=T(1)-((r+lo)/r)*((hi/centre+T(1)+r/centre)/T(2));
    if(upper>T(1))upper=T(1);if(upper<T(-1))upper=T(-1);
}
'''

BUILD = r'''
GEOMETRY_CUTS
int base=row*plan.capacity;
if(index==0)wp::array_store(facets,base,2,decltype(normal)(T(count),T(0),T(0)));
if(index>=count)return;
int piece=index/size,ir=(index/nt/np)%nr,it=(index/np)%nt,ip=index%np;
auto rw=FB_LOAD(plan.radial,ir),tw=FB_LOAD(plan.polar,it),angle=FB_LOAD(plan.azimuth,ip);
T a=cuts[piece],b=cuts[piece+1],half=(b-a)/T(2),r=FMA(half,rw[0],a+half);
GEOMETRY_BOUNDS
if(lower>=upper) {
    wp::array_store(facets,base+index,0,decltype(normal)(T(0)));
    wp::array_store(facets,base+index,1,decltype(normal)(T(0)));return;
}
T thalf=(upper-lower)/T(2),t=FMA(thalf,tw[0],lower+thalf);
T rho=SQRT((T(1)-t)*(T(1)+t));
auto n=normal/wp::length(normal),axis=decltype(normal)(T(1),T(0),T(0));
if(wp::abs(n[1])<=wp::abs(n[0]) && wp::abs(n[1])<=wp::abs(n[2]))axis=decltype(normal)(T(0),T(1),T(0));
else if(wp::abs(n[2])<=wp::abs(n[0]))axis=decltype(normal)(T(0),T(0),T(1));
auto u=wp::normalize(wp::cross(axis,n)),v=wp::cross(n,u);
auto point=(n*t+(u*angle[0]+v*angle[1])*rho)*r;
T values[3]={T(0),T(0),T(0)};
for(int k=0;k<plan.terms.shape[0];++k) {
    auto c=FB_LOAD(plan.coefficients,k);
    if(r<c[0]||r>=c[1])continue;
    int profile=FB_LOAD(plan.terms,k,0),radial=FB_LOAD(plan.terms,k,1),shifted=FB_LOAD(plan.terms,k,2);
    int out=profile,exponent=radial+2;
    if(profile==2)exponent=radial+1;
    if(profile==3){out=1;exponent=radial+1;}
    if(profile==4){out=2;exponent=radial-1;}
    values[out]+=c[2]*power(r,exponent)*power(c[1]-r,shifted);
}
T weight=half*rw[1]*thalf*tw[1]*T(6.283185307179586476925286766559)/T(np);
wp::array_store(facets,base+index,0,point);
wp::array_store(facets,base+index,1,decltype(normal)(values[0]*weight,values[1]*weight,values[2]*weight));
#undef FB_LOAD
'''

INTEGRATE = r'''
int base=row*plan.capacity,count=wp::cast_int(FB_LOAD(facets,base,2)[0]);
int ax=FB_LOAD(plan.requests,column,0),ay=FB_LOAD(plan.requests,column,1),az=FB_LOAD(plan.requests,column,2);
int order=FB_LOAD(plan.requests,column,3),i=FB_LOAD(plan.requests,column,4),j=FB_LOAD(plan.requests,column,5);
T sum=0,residual=0;
for(int k=0;k<count;++k) {
    auto point=FB_LOAD(facets,base+k,0),weights=FB_LOAD(facets,base+k,1);
    T value=weights[0];
    if(order==1)value=-point[i]*weights[1];
    if(order==2)value=point[i]*point[j]*weights[2]+(i==j?weights[1]:T(0));
    T term=power(point[0],ax)*power(point[1],ay)*power(point[2],az)*value;
    T next=sum+term;
    residual+=(wp::abs(sum)>=wp::abs(term))?((sum-next)+term):((term-next)+sum);
    sum=next;
}
return sum+residual;
#undef FB_LOAD
'''

def sphere_prepare(self,distances,normals,supports,*,radii,batch_type,readback,batch_budget):
    d=np.atleast_1d(np.asarray(distances,dtype=float))
    if d.ndim!=1:raise ValueError('distances must be scalar or vector')
    count=len(d)
    try:
        n=np.broadcast_to(np.asarray(normals,dtype=float),(count,3)).copy()
        h=np.broadcast_to(np.asarray(supports,dtype=float),(count,)).copy()
        r=np.broadcast_to(np.asarray(radii,dtype=float),(count,)).copy()
    except ValueError as error:raise ValueError('incompatible sphere batch shapes') from error
    if not all(np.isfinite(a).all() for a in (d,n,h,r)) or np.any(h<=0) or np.any(r<=0) or np.any(d < -r):
        raise ValueError('finite sphere inputs, positive support/radius and distance >= -radius required')
    if not np.allclose(np.linalg.norm(n,axis=1),1,rtol=0,atol=1e-12):
        raise ValueError('normals must be unit vectors')
    dtype=np.float32 if self.precision=='float32' else np.float64
    with np.errstate(over='ignore',under='ignore',invalid='ignore',divide='ignore'):
        dd=np.asarray(d.astype(np.longdouble)/h.astype(np.longdouble),dtype=dtype)
        rr=np.asarray(r.astype(np.longdouble)/h.astype(np.longdouble),dtype=dtype)
        hh=h.astype(dtype)
        factors=np.array([hh**req.scale for req in self.requests])
        intermediate=np.array([hh**abs(req.scale) for req in self.requests])
        valid=(all(np.isfinite(a).all() for a in (dd,rr,hh,factors,intermediate)) and
               np.all(rr>0) and np.all(hh>0) and np.all(factors!=0) and np.all(intermediate!=0) and
               np.isfinite(rr+rr+abs(dd)).all())
    if not valid:raise ValueError('sphere geometry/support scaling exceeds finite precision storage')
    budget=1e-5 if self.precision=='float32' else 1e-14
    order=self.nodes;promotions=0
    while True:
        comparison=min(64,order+8)
        owner=self._at_order(order);other=self._at_order(comparison)
        size=np.dtype(dtype).itemsize
        estimate=lambda e:count*size*(9*e.api.face_count+3*len(self.requests)+6)
        if max(estimate(owner),estimate(other))>batch_budget:
            raise ValueError('sphere shell rule storage exceeds 1 GiB batch budget; split queries')
        b=batch_type(owner,dd,rr,n,h)
        if not count or not self.requests:
            b.quadrature=dict(requested_nodes=self.nodes,nodes=order,comparison_nodes=None,
                worst_mixed_difference=0.,budget=budget,promotions=0,samples=0)
            return b
        if comparison==order:raise ValueError('sphere shell needs a higher comparison order below 64')
        reference=batch_type(other,dd,rr,n,h)
        b.launch();reference.launch()
        x=readback(b.work);y=readback(reference.work)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('sphere shell produced nonfinite normalized values')
        if not np.isfinite(readback(b.values)).all():
            raise ValueError('sphere shell physical output exceeds finite precision storage')
        error=float(np.max(abs(x-y)/(1+abs(y))))
        del reference,x,y
        if error<=budget:
            b.quadrature=dict(requested_nodes=self.nodes,nodes=order,comparison_nodes=comparison,
                worst_mixed_difference=error,budget=budget,promotions=promotions,
                samples=count*owner.api.face_count,geometry_precision=self.precision,
                control='two-order normalized moment comparison; not a certified error bound')
            return b
        del b
        order=comparison;promotions+=1

def planar_inputs(self,distances,normals,supports,*,half_widths=None):
    d=np.atleast_1d(np.asarray(distances,dtype=float))
    if d.ndim!=1:raise ValueError("distances must be a scalar or vector")
    count=len(d)
    try:
        n=np.broadcast_to(np.asarray(normals,dtype=float),(count,self.dimension)).copy()
        h=np.broadcast_to(np.asarray(supports,dtype=float),(count,)).copy()
        a=np.zeros(count) if half_widths is None else np.broadcast_to(np.asarray(half_widths,dtype=float),(count,)).copy()
    except ValueError as exc:raise ValueError("incompatible planar batch shapes") from exc
    if not all(np.isfinite(x).all() for x in (d,n,h,a)) or np.any(h<=0):
        raise ValueError("finite planar inputs and positive support required")
    if not np.allclose(np.linalg.norm(n,axis=1),1.,rtol=0.,atol=1e-12):
        raise ValueError("normals must be unit vectors")
    with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
        if self.kind=="strip":
            if half_widths is None or np.any(a<=0):raise ValueError("strip requires positive half widths")
            minimum=1e-2 if self.precision.startswith("float32") else 1e-4
            if np.any(a/h<minimum):raise ValueError("thin strip outside the tested conditioning domain")
            # Extended host arithmetic avoids inf-inf for finite extreme
            # inputs before clipping back to a small representable region.
            dd,aa,hh=d.astype(np.longdouble),a.astype(np.longdouble),h.astype(np.longdouble)
            lower=np.asarray(np.clip((-dd-aa)/hh,-2,2),dtype=float)
            upper=np.asarray(np.clip((-dd+aa)/hh,-2,2),dtype=float)
        else:
            if half_widths is not None:raise ValueError("plane does not accept half widths")
            lower=np.full(count,-2.)
            upper=np.clip(-d/h,-2,2)
        dtype=np.float32 if self.precision.startswith("float32") else np.float64
        hh=h.astype(dtype)
        factors=np.array([hh**r.scale for r in self.requests])
        intermediate=np.array([hh**abs(r.scale) for r in self.requests])
        valid=(np.isfinite(hh).all() and np.all(hh>0) and np.isfinite(lower).all()
               and np.isfinite(upper).all() and np.isfinite(factors).all() and np.all(factors!=0)
               and np.isfinite(intermediate).all() and np.all(intermediate!=0))
    if not valid:raise ValueError("planar bounds/support scaling exceed finite precision storage")
    return lower,upper,n,h

def shell_arrays(requests,kernel,nodes):
    degree=max((sum(r.alpha)+len(r.derivative) for r in requests),default=0)
    nphi,nt=degree+1,(degree+2)//2
    metadata=np.array([[*r.alpha,len(r.derivative),*(list(r.derivative)+[0,0])[:2]] for r in requests],np.int32).reshape(-1,6)
    ratio=SHAPES[kernel].c3_pi/SHAPES[kernel].c2_pi;terms=factored_profiles(kernel)
    phi=np.arange(nphi,dtype=np.longdouble)*(2*np.longdouble('3.141592653589793238462643383279502884')/nphi)
    arrays=(metadata,np.array([[p,r,s] for p,r,s,lo,hi,c in terms],np.int32),
        np.array([[float(lo),float(hi),float(c*ratio)/np.pi] for p,r,s,lo,hi,c in terms]),
        gauss_rule(nodes),gauss_rule(nt),np.asarray(np.stack([np.cos(phi),np.sin(phi)],axis=-1),dtype=float))
    return arrays,4*nodes*nt*nphi
