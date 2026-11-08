"""Exact weighted-disk geometry/rule policy and pure device expressions."""
import numpy as np
from .quadrature_plan import gauss_rule
MAX_RADIAL_PANELS=128

def radial_rule(distance,radius,kernel,nodes,grade_floor):
    """Normalized fp64 r/dr/angle nodes; the actual distance is never snapped."""
    if distance>=1:return np.empty((0,3))
    centre=radius+distance;end=min(1.,2*radius+distance)
    cuts={0.,1.,abs(distance),end}
    if kernel=='cubic':cuts.add(.5)
    if distance!=0:
        cut=max(abs(distance),grade_floor)
        while cut<end:
            cuts.add(cut);cut*=2
    cuts=sorted(c for c in cuts if 0<=c<=1)
    if len(cuts)-1>MAX_RADIAL_PANELS:raise ValueError('weighted disk radial panel budget exceeded')
    rule=gauss_rule(nodes);x,w=rule[:,0],rule[:,1];rows=[]
    for left,right in zip(cuts,cuts[1:]):
        if right<=left or left>=end:continue
        half=(right-left)/2
        if right<=-distance:
            r=left+half*(1+x);weight=half*w;angle=np.full_like(r,np.pi)
        elif centre and left>=abs(distance):
            # r²=d²+4*centre*radius*sin(phi/2)² removes cap endpoint roots.
            def phi(r):
                z=((r-abs(distance))/(2*radius))*((r+abs(distance))/(2*centre))
                return 2*np.arcsin(np.sqrt(np.clip(z,0,1)))
            a,b=phi(left),phi(right)
            p=a+(b-a)*(1+x)/2;sh=np.sin(p/2);sp=np.sin(p)
            r=np.hypot(distance,2*np.sqrt(centre)*np.sqrt(radius)*sh)
            weight=(b-a)/2*w*(centre*radius/r)*sp
            angle=np.arctan2(radius*sp,distance+2*radius*sh*sh)
        else:continue
        rows.append(np.stack([r,weight,angle],axis=-1))
    return np.concatenate(rows) if rows else np.empty((0,3))

COMMON=r'''
using T=SCALAR;
#define FB_LOAD(...) (*wp::address(__VA_ARGS__))
auto power=[](T x,int n){T v=1;for(int k=0;k<(n<0?-n:n);++k)v*=x;return n<0?T(1)/v:v;};
'''

SAMPLE=r'''
auto rw=FB_LOAD(rules.radial,radial);
auto aw=FB_LOAD(plan.angular,angular);
int row=FB_LOAD(rules.query,radial),index=radial*plan.angular.shape[0]+angular;
auto normal=FB_LOAD(rules.normals,row);
T r=rw[0],theta=rw[2]*aw[0];FB_TRIG
auto tangent=decltype(normal)(-normal[1],normal[0],T(0));
auto point=normal*(-r*c)+tangent*(r*s);
T values[3]={T(0),T(0),T(0)};
for(int k=0;k<plan.terms.shape[0];++k){
    auto coefficient=FB_LOAD(plan.coefficients,k);
    if(r<coefficient[0]||r>=coefficient[1])continue;
    int profile=FB_LOAD(plan.terms,k,0),radial_power=FB_LOAD(plan.terms,k,1),shifted=FB_LOAD(plan.terms,k,2);
    int out=profile,exponent=radial_power+1;
    if(profile==2)exponent=radial_power;
    if(profile==3){out=1;exponent=radial_power;}
    if(profile==4){out=2;exponent=radial_power-2;}
    values[out]+=coefficient[2]*power(r,exponent)*power(coefficient[1]-r,shifted);
}
T weight=rw[1]*rw[2]*aw[1];
wp::array_store(scratch,index,0,point);
wp::array_store(scratch,index,1,decltype(normal)(values[0]*weight,values[1]*weight,values[2]*weight));
#undef FB_LOAD
'''

# The prepared angle is in [-pi,pi]. Range reduction to [-pi/2,pi/2]
# and degree-13/14 Taylor polynomials avoid libdevice's unused large-angle
# double-precision fallback. Remainders there are below 7e-10 / 7e-11;
# floating-point range reduction/evaluation are validated independently.
BOUNDED_TRIG=r'''
auto bounded_trig=[](T x,T& sine,T& cosine){
    T sign=T(1);
    if(x>T(1.57079632679489661923)){x=T(3.14159265358979323846)-x;sign=T(-1);}
    else if(x<T(-1.57079632679489661923)){x=T(-3.14159265358979323846)-x;sign=T(-1);}
    T z=x*x;
    T s=T(1.60590438368216145994e-10);
    s=fmaf(s,z,T(-2.50521083854417187751e-8));
    s=fmaf(s,z,T(2.75573192239858906526e-6));
    s=fmaf(s,z,T(-1.98412698412698412698e-4));
    s=fmaf(s,z,T(8.33333333333333333333e-3));
    s=fmaf(s,z,T(-1.66666666666666666667e-1));
    sine=x*fmaf(s,z,T(1));
    T c=T(-1.14707455977297247139e-11);
    c=fmaf(c,z,T(2.08767569878680989792e-9));
    c=fmaf(c,z,T(-2.75573192239858906526e-7));
    c=fmaf(c,z,T(2.48015873015873015873e-5));
    c=fmaf(c,z,T(-1.38888888888888888889e-3));
    c=fmaf(c,z,T(4.16666666666666666667e-2));
    c=fmaf(c,z,T(-5.00000000000000000000e-1));
    cosine=sign*fmaf(c,z,T(1));
};
'''

INTEGRATE=r'''
int start=FB_LOAD(rules.offsets,row)*plan.angular.shape[0],stop=FB_LOAD(rules.offsets,row+1)*plan.angular.shape[0];
int ax=FB_LOAD(plan.requests,column,0),ay=FB_LOAD(plan.requests,column,1);
int order=FB_LOAD(plan.requests,column,2),i=FB_LOAD(plan.requests,column,3),j=FB_LOAD(plan.requests,column,4);
T sum=0,residual=0;
for(int k=start;k<stop;++k){
    auto point=FB_LOAD(scratch,k,0),weights=FB_LOAD(scratch,k,1);
    T value=weights[0];
    if(order==1)value=-point[i]*weights[1];
    if(order==2)value=point[i]*point[j]*weights[2]+(i==j?weights[1]:T(0));
    T term=power(point[0],ax)*power(point[1],ay)*value,next=sum+term;
    residual+=(wp::abs(sum)>=wp::abs(term))?((sum-next)+term):((term-next)+sum);sum=next;
}
return sum+residual;
#undef FB_LOAD
'''

def prepare(self,distances,normals,supports,*,radii,batch_type,readback):
    d=np.atleast_1d(np.asarray(distances,dtype=float))
    if d.ndim!=1:raise ValueError('distances must be scalar or vector')
    count=len(d)
    try:
        n=np.broadcast_to(np.asarray(normals,dtype=float),(count,2)).copy()
        h=np.broadcast_to(np.asarray(supports,dtype=float),(count,)).copy()
        r=np.broadcast_to(np.asarray(radii,dtype=float),(count,)).copy()
    except ValueError as error:raise ValueError('incompatible weighted disk batch shapes') from error
    if not all(np.isfinite(a).all() for a in (d,n,h,r)) or np.any(h<=0) or np.any(r<=0) or np.any(d < -r):
        raise ValueError('finite disk inputs, positive support/radius and distance >= -radius required')
    if not np.allclose(np.linalg.norm(n,axis=1),1,rtol=0,atol=1e-12):raise ValueError('disk normals must be unit vectors')
    dtype=np.float32 if self.precision=='float32' else np.float64
    with np.errstate(over='ignore',under='ignore',divide='ignore',invalid='ignore'):
        dd=np.asarray(d.astype(np.longdouble)/h.astype(np.longdouble),float)
        rr=np.asarray(r.astype(np.longdouble)/h.astype(np.longdouble),float);hh=h.astype(dtype)
        factors=np.array([hh**req.scale for req in self.requests]);intermediate=np.array([hh**abs(req.scale) for req in self.requests])
        valid=(all(np.isfinite(a).all() for a in (dd,rr,hh,factors,intermediate)) and
            np.all(hh>0) and np.all(factors!=0) and np.all(intermediate!=0))
    if not valid:raise ValueError('weighted disk support scaling exceeds finite precision storage')
    minimum=.01 if self.precision=='float32' else .0001
    if np.any(rr<minimum) or np.any(rr>1e4):raise ValueError('radius/support outside weighted disk conditioning policy')
    budget=1e-5 if self.precision=='float32' else 1e-14
    order=self.nodes;promotions=0
    while True:
        comparison=min(64,order+8)
        owner=self._at_order(order);other=self._at_order(comparison)
        b=batch_type(owner,dd,rr,n,h)
        if not count or not self.requests:
            b.quadrature=dict(requested_nodes=self.nodes,nodes=order,promotions=0,samples=0)
            return b
        if order==comparison:raise ValueError('weighted disk needs a higher comparison order below 64')
        reference=batch_type(other,dd,rr,n,h)
        b.launch();reference.launch();x=readback(b.work);y=readback(reference.work)
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('weighted disk produced nonfinite normalized values')
        if not np.isfinite(readback(b.values)).all():raise ValueError('weighted disk physical output exceeds finite precision storage')
        error=float(np.max(abs(x-y)/(1+abs(y))))
        comparison_samples=reference.sample_count;comparison_bytes=reference.bytes
        del reference,x,y
        if error<=budget:
            b.quadrature=dict(requested_nodes=self.nodes,nodes=order,angular_nodes=owner.angular_nodes,
                comparison_nodes=comparison,worst_mixed_difference=error,budget=budget,promotions=promotions,
                samples=b.sample_count,preparation='host',geometry_precision='float64',
                comparison_sample_count=comparison_samples,comparison_owned_batch_bytes=comparison_bytes,
                control='two-order normalized moment comparison; not a certified global bound')
            return b
        del b
        order=comparison;promotions+=1
