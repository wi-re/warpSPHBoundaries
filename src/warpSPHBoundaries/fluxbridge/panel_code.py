"""Unchanged FP64 angular-panel geometry expressions, independent of runtime."""

TOOLS=r'''
#define FB_AT(...) (*wp::address(__VA_ARGS__))
struct V {double x,y,z;};
auto add=[](V a,V b){return V{a.x+b.x,a.y+b.y,a.z+b.z};};
auto sub=[](V a,V b){return V{a.x-b.x,a.y-b.y,a.z-b.z};};
auto scale=[](V a,double s){return V{a.x*s,a.y*s,a.z*s};};
auto dot=[](V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;};
auto cross=[](V a,V b){return V{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};};
auto length=[&](V a){return sqrt(dot(a,a));};
auto vertex=[&](int f,int j){auto v=FB_AT(facets,start+f,j);return V{(v[0]-query[0])/h,(v[1]-query[1])/h,(v[2]-query[2])/h};};
'''

DISJOINT=r'''
V lower{INFINITY,INFINITY,INFINITY},upper{-INFINITY,-INFINITY,-INFINITY};double span=0;
for(int f=0;f<4;++f)for(int j=0;j<3;++j){
    V v=vertex(f,j);lower=V{wp::min(lower.x,v.x),wp::min(lower.y,v.y),wp::min(lower.z,v.z)};
    upper=V{wp::max(upper.x,v.x),wp::max(upper.y,v.y),wp::max(upper.z,v.z)};
    span=wp::max(span,wp::max(fabs(v.x),wp::max(fabs(v.y),fabs(v.z))));
}
double padding=64*2.2204460492503130808472633361816e-16*(span+1);
V gap{wp::max(0.,wp::max(lower.x,-upper.x)),wp::max(0.,wp::max(lower.y,-upper.y)),wp::max(0.,wp::max(lower.z,-upper.z))};
if(length(gap)>1+padding)return 1;
double nearest=INFINITY,minside=INFINITY,condition=1;
for(int f=0;f<4;++f){
    V a=vertex(f,0),b=vertex(f,1),c=vertex(f,2),ab=sub(b,a),ac=sub(c,a);
    V raw=cross(ab,ac);double magnitude=length(raw);if(!(magnitude>0))return 0;
    V normal=scale(raw,1/magnitude);double distance=dot(normal,a);minside=wp::min(minside,distance);
    double aa=dot(ab,ab),bb=dot(ab,ac),cc=dot(ac,ac),det=aa*cc-bb*bb;
    if(!(det>0))return 0; // uncertain distance classification retains the whole element
    double largest=(aa+cc+sqrt(wp::max(0.,(aa-cc)*(aa-cc)+4*bb*bb)))/2;
    double cond=largest/sqrt(det);condition=wp::max(condition,cond);
    V projected=sub(scale(normal,distance),a);double v=dot(ab,projected),w=dot(ac,projected);
    double s=(cc*v-bb*w)/det,t=(aa*w-bb*v)/det,margin=64*2.2204460492503130808472633361816e-16*cond;
    double best=INFINITY;
    if(s>=-margin&&t>=-margin&&s+t<=1+margin)best=fabs(distance);
    else for(int edge=0;edge<3;++edge){
        V u=vertex(f,edge),v=vertex(f,(edge+1)%3),delta=sub(v,u);
        double along=wp::min(1.,wp::max(0.,-dot(u,delta)/dot(delta,delta)));
        best=wp::min(best,length(add(u,scale(delta,along))));
    }
    nearest=wp::min(nearest,best);
}
padding*=condition;
if(minside>=-padding)return 0;
return nearest>1+padding?1:0;
#undef FB_AT
'''

SECTOR=r'''
using R=FB_REAL;
int face=sector/6,edge=(sector%6)/2,side=(sector%2)?1:-1;
V p=vertex(face,0),p1=vertex(face,1),p2=vertex(face,2);
V normal=cross(sub(p1,p),sub(p2,p));normal=scale(normal,1/length(normal));
double distance=dot(normal,p),c0=fabs(distance);
if(c0==0)return wp::vec_t<2,int64_t>(0,0);
double sign0=distance<0?-1.:1.;
// The regular face potential has no near-plane singularity. Avoid a
// double-logarithmic polar rule when a moderate face lies within roundoff
// of the query: integrate that same potential on the exact triangle.
double face_span=wp::max(length(sub(p1,p)),wp::max(length(sub(p2,p)),length(sub(p2,p1))));
if(c0<=1e-12&&face_span<=4.){
    if(sector%6!=0)return wp::vec_t<2,int64_t>(0,0);
    V ab=sub(p1,p),ac=sub(p2,p);double jacobian=length(cross(ab,ac));
    if(write)for(int i=0;i<order;++i){
        double a=(FB_AT(points,i)+1)/2;V base=add(p,scale(ab,a)),delta=scale(ac,1-a);
        int interval=node_first/order+i;
        FB_AT(info,interval,0)=base.x;FB_AT(info,interval,1)=base.y;FB_AT(info,interval,2)=base.z;
        FB_AT(info,interval,3)=delta.x;FB_AT(info,interval,4)=delta.y;FB_AT(info,interval,5)=delta.z;
        FB_AT(info,interval,9)=jacobian*distance*(1-a)*FB_AT(gauss_weights,i)/4;
        FB_AT(flags,interval,0)=cache_first+i*order;FB_AT(flags,interval,1)=2;FB_AT(flags,interval,2)=1;
    }
    return wp::vec_t<2,int64_t>(order*order,order*order);
}
V av=vertex(face,edge),bv=vertex(face,(edge+1)%3);
V tangent=sub(bv,av);tangent=scale(tangent,1/length(tangent));V outward=cross(tangent,normal);
double z=dot(outward,av),c=fabs(z);
if(c==0)return wp::vec_t<2,int64_t>(0,0);
double sign=z<0?-1.:1.,s0=dot(tangent,av),s1=dot(tangent,bv);
double a=side==1?wp::max(s0,0.):wp::max(-s1,0.),end=side==1?wp::max(s1,0.):wp::max(-s0,0.);
int64_t samples=0,caches=0;int exterior_index=-1;
int phi_iterations=0;
while(a<end){
    if(++phi_iterations>4096)return wp::vec_t<2,int64_t>(-1,-1);
    double b=wp::min(end,wp::max(2*a,c));
    for(int knot=0;knot<(cubic?2:1);++knot){double rad=(cubic&&knot==0)?.5:1.;
        if(rad*rad>c0*c0+c*c){double cut=sqrt(wp::max(0.,rad*rad-c0*c0-c*c));if(a<cut&&cut<b)b=cut;}}
    if(!(b>a))return wp::vec_t<2,int64_t>(-1,-1);
    double left=atan2(a,c),right=atan2(b,c),half=(right-left)/2,last=0;
    for(int i=0;i<order;++i){double phi=(left+right)/2+half*FB_AT(points,i);last=wp::max(last,c/cos(phi));}
    double rho=0,exterior=c0<1?sqrt((1-c0)*(1+c0)):0;int radial_iterations=0;
    while(rho<last){
        if(++radial_iterations>4096)return wp::vec_t<2,int64_t>(-1,-1);
        bool outer=c0>=1||rho>=exterior;
        double high=outer?last:wp::min(last,wp::max(2*rho,c0));
        for(int knot=0;knot<(cubic?2:1);++knot){double rad=(cubic&&knot==0)?.5:1.;
            if(rad>c0){double cut=sqrt((rad-c0)*(rad+c0));if(rho<cut&&cut<high)high=cut;}}
        if(!(high>rho))return wp::vec_t<2,int64_t>(-1,-1);
        int common_index=-1;
        for(int i=0;i<order;++i){
            double phi=(left+right)/2+half*FB_AT(points,i),cs=cos(phi),sn=sin(phi)*side,maxrho=c/cs;
            if(!(maxrho>rho))continue;
            double top=wp::min(high,maxrho),t0=atan2(rho,c0),t1=atan2(top,c0),dh=(t1-t0)/2;
            if(!(dh>0))continue;
            V direction=add(scale(outward,sign*cs),scale(tangent,sn));int cache;
            bool create=true;
            if(outer){if(exterior_index<0){exterior_index=(int)caches;++caches;}else create=false;cache=exterior_index;}
            else if(maxrho>=high){if(common_index<0){common_index=(int)caches;caches+=order;}else create=false;cache=common_index;}
            else{cache=(int)caches;caches+=order;}
            if(samples+order>2000000)return wp::vec_t<2,int64_t>(-1,-1);
            if(write){
                int interval=(node_first+(int)samples)/order;
                FB_AT(info,interval,0)=sign0*normal.x;FB_AT(info,interval,1)=sign0*normal.y;FB_AT(info,interval,2)=sign0*normal.z;
                FB_AT(info,interval,3)=direction.x;FB_AT(info,interval,4)=direction.y;FB_AT(info,interval,5)=direction.z;
                FB_AT(info,interval,6)=(t0+t1)/2;FB_AT(info,interval,7)=dh;FB_AT(info,interval,8)=c0;
                FB_AT(info,interval,9)=sign0*sign*half*FB_AT(gauss_weights,i)*dh;
                FB_AT(flags,interval,0)=cache_first+cache;FB_AT(flags,interval,1)=outer?1:0;FB_AT(flags,interval,2)=create?1:0;
            }
            samples+=order;
        }
        rho=high;
    }
    a=b;
}
return wp::vec_t<2,int64_t>(samples,caches);
#undef FB_AT
'''
