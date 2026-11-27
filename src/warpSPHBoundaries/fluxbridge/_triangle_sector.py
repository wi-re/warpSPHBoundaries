"""Exact disk-sector area and directional support from original vertices.

Only line/circle intersection events are used. Arc midpoints classify topology;
they are not integration samples. No clipped polygon or event array is stored.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp


@lru_cache(None)
def functions(precision):
    if precision not in ('float32','float64'):raise ValueError('ordinary float32/float64 required')
    real=getattr(wp,precision);vec=wp.vec2 if precision=='float32' else wp.vec2d
    common=r'''
using T=@SCALAR@;
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto cross=[&](T x,T y,T u,T v){return fma(x,v,-y*u);};
if(!wp::isfinite(h)||h<=T(0))return T(NAN);
for(int j=0;j<2;++j)if(!wp::isfinite(a[j])||!wp::isfinite(b[j])||!wp::isfinite(c[j])||!wp::isfinite(q[j])||!wp::isfinite(direction[j]))return T(NAN);
T ax=(a[0]-q[0])/h,ay=(a[1]-q[1])/h,bx=(b[0]-q[0])/h,by=(b[1]-q[1])/h,cx=(c[0]-q[0])/h,cy=(c[1]-q[1])/h;
T determinant=cross(bx-ax,by-ay,cx-ax,cy-ay);
if(!wp::isfinite(determinant)||determinant==T(0))return T(NAN);
T orientation=determinant>T(0)?T(1):T(-1),pi=T(3.1415926535897932384626433832795);
auto vx=[&](int i){return i==0?ax:(i==1?bx:cx);};
auto vy=[&](int i){return i==0?ay:(i==1?by:cy);};
auto clip=[&](T value,T slope,T& lower,T& upper){
    if(slope>T(0))lower=wp::max(lower,-value/slope);
    else if(slope<T(0))upper=wp::min(upper,-value/slope);
    else if(value<T(0))upper=lower-T(1);
};
'''
    area=r'''
if(!wp::isfinite(half_angle)||half_angle<T(0)||half_angle>pi)return T(NAN);
if(half_angle==T(0))return T(0);
T d2=fma(direction[0],direction[0],direction[1]*direction[1]);
if(d2==T(0)&&half_angle<pi)return T(NAN);
T angle=d2==T(0)?T(0):wp::atan2(direction[1],direction[0]);
auto sector=[&](T center,T half){
    T start=center-half,end=center+half,lx=wp::cos(start),ly=wp::sin(start),rx=wp::cos(end),ry=wp::sin(end),result=T(0);
    for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
        T x=vx(edge),y=vy(edge),dx=vx(next)-x,dy=vy(next)-y,length=wp::sqrt(fma(dx,dx,dy*dy));
        T tx=dx/length,ty=dy/length,s=fma(tx,x,ty*y),height=cross(x,y,tx,ty);
        T distance2=height*height;if(distance2>=T(1))continue;
        T cut=wp::sqrt(T(1)-distance2),lower=wp::max(T(0),-cut-s),upper=wp::min(length,cut-s);
        clip(cross(lx,ly,x,y),cross(lx,ly,tx,ty),lower,upper);
        clip(cross(x,y,rx,ry),cross(tx,ty,rx,ry),lower,upper);
        if(upper>lower)result+=orientation*T(.5)*height*(upper-lower);
    }
    T current=start;
    // Six circle/triangle events plus the sector endpoint bound the arc count.
    for(int interval=0;interval<8&&current<end;++interval){T following=end;
        for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
            T x=vx(edge),y=vy(edge),dx=vx(next)-x,dy=vy(next)-y,length=wp::sqrt(fma(dx,dx,dy*dy));
            T tx=dx/length,ty=dy/length,s=fma(tx,x,ty*y),height=cross(x,y,tx,ty),distance2=height*height;
            if(distance2>T(1))continue;
            T cut=wp::sqrt(T(1)-distance2);
            for(int root=0;root<2;++root){T along=(root==0?-cut:cut)-s;
                if(along<T(0)||along>length)continue;
                T phi=wp::atan2(fma(along,ty,y),fma(along,tx,x));
                if(phi<start)phi+=T(2)*pi;if(phi>start+T(2)*pi)phi-=T(2)*pi;
                if(phi>current&&phi<following)following=phi;
            }
        }
        T mid=(current+following)*T(.5),x=wp::cos(mid),y=wp::sin(mid);bool inside=true;
        for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
            inside=inside&&orientation*cross(vx(next)-vx(edge),vy(next)-vy(edge),x-vx(edge),y-vy(edge))>=T(0);
        }
        if(inside)result+=T(.5)*(following-current);
        current=following;
    }
    return result;
};
T result=half_angle<=pi*T(.5)?sector(angle,half_angle):sector(angle-half_angle*T(.5),half_angle*T(.5))+sector(angle+half_angle*T(.5),half_angle*T(.5));
result=wp::max(T(0),result)*h*h;
return wp::isfinite(result)?result:T(NAN);
'''
    extreme=r'''
T length=wp::sqrt(fma(direction[0],direction[0],direction[1]*direction[1]));
if(length==T(0))return T(0);
T ux=direction[0]/length,uy=direction[1]/length,result=T(0);
for(int sign=-1;sign<=1;sign+=2){T lower=T(0),upper=T(1);
    for(int edge=0;edge<3;++edge){int next=(edge+1)%3;T dx=vx(next)-vx(edge),dy=vy(next)-vy(edge);
        clip(-orientation*cross(dx,dy,vx(edge),vy(edge)),orientation*T(sign)*cross(dx,dy,ux,uy),lower,upper);
    }
    if(upper>=lower&&upper>T(0))return T(1);
}
auto include=[&](T x,T y){T r2=fma(x,x,y*y);if(r2>T(0)&&r2<=T(1))result=wp::max(result,wp::abs(fma(ux,x,uy*y))/wp::sqrt(r2));};
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;T x=vx(edge),y=vy(edge),dx=vx(next)-x,dy=vy(next)-y;
    include(x,y);T length=wp::sqrt(fma(dx,dx,dy*dy)),tx=dx/length,ty=dy/length,s=fma(tx,x,ty*y),height=cross(x,y,tx,ty);
    if(height*height>T(1))continue;T cut=wp::sqrt(T(1)-height*height);
    for(int root=0;root<2;++root){T along=(root==0?-cut:cut)-s;if(along<T(0)||along>length)continue;
        // Intersection is exactly on the unit circle; avoid rejecting it due
        // to a rounded norm just above one.
        T px=fma(along,tx,x),py=fma(along,ty,y),r=wp::sqrt(fma(px,px,py*py));
        result=wp::max(result,wp::abs(fma(ux,px,uy*py))/r);
    }
}
return wp::min(T(1),result);
'''
    def source(body):
        if precision=='float32':
            # atan2 axes and half angles in [0,pi] bound every angle by 2*pi.
            # CUDA sinf/cosf otherwise emit a wider large-argument reducer.
            trig=r'''
auto sine=[](T x){
#if defined(__CUDA_ARCH__)
    return __sinf(x);
#else
    return wp::sin(x);
#endif
};
auto cosine=[](T x){
#if defined(__CUDA_ARCH__)
    return __cosf(x);
#else
    return wp::cos(x);
#endif
};
'''
            body=body.replace('wp::sin(','sine(').replace('wp::cos(','cosine(')
            body=trig+body
        return (common+body).replace('@SCALAR@','float' if precision=='float32' else 'double').replace('@FMA@','::fmaf' if precision=='float32' else '::fma')
    @wp.func_native(source(area))
    def sector_area(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,half_angle:real)->real: ...
    @wp.func_native(source(extreme))
    def direction_extreme(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec)->real: ...
    return SimpleNamespace(sector_area=sector_area,direction_extreme=direction_extreme,real=real,vec=vec)
