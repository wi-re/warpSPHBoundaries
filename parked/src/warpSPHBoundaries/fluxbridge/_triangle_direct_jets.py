"""Direct constant-triangle derivatives and physical first-gradient action.

The boundary theorem evaluates each requested result from the original triangle
and live kernel. No field expansion, saved moments, numeric table or workspace.
"""
from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ._triangle_direct_scalar import functions as scalar_functions
from ._triangle_direct_edge import collected_source, cartesian_gradient_source, polynomial_reference_source, thin_cap_source


@lru_cache(None)
def functions(precision, support_power=8):
    api=scalar_functions(precision,support_power)
    real,vec,polynomial=api.real,api.vec,api.polynomial
    hessian_type=wp.types.vector(length=3,dtype=real)
    matrix=wp.mat22 if precision=='float32' else wp.mat22d
    four=wp.vec4 if precision=='float32' else wp.vec4d
    five=wp.types.vector(length=5,dtype=real)
    six=wp.types.vector(length=6,dtype=real)
    source=r'''
using T=@SCALAR@;
constexpr int M=@M@,KIND=@KIND@;
constexpr bool HESSIAN=KIND==1||KIND==7||(KIND==4&&sizeof(T)==4);
auto fma=[](T x,T y,T z){return @FMA@(x,y,z);};
auto powi=[](T x,int n){T z=T(1);for(int i=0;i<n;++i)z*=x;return z;};
auto choose=[](int n,int k)->wp::int64{
    if(k<0||k>n)return 0;
    // n<=64 and min(k,n-k)<=4 have products below 2^24. These exact
    // integer formulas remove dynamic 64-bit division from the short kernel
    // coefficient recurrences; larger binomials retain the general expression.
    if(n<=64){int j=wp::min(k,n-k);if(j==0)return 1;if(j==1)return n;if(j==2)return n*(n-1)/2;if(j==3)return n*(n-1)*(n-2)/6;if(j==4)return n*(n-1)*(n-2)*(n-3)/24;}
    wp::int64 z=1;for(int i=1;i<=k;++i)z=z*(n-i+1)/i;return z;
};
auto pluslog=[](T z){T u=T(1)+z;return u==T(1)?z:wp::log(u)*(z/(u-T(1)));};
auto add=[](T z,T& total,T& error){T next=total+z;error+=wp::abs(total)>=wp::abs(z)?(total-next)+z:(z-next)+total;total=next;};

// Correct the two rounded products before their final selected-type sum.
// Commuting/swapping axes then uses the same scalar endpoint geometry.
auto dot=[&](T a,T b,T c,T d){
    T p=a*b,q=c*d,total=p+q;
    T error=(wp::abs(p)>=wp::abs(q)?(p-total)+q:(q-total)+p)+(fma(a,b,-p)+fma(c,d,-q));
    return total+error;
};
auto radius=[&](T x,T y){return wp::sqrt(dot(x,x,y,y));};
auto squared_minus_one=[&](T x,T y){
    T total=T(-1),error=T(0),p=x*x,q=y*y;
    add(p,total,error);add(q,total,error);add(fma(x,x,-p),total,error);add(fma(y,y,-q),total,error);
    return total+error;
};
auto invalid=[](){return @RETURN_TYPE@(T(NAN));};
if(!wp::isfinite(h)||h<=T(0)||!wp::isfinite(normalization))return invalid();
for(int i=0;i<2;++i)if(!wp::isfinite(a[i])||!wp::isfinite(b[i])||!wp::isfinite(c[i])||!wp::isfinite(q[i])||!wp::isfinite(direction[i]))return invalid();
for(int i=0;i<4;++i)if(!wp::isfinite(radial[i]))return invalid();
if(M!=1&&radial[1]!=T(@ORIGINAL_M@)*radial[0])return invalid();
T ax=(a[0]-q[0])/h,ay=(a[1]-q[1])/h,bx=(b[0]-q[0])/h,by=(b[1]-q[1])/h,cx=(c[0]-q[0])/h,cy=(c[1]-q[1])/h;
T determinant=fma(bx-ax,cy-ay,-(by-ay)*(cx-ax));
if(!wp::isfinite(determinant)||determinant==T(0))return invalid();
T orientation=determinant>T(0)?T(1):T(-1);
T abx=bx-ax,aby=by-ay,bcx=cx-bx,bcy=cy-by,cax=ax-cx,cay=ay-cy;
bool thin=wp::abs(determinant)<T(@THIN_LIMIT@)*(abx*abx+aby*aby+bcx*bcx+bcy*bcy+cax*cax+cay*cay);

@TRACE_SELECTION@

// Fix scalar evaluation order under signed coordinate permutations. This
// only orders existing FP32 products/edges; coordinates and outputs stay in
// their original reference frame. Inner W2 uses the symmetric dot chart.
T center_x=(ax+bx+cx),center_y=(ay+by+cy);
bool minor_x=wp::abs(center_x)<=wp::abs(center_y);
T minor_sign=(minor_x?center_x:center_y)<T(0)?T(1):T(-1);
bool inner=wp::max(fma(ax,ax,ay*ay),wp::max(fma(bx,bx,by*by),fma(cx,cx,cy*cy)))<=T(.25);
auto vertex_x=[&](int i){return i==0?ax:(i==1?bx:cx);};
auto vertex_y=[&](int i){return i==0?ay:(i==1?by:cy);};
auto original_x=[&](int i){return i==0?a[0]:(i==1?b[0]:c[0]);};
auto original_y=[&](int i){return i==0?a[1]:(i==1?b[1]:c[1]);};
auto coefficient=[&](int n){T z=T(0);for(int k=0;k<4;++k){int p=n-k;z=fma(radial[k],T(p%2?-1:1)*T(choose(M,p)),z);}return z;};
T complete=T(0);
if constexpr(KIND==2){for(int n=0;n<4;++n){T beta=T(1)/T(n+2);for(int k=1;k<=M;++k)beta*=T(k)/T(n+k+2);complete=fma(radial[n],beta,complete);}}


@DERIVATIVE_PROFILE@
@COLLECTED@
@NORMALIZED_INTERVAL@
@REFERENCE_SOURCE@
@CARTESIAN@
@THIN_SOURCE@
T xsum=T(0),ysum=T(0),xx=T(0),xy=T(0),yy=T(0),ex=T(0),ey=T(0),exx=T(0),exy=T(0),eyy=T(0);
for(int edge=0;edge<3;++edge){int next=(edge+1)%3;
    T x=vertex_x(edge),y=vertex_y(edge),dx=(original_x(next)-original_x(edge))/h,dy=(original_y(next)-original_y(edge))/h;
    if(thin||inner){dx=vertex_x(next)-x;dy=vertex_y(next)-y;}
    // Identical shared edges use identical endpoint arithmetic, independent of
    // element winding. Their interior boundary contributions then cancel exactly.
    T edge_sign=T(1);
    bool reverse=dx<T(0)||(dx==T(0)&&dy<T(0));

    if constexpr(sizeof(T)==4&&(KIND==1||KIND==4||KIND==7)){
        if(M!=4||inner){T u=minor_sign*(minor_x?dx:dy),v=minor_sign*(minor_x?dy:-dx);
        reverse=u<T(0)||(u==T(0)&&v<T(0));
        if(inner){T ra=radius(x,y),rb=radius(vertex_x(next),vertex_y(next));if(ra!=rb)reverse=ra>rb;}}
    }
    if(reverse){x=vertex_x(next);y=vertex_y(next);dx=-dx;dy=-dy;edge_sign=T(-1);}
    
    bool cartesian_done=@THIN_FLAG@;
@CARTESIAN_PATH@
    T length=wp::sqrt(fma(dx,dx,dy*dy));
    if constexpr(sizeof(T)==4&&(KIND==1||KIND==4||KIND==7))if(M!=4||inner)length=inner?radius(dx,dy):wp::sqrt(minor_x?fma(dx,dx,dy*dy):fma(dy,dy,dx*dx));
    T tx=dx/length,ty=dy/length;
    T lo=fma(tx,x,ty*y),hi=lo+length;
    
    T height=fma(ty,x,-tx*y);
    if constexpr(sizeof(T)==4&&(KIND==1||KIND==4||KIND==7)){if(M!=4||inner){lo=minor_x?fma(tx,x,ty*y):fma(ty,y,tx*x);hi=lo+length;height=minor_x?fma(ty,x,-tx*y):-fma(tx,y,-ty*x);if(inner){lo=dot(tx,x,ty,y);hi=lo+length;height=dot(ty,x,-tx,y);}}}
    T distance=wp::abs(height),c2=distance*distance;
    if(distance>=T(1))continue;
    T cut=wp::sqrt((T(1)-distance)*(T(1)+distance)),lower=wp::max(lo,-cut),upper=wp::min(hi,cut);
    if(upper<=lower)continue;
    bool lc=lower>lo,uc=upper<hi;
    T lower2=lc?T(1):fma(lower,lower,c2),upper2=uc?T(1):fma(upper,upper,c2);
    T rl=wp::sqrt(lower2),ru=wp::sqrt(upper2),ds=upper-lower,dr2=ds*(upper+lower);
    if(lc&&uc)dr2=T(0);else if(uc)dr2=fma(-lower,lower,(T(1)-distance)*(T(1)+distance));else if(lc)dr2=fma(upper,upper,-(T(1)-distance)*(T(1)+distance));
    T dr=dr2/(ru+rl),w=T(0),we=T(0),e=T(0),ee=T(0),tail=T(0),te=T(0);
    if constexpr(KIND==0||KIND==3||KIND==5||KIND==6||KIND==7)w=thin?collected(upper,c2,0)-collected(lower,c2,0):collected_interval(lower,upper,c2,0);
    
@TRACE_EDGE@
@DERIVATIVE_INTERVAL@
    if constexpr(KIND==2)tail=collected_interval(lower,upper,c2,2);
    if constexpr(KIND==0||KIND==7){add(-edge_sign*ty*(w+we),xsum,ex);add(edge_sign*tx*(w+we),ysum,ey);}
    if constexpr(HESSIAN){if(!cartesian_done){
        @KERNEL_DIFFERENCE@
        T fx=fma(ty*height,r,tx*o),fy=fma(-tx*height,r,ty*o);
        add(edge_sign*ty*fx,xx,exx);add(edge_sign*T(.5)*@MIXED_FLUX@,xy,exy);add(-edge_sign*tx*fy,yy,eyy);
        }
    }
    if constexpr(KIND==4&&sizeof(T)==8)add(edge_sign*height*(e+ee),xsum,ex);
    if constexpr(KIND==2){add(edge_sign*ty*(tail+te),xsum,ex);add(-edge_sign*tx*(tail+te),ysum,ey);}
    if constexpr(KIND==3||KIND==5||KIND==6){
        T zl=T(1)-rl,zu=T(1)-ru,s=T(0),se=T(0),previous=T(0);
        for(int j=0;j<=4;++j){T current=T(0);
            for(int k=j;k<4;++k)current=fma(radial[k],T(j%2?-1:1)*T(choose(k,j)),current);
            T factor=T(0);int power=M+j+1;
            for(int k=0;k<power;++k)factor=fma(powi(zl,power-k-1),powi(zu,k),factor);
            add((current-previous)/T(power)*dr*factor,s,se);previous=current;
        }
        if constexpr(KIND==5){
            T hx=fma(height*ty,w+we,tx*(s+se)),hy=fma(-height*tx,w+we,ty*(s+se));
            add(-edge_sign*ty*hx,xx,exx);add(edge_sign*tx*hx,xy,exy);
            add(-edge_sign*ty*hy,xsum,ex);add(edge_sign*tx*hy,yy,eyy);
        }else{
            T along=fma(direction[0],tx,direction[1]*ty),foot=height*fma(direction[0],ty,-direction[1]*tx);
            T action=fma(foot,w+we,along*(s+se));
            if constexpr(KIND==6){
                add(-edge_sign*ty*(w+we),xsum,ex);add(edge_sign*tx*(w+we),ysum,ey);
                add(-edge_sign*ty*action,xx,exx);add(edge_sign*tx*action,yy,eyy);
            }else{add(-edge_sign*ty*action,xsum,ex);add(edge_sign*tx*action,ysum,ey);}
        }
    }
}
@REFERENCE_FINISH@
T scale=normalization*orientation;
if constexpr(KIND==0)scale/=h;
if constexpr(KIND==1||KIND==4)scale/=(h*h);
@DERIVATIVE_SCALE@
if constexpr(KIND==2)scale*=h;
@FINISH@
'''

    cartesian_path=r'''
    bool outer_cartesian=!thin&&wp::min(fma(ax,ax,ay*ay),wp::min(fma(bx,bx,by*by),fma(cx,cx,cy*cy)))>=T(.25);
    if constexpr(sizeof(T)==4&&(KIND==1||KIND==4||KIND==7)){if(outer_cartesian&&!direct_trace){
        T nx=vertex_x(edge_sign>T(0)?next:edge),ny=vertex_y(edge_sign>T(0)?next:edge),ux=nx-x,uy=ny-y;
        T L=radius(ux,uy),ra=radius(x,y),rb=radius(nx,ny);
        T t0=T(0),t1=T(1);
        
        T aa=dot(ux,ux,uy,uy),bb=dot(ux,x,uy,y),cc=squared_minus_one(x,y);
        @DISCRIMINANT@
        if(disc>=T(0)){
            T large=-bb-(bb<T(0)?T(-1):T(1))*wp::sqrt(disc);
            T root0=large/aa,root1=large==T(0)?T(0):cc/large;
            t0=wp::max(T(0),wp::min(root0,root1));t1=wp::min(T(1),wp::max(root0,root1));
        }else{t0=T(1);t1=T(0);}

        if(t1>t0){
            T xa=fma(t0,ux,x),ya=fma(t0,uy,y),xb=fma(t1,ux,x),yb=fma(t1,uy,y),span=(t1-t0)*L;
            T r0=t0>T(0)?T(1):ra,r1=t1<T(1)?T(1):rb;
            wp::vec_t<2,T> flux;
            bool eligible=r0<=T(1)&&r1<=T(1)&&T(3)*span<=r0+r1;
            if(reference_chart)eligible=true;
            if(eligible)flux=cartesian_interval(xa,ya,xb,yb,span,r0,r1);
            
            if(!eligible&&r0<=T(1)&&r1<=T(1)){
                T xm=T(.5)*xa+T(.5)*xb,ym=T(.5)*ya+T(.5)*yb,rm=radius(xm,ym);
                T half=T(.5)*span;
                if(T(3)*half<=r0+rm&&T(3)*half<=rm+r1){
                    flux=cartesian_interval(xa,ya,xm,ym,half,r0,rm)+cartesian_interval(xm,ym,xb,yb,half,rm,r1);eligible=true;
                }
            }

            if(eligible){
                T gx=flux[0]/L,gy=flux[1]/L;
                add(edge_sign*uy*gx,xx,exx);add(edge_sign*T(.5)*fma(uy,gy,-ux*gx),xy,exy);add(-edge_sign*ux*gy,yy,eyy);
                cartesian_done=true;
                if constexpr(KIND!=7)continue;
            }
        }
    }
    }
    
'''
    positive_difference=r'''
T zl=T(1)-rl,zu=T(1)-ru;
        T qa=derivative_profile[0],qb=derivative_profile[1],qc=derivative_profile[2];
        T mean=T(0),mean_error=T(0);
#pragma unroll
        for(int i=0;i<M;++i){T A=T(M-i),B=T(i+1);
            T m1=fma(A,rl,B*ru)/T(M*(M+1));
            T m2=fma(A*(A+T(1)),rl*rl,fma(T(2)*A*B,rl*ru,B*(B+T(1))*ru*ru))/T(M*(M+1)*(M+2));
            T m3=fma(A*(A+T(1))*(A+T(2)),rl*rl*rl,fma(T(3)*A*(A+T(1))*B,rl*rl*ru,fma(T(3)*A*B*(B+T(1)),rl*ru*ru,B*(B+T(1))*(B+T(2))*ru*ru*ru)))/T(M*(M+1)*(M+2)*(M+3));
            add(powi(zl,M-1-i)*powi(zu,i)*fma(qa,m1,fma(qb,m2,qc*m3)),mean,mean_error);
        }
        T o=dr*(mean+mean_error),r=e+ee;

'''
    ordinary_difference=r'''
        T zl=T(1)-rl,zu=T(1)-ru,pdiff=T(0);
        for(int k=0;k<M;++k)pdiff=fma(powi(zu,M-k-1),powi(zl,k),pdiff);
        T pr=fma(ru,fma(ru,fma(ru,radial[3],radial[2]),radial[1]),radial[0]);
        T derivative=fma(radial[3],upper2+ru*rl+lower2,fma(radial[2],ru+rl,radial[1]));
        T o=dr*fma(powi(zl,M),derivative,-pr*pdiff),r=e+ee;'''
    mixed_flux='(inner?dot(ty,fy,-tx,fx):((M==4||minor_x)?fma(ty,fy,-tx*fx):-fma(tx,fx,-ty*fy)))'

    reference_finish=r'''
if(reference_chart){T area=T(.5)*determinant;add(area*refH[0],xx,exx);add(area*refH[1],xy,exy);add(area*refH[2],yy,eyy);}
'''

    derivative_profile=r'''
// W6 has F=-22 (1-r)^7 (1+7r+16r^2). Keep that exact common
// factor outside the clipped-edge primitive and the final Hessian sum.
bool normalized_derivative=sizeof(T)==4&&M==8&&radial[0]==T(1)&&radial[1]==T(8)&&radial[2]==T(25)&&radial[3]==T(32)&&wp::max(fma(ax,ax,ay*ay),wp::max(fma(bx,bx,by*by),fma(cx,cx,cy*cy)))>T(1);
T derivative_scale=normalized_derivative?T(-22):T(1);
wp::vec_t<4,T> derivative_profile=normalized_derivative?wp::vec_t<4,T>(T(1),T(7),T(16),T(0)):wp::vec_t<4,T>(T(2)*radial[2]-T(M+1)*radial[1],T(3)*radial[3]-T(M+2)*radial[2],-T(M+3)*radial[3],T(0));
'''
    ordinary_profile=r'''
T derivative_scale=T(1);
wp::vec_t<4,T> derivative_profile(T(2)*radial[2]-T(M+1)*radial[1],T(3)*radial[3]-T(M+2)*radial[2],-T(M+3)*radial[3],T(0));
'''
    # Build the ordinary scalar integral of a factored derivative profile.
    reduced_interval=r'''
auto @INTERVAL_NAME@=[&](T lower,T upper,T c2){
    constexpr int M=@M@-1;
    auto radial=@REDUCED_PROFILE@;
    @NORMALIZED_COLLECTED@
    return collected_interval(lower,upper,c2,0);
};
'''
    def radial_interval(name,profile):
        return (reduced_interval.replace('@INTERVAL_NAME@',name)
                .replace('@REDUCED_PROFILE@',profile)
                .replace('@NORMALIZED_COLLECTED@',collected_source(precision)))

    ordinary_e=r'''
if constexpr(KIND==1||KIND==4||KIND==7)if(!cartesian_done)e=thin?collected(upper,c2,1)-collected(lower,c2,1):collected_interval(lower,upper,c2,1);
'''
    normalized_e=r'''
if constexpr(KIND==1||KIND==4||KIND==7)if(!cartesian_done){
    if(normalized_derivative)e=derivative_interval(lower,upper,c2);
    else e=thin?collected(upper,c2,1)-collected(lower,c2,1):collected_interval(lower,upper,c2,1);
}
'''

    def body(kind,power=None):
        returns='wp::vec_t<5,T>' if kind==7 else 'wp::vec_t<4,T>' if kind in (5,6) else 'T' if kind==4 else 'wp::vec_t<3,T>' if kind==1 else 'wp::vec_t<2,T>'
        finish=('T result=scale*(xsum+ex);return wp::isfinite(result)?result:invalid();' if kind==4 else
                'wp::vec_t<3,T> result(scale*(xx+exx),scale*(xy+exy),scale*(yy+eyy));for(int i=0;i<3;++i)if(!wp::isfinite(result[i]))return invalid();return result;' if kind==1 else
                'wp::vec_t<2,T> result(scale*(xsum+ex),scale*(ysum+ey));for(int i=0;i<2;++i)if(!wp::isfinite(result[i]))return invalid();return result;')
        if kind==5:
            finish='wp::vec_t<4,T> result(scale*(xx+exx),scale*(xy+exy),scale*(xsum+ex),scale*(yy+eyy));for(int i=0;i<4;++i)if(!wp::isfinite(result[i]))return invalid();return result;'
        if kind==6:
            finish='wp::vec_t<4,T> result(scale/h*(xsum+ex),scale/h*(ysum+ey),scale*(xx+exx),scale*(yy+eyy));for(int i=0;i<4;++i)if(!wp::isfinite(result[i]))return invalid();return result;'
        if kind==7:
            finish='wp::vec_t<5,T> result;result[0]=scale/h*(xsum+ex);result[1]=scale/h*(ysum+ey);result[2]=scale/(h*h)*(xx+exx);result[3]=scale/(h*h)*(xy+exy);result[4]=scale/(h*h)*(yy+eyy);for(int i=0;i<5;++i)if(!wp::isfinite(result[i]))return invalid();return result;'
        if precision=='float32' and kind==7:
            finish=finish.replace('scale/(h*h)', '(scale/(h*h))*derivative_scale')
        if precision=='float32' and support_power==4 and kind==7:
            finish=finish.replace('for(int i=0;i<5;', 'if(thin_cap_done){result[2]=thin_cap_result[0];result[3]=thin_cap_result[1];result[4]=thin_cap_result[2];}for(int i=0;i<5;')
        text=source.replace('@COLLECTED@',collected_source(precision))
        derivative=precision=='float32' and kind in (1,4,7)
        text=text.replace('@DERIVATIVE_PROFILE@',derivative_profile if derivative and support_power==8 else ordinary_profile if derivative else '')
        positive_trace=precision=='float32' and kind==4 and support_power==4
        # On a fully supported straight edge, the radial normal projection
        # is its signed height times W'/r = -20 (1-r)^3. Clipped and thin
        # triangles retain the existing Cartesian/thin-cap Hessian trace.
        selection='constexpr bool direct_trace=false;'
        integral=''
        edge=''
        if positive_trace:
            selection=r'''bool direct_trace=!thin&&radial[0]==T(1)&&radial[1]==T(4)&&radial[2]==T(0)&&radial[3]==T(0)&&
    wp::max(fma(ax,ax,ay*ay),wp::max(fma(bx,bx,by*by),fma(cx,cx,cy*cy)))<=T(1);'''
            integral=radial_interval('positive_interval','wp::vec_t<4,T>(T(1),T(0),T(0),T(0))')
            edge='if(direct_trace){add(edge_sign*height*positive_interval(lower,upper,c2),xsum,ex);continue;}'
        elif derivative and support_power==8:
            integral=radial_interval('derivative_interval','derivative_profile')
        text=text.replace('@TRACE_SELECTION@',selection).replace('@TRACE_EDGE@',edge)
        text=text.replace('@NORMALIZED_INTERVAL@',integral)
        text=text.replace('@DERIVATIVE_INTERVAL@',normalized_e if derivative and support_power==8 else ordinary_e)
        text=text.replace('@DERIVATIVE_SCALE@','scale*=derivative_scale;' if derivative and kind in (1,4) else '')
        text=text.replace('@THIN_SOURCE@',thin_cap_source().replace('@THIN_RETURN@','if(thin_cap_done)return thin_cap_result;' if kind==1 else 'if(thin_cap_done){T value=thin_cap_result[0]+thin_cap_result[2];return wp::isfinite(value)?value:invalid();}' if kind==4 else '') if derivative and support_power==4 else '')
        text=text.replace('@THIN_FLAG@','thin_cap_done' if derivative and support_power==4 else 'false')
        text=text.replace('@REFERENCE_SOURCE@',polynomial_reference_source() if derivative else '')
        text=text.replace('@REFERENCE_FINISH@',reference_finish if derivative else '')
        text=text.replace('@CARTESIAN@',cartesian_gradient_source() if derivative else '')
        discriminant='T disc=fma(bb,bb,-aa*cc);'
        if support_power in (4,6):
            discriminant=r'''// The supporting-line chart clips a complete chord directly.
        // Avoid subtracting the long-edge quadratic products for its intersections.
        bool full_chord=ra>=T(1)&&rb>=T(1)&&bb<T(0)&&bb>-aa;
        T disc=full_chord?T(-1):fma(bb,bb,-aa*cc);'''
        text=text.replace('@CARTESIAN_PATH@',cartesian_path.replace('@DISCRIMINANT@',discriminant) if derivative else '')
        text=text.replace('@KERNEL_DIFFERENCE@',positive_difference if derivative else ordinary_difference)
        text=text.replace('@MIXED_FLUX@',mixed_flux if precision=='float32' else 'fma(ty,fy,-tx*fx)')
        if precision=='float32' and kind==4:
            finish='T value=T(0),error=T(0);add(xx,value,error);add(exx,value,error);add(yy,value,error);add(eyy,value,error);T result=scale*(value+error);return wp::isfinite(result)?result:invalid();'
            if positive_trace:
                finish='if(direct_trace){T result=(T(-20)*scale)*(xsum+ex);return wp::isfinite(result)?result:invalid();}'+finish
        for key,value in dict(SCALAR='float' if precision=='float32' else 'double',FMA='::fmaf' if precision=='float32' else '::fma',M=support_power if power is None else power,ORIGINAL_M=support_power,KIND=kind,RETURN_TYPE=returns,FINISH=finish,THIN_LIMIT='0.00034526698300124393' if precision=='float32' else '1.4901161193847656e-8').items():text=text.replace('@'+key+'@',str(value))
        return text

    @wp.func_native(body(0))
    def gradient_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->vec: ...
    @wp.func_native(body(1))
    def hessian_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->hessian_type: ...
    @wp.func_native(body(2))
    def moment_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->vec: ...
    @wp.func_native(body(3))
    def hydro_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->vec: ...
    @wp.func_native(body(4))
    def laplacian_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->real: ...

    @wp.func_native(body(5))
    def covariance_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->four: ...
    @wp.func_native(body(6))
    def pressure_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->four: ...

    @wp.func_native(body(7))
    def jet_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->five: ...

    @wp.func_native(body(0,1))
    def cone_boundary(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real)->vec: ...

    @wp.func
    def cone_gradient(a:vec,b:vec,c:vec,q:vec,h:real):
        return cone_boundary(a,b,c,q,h,vec(real(0.)),polynomial(real(1.),real(0.),real(0.),real(0.)),real(0.95492965855137201461330258023509))

    @wp.func
    def gradient(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return gradient_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)
    @wp.func
    def hessian(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return hessian_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)
    @wp.func
    def first_moment(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return moment_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)
    @wp.func
    def first_gradient(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real):
        return direction*api.integral(a,b,c,q,h,radial,normalization)+hydro_boundary(a,b,c,q,h,direction,radial,normalization)
    @wp.func
    def covariance(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        # One edge traversal and one scalar area integral serve all four
        # requested matrix components; no duplicate endpoint evaluations.
        flux=covariance_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)
        integral=api.integral(a,b,c,q,h,radial,normalization)
        return matrix(integral+flux[0],flux[1],flux[2],integral+flux[3])
    @wp.func
    def pressure_terms(a:vec,b:vec,c:vec,q:vec,h:real,direction:vec,radial:polynomial,normalization:real):
        if wp.static(precision=='float32' and support_power==6):
            # C4 needs componentwise covariance before the affine contraction
            # to retain a cancelling body couple. These small results are local.
            G=gradient(a,b,c,q,h,radial,normalization)
            C=covariance(a,b,c,q,h,radial,normalization)
            action=vec(direction[0]*C[0,0]+direction[1]*C[1,0],direction[0]*C[0,1]+direction[1]*C[1,1])
            return G,action
        else:
            # Qualified cheaper profiles share their live directional endpoint
            # contraction. No precision conversion or runtime selector.
            flux=pressure_boundary(a,b,c,q,h,direction,radial,normalization)
            action=direction*api.integral(a,b,c,q,h,radial,normalization)+vec(flux[2],flux[3])
            return vec(flux[0],flux[1]),action
    @wp.func
    def laplacian(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        return laplacian_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)

    @wp.func
    def jet(a:vec,b:vec,c:vec,q:vec,h:real,radial:polynomial,normalization:real):
        boundary=jet_boundary(a,b,c,q,h,vec(real(0.)),radial,normalization)
        return six(api.integral(a,b,c,q,h,radial,normalization),boundary[0],boundary[1],boundary[2],boundary[3],boundary[4])

    return SimpleNamespace(integral=api.integral,gradient=gradient,hessian=hessian,laplacian=laplacian,jet=jet,
                           first_moment=first_moment,first_gradient=first_gradient,covariance=covariance,pressure_terms=pressure_terms,cone_gradient=cone_gradient,
                           real=real,vec=vec,polynomial=polynomial,matrix=matrix,hessian_type=hessian_type)
