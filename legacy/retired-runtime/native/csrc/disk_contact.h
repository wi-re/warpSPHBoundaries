#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_DC_HD __host__ __device__
#else
#define B_DC_HD
#endif
namespace boundary_native {
struct DiskContactArgs {
 const int32_t *slots,*cand;const double *pos,*sup,*centres,*radii,*vec,*R;double *tmp;int64_t K,base;double al;bool direction;
 B_DC_HD static double clamp(double x,double a,double b){return fmin(fmax(x,a),b);}
 B_DC_HD static double wrap(double a){constexpr double pi=3.1415926535897932384626433832795,two=6.283185307179586476925286766559;double r=a+pi;return r-two*floor(r/two)-pi;}
 B_DC_HD static double cum(double D,double R,double psi){
  double a1=-1.,a2=-1.;if(D>R)a1=asin(fmin(R/D,1.));if(D>1e-12){double arg=(D*D+1.-R*R)/(2.*D);if(fabs(arg)<=1.)a2=acos(arg);}
  double c1=-1.,c2=-1.;if(a1>0.&&a1<psi)c1=a1;if(a2>0.&&a2<psi)c2=a2;if(c1>0.&&c2>0.&&c2<c1){double t=c1;c1=c2;c2=t;}if(c1<0.){c1=c2;c2=-1.;}
  double total=0.,lo=0.;
  for(int k=0;k<3;++k){double hi=psi;
   if(k==0&&c1>0.)hi=c1;
   else if(k==1){if(c1>0.&&c2>0.){lo=c1;hi=c2;}else if(c1>0.)lo=c1;else continue;}
   else if(k==2){if(c2>0.)lo=c2;else continue;}
   if(hi>lo){double m=.5*(lo+hi),sm=D*sin(m);if(fabs(sm)<R){double q=sqrt(R*R-sm*sm),t1=D*cos(m)-q,t2=D*cos(m)+q;
    if(t2>0.){double seg_hi=0.;if(t2>=1.)seg_hi=hi-lo;
     else{double sa=clamp(D*sin(lo),-R,R),sb=clamp(D*sin(hi),-R,R);
      double fa=R*R*lo+.5*D*D*sin(2.*lo)+(sa*sqrt(fmax(R*R-sa*sa,0.))+R*R*asin(sa/R));
      double fb=R*R*hi+.5*D*D*sin(2.*hi)+(sb*sqrt(fmax(R*R-sb*sb,0.))+R*R*asin(sb/R));seg_hi=fb-fa;
     }
     double seg_lo=0.;if(t1>=1.)seg_lo=hi-lo;
     else if(t1>0.){double sa=clamp(D*sin(lo),-R,R),sb=clamp(D*sin(hi),-R,R);
      double fa=R*R*lo+.5*D*D*sin(2.*lo)-(sa*sqrt(fmax(R*R-sa*sa,0.))+R*R*asin(sa/R));
      double fb=R*R*hi+.5*D*D*sin(2.*hi)-(sb*sqrt(fmax(R*R-sb*sb,0.))+R*R*asin(sb/R));seg_lo=fb-fa;
     }total+=.5*(seg_hi-seg_lo);
    }
   }}
  }return total;
 }
 B_DC_HD static double cum_any(double D,double R,double psi){constexpr double pi=3.1415926535897932384626433832795,two=6.283185307179586476925286766559;double p=wrap(psi),k=floor((psi-p)/two+.5),v=cum(D,R,fabs(p));if(p<0.)v=-v;if(k!=0.)v=v+k*2.*cum(D,R,pi);return v;}
 B_DC_HD void cone(int64_t tid)const{
  int64_t slot=tid/3,part=tid-slot*3,row=slot/K;int m=slots[slot];if(m<0)return;int q=cand[row];double H=sup[row],cx=centres[2*m]-pos[2*row],cy=centres[2*m+1]-pos[2*row+1],D=sqrt(cx*cx+cy*cy)/H,r=radii[m]/H;
  constexpr double pi=3.1415926535897932384626433832795;
  if(part==0)tmp[slot*3]=2.*cum(D,r,pi)*H*H;
  else if(al<pi){double th=atan2(-R[2]*vec[2*q]+R[0]*vec[2*q+1],R[0]*vec[2*q]+R[2]*vec[2*q+1]),g=wrap(th-atan2(cy,cx));tmp[slot*3+part]=cum_any(D,r,part==1?g+al:g-al)*H*H;}
 }
 B_DC_HD void extreme(int64_t slot)const{
  int m=slots[slot];if(m<0)return;int64_t row=slot/K;int q=cand[row];double H=sup[row],wx=vec[base+2*q],wy=vec[base+2*q+1],bx=R[0]*wx+R[2]*wy,by=-R[2]*wx+R[0]*wy,nb=sqrt(bx*bx+by*by);
  if(nb>0.){double cx=centres[2*m]-pos[2*row],cy=centres[2*m+1]-pos[2*row+1],d=sqrt(cx*cx+cy*cy),rad=radii[m],f=0.;
   if(d<=rad)f=1.;else if(d-rad<H){double beta=d*d-rad*rad<=H*H?asin(fmin(rad/d,1.)):acos(clamp((d*d+H*H-rad*rad)/(2.*d*H),-1.,1.));double cs=fabs(cx*bx+cy*by)/(d*nb),psi=acos(fmin(cs,1.));f=psi<=beta?1.:cos(psi-beta);}
   tmp[slot]=f;
  }
 }
 B_DC_HD void operator()(int64_t i)const{if(direction)extreme(i);else cone(i);}
};
}
