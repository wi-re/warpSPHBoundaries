#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_CONTACT_HD __host__ __device__
#else
#define B_CONTACT_HD
#endif
namespace boundary_native {
struct ContactArgs {
 const int32_t *start,*perm,*pe,*cand,*edges;const double *pos,*sup,*ind,*verts,*vec,*R;double *out;
 int64_t N,body;double al;bool direction;
 B_CONTACT_HD static double wrap(double a){double r=a+3.1415926535897932384626433832795;return r-6.283185307179586476925286766559*floor(r/6.283185307179586476925286766559)-3.1415926535897932384626433832795;}
 B_CONTACT_HD static double deficit(double l,double h,double z,double H,double be,double pn){
  double m=.5*(l+h),k=floor((m-pn)/6.283185307179586476925286766559+.5);
  double lo=fmax(l,pn+6.283185307179586476925286766559*k-be),hi=fmin(h,pn+6.283185307179586476925286766559*k+be);
  return lo<hi?.5*H*H*(hi-lo)-.5*z*z*(tan(hi-pn)-tan(lo-pn)):0.;
 }
 B_CONTACT_HD void cone(int64_t row)const{
  int q=cand[row];double H=sup[row],px=pos[2*row],py=pos[2*row+1];
  double th=atan2(-R[2]*vec[2*q]+R[0]*vec[2*q+1],R[0]*vec[2*q]+R[2]*vec[2*q+1]);
  constexpr double pi=3.1415926535897932384626433832795,two_pi=6.283185307179586476925286766559;
  bool wedge_on=al<pi;double a_wedge=0.,a_full=0.;
  for(int i=start[row];i<start[row+1];++i){int e=pe[perm[i]];if(e<0)continue;int v0=edges[2*e],v1=edges[2*e+1];
   double Ax=verts[2*v0]-px,Ay=verts[2*v0+1]-py,Bx=verts[2*v1]-px,By=verts[2*v1+1]-py;
   double cr=Ax*By-Ay*Bx,L=sqrt((Bx-Ax)*(Bx-Ax)+(By-Ay)*(By-Ay));
   if(L>0.&&fabs(cr)>=1e-300){double s=cr<0.?-1.:1.,z=fabs(cr)/L;
    if(z<H){double pa=atan2(Ay,Ax),dphi=wrap(atan2(By,Bx)-pa),lo=pa,hi=pa+dphi;
     if(dphi<0.){lo=pa+dphi;hi=pa;}
     double dx=(Bx-Ax)/L,dy=(By-Ay)/L,t=Ax*dx+Ay*dy,pn=lo+wrap(atan2(Ay-t*dy,Ax-t*dx)-lo),be=acos(z/H);
     a_full+=s*deficit(lo,hi,z,H,be,pn);
     if(wedge_on){double c=lo+wrap(th-lo);for(int kk=-1;kk<2;++kk){double w0=c+two_pi*double(kk)-al,w1=c+two_pi*double(kk)+al,l=fmax(lo,w0),h=fmin(hi,w1);if(l<h)a_wedge+=s*deficit(l,h,z,H,be,pn);}}
     else a_wedge+=s*deficit(lo,hi,z,H,be,pn);
    }
   }
  }
  double w=wedge_on?2.*al:two_pi;out[q]=out[q]+.5*H*H*w*ind[row]-a_wedge;out[N+q]=out[N+q]+.5*H*H*two_pi*ind[row]-a_full;
 }
 B_CONTACT_HD void extreme(int64_t row)const{
  int q=cand[row];double H=sup[row],px=pos[2*row],py=pos[2*row+1],wx=vec[body*N*2+2*q],wy=vec[body*N*2+2*q+1];
  double bx=R[0]*wx+R[2]*wy,by=-R[2]*wx+R[0]*wy,nb=sqrt(bx*bx+by*by);
  if(nb>0.){bx/=nb;by/=nb;double best=ind[row]>.5?1.:0.;
   for(int i=start[row];i<start[row+1];++i){int e=pe[perm[i]];if(e<0)continue;int v0=edges[2*e],v1=edges[2*e+1];
    double Ax=verts[2*v0]-px,Ay=verts[2*v0+1]-py,Dx=verts[2*v1]-px-Ax,Dy=verts[2*v1+1]-py-Ay,a=Dx*Dx+Dy*Dy;
    if(a>0.){double bq=Ax*Dx+Ay*Dy,disc=bq*bq-a*(Ax*Ax+Ay*Ay-H*H);
     if(disc>0.){double sq=sqrt(disc),t0=fmax(0.,(-bq-sq)/a),t1=fmin(1.,(-bq+sq)/a);
      if(t0<t1){double f=0.,crd=Dx*by-Dy*bx;if(fabs(crd)>0.){double ts=-(Ax*by-Ay*bx)/crd;if(ts>=t0&&ts<=t1)f=1.;}
       if(f<1.)for(int k=0;k<2;++k){double t=k==1?t1:t0,rx=Ax+t*Dx,ry=Ay+t*Dy,rr=sqrt(rx*rx+ry*ry);if(rr>0.)f=fmax(f,fabs(rx*bx+ry*by)/rr);}best=fmax(best,f);
      }
     }
    }
   }
   out[body*N+q]=fmax(out[body*N+q],best);
  }
 }
 B_CONTACT_HD void operator()(int64_t row)const{if(direction)extreme(row);else cone(row);}
};
}
