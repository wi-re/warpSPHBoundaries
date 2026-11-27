#pragma once
#include "edge.h"
namespace boundary_native {
struct BoxArgs {
 const double *x,*h,*bounds,*phi,*phi1,*breaks;double *out;int degree,panels;int64_t rows;
 B_HD int panel(double x) const {int i=0;for(int j=1;j<panels;++j)if(x>=breaks[j])i=j;return i;}
 B_HD void basis(double x,double* v,double* d) const {
  double th=::acos(clamp(x,-1.,1.)),sth=::sin(th),dist=minimum(th,3.1415926535897932384626433832795-th);
  for(int k=0;k<=degree;++k){double kf=k,sg=(th>1.5707963267948966192313216916398&&k%2==0)?-1.:1.;
   double ratio=::sin(kf*th)/maximum(sth,1.e-300);
   if(dist<1.e-4)ratio=kf*(1.-(kf*kf-1.)*dist*dist/6.)*sg;
   v[k]=::cos(kf*th);d[k]=kf*ratio;
  }
 }
 B_HD void tensor(const double* coef,int a,int b,const double* u,const double* du,const double* v,const double* dv,double su,double sv,double* out) const {
  int n=degree+1;int64_t base=int64_t(a*panels+b)*n*n;double value=0,va=0,vb=0;
  for(int k=0;k<n;++k){double r0=0,r1=0;for(int l=0;l<n;++l){double c=coef[base+k*n+l];r0+=c*v[l];r1+=c*dv[l];}value+=u[k]*r0;va+=du[k]*r0;vb+=u[k]*r1;}
  out[0]=value;out[1]=su*va;out[2]=sv*vb;
 }
 B_HD void operator()(int64_t row) const {
  double* o=out+9*row;for(int k=0;k<9;++k)o[k]=0.;
  for(int c=0;c<4;++c){double a=(bounds[c==1||c==3?0:2]-x[2*row])/h[row],b=(bounds[c>=2?1:3]-x[2*row+1])/h[row];
   double ac=clamp(a,-1.,1.),bc=clamp(b,-1.,1.);int ia=panel(ac),ib=panel(bc);
   double wa=breaks[ia+1]-breaks[ia],wb=breaks[ib+1]-breaks[ib],ta=(2.*ac-(breaks[ia]+breaks[ia+1]))/wa,tb=(2.*bc-(breaks[ib]+breaks[ib+1]))/wb;
   double u[33],du[33],v[33],dv[33],ph[3],p1[3],p2[3];basis(ta,u,du);basis(tb,v,dv);
   tensor(phi,ia,ib,u,du,v,dv,2./wa,2./wb,ph);tensor(phi1,ia,ib,u,du,v,dv,2./wa,2./wb,p1);tensor(phi1,ib,ia,v,dv,u,du,2./wb,2./wa,p2);
   double sg=c==1||c==2?-1.:1.,ya=::fabs(a)<=1.?a:0.,yb=::fabs(b)<=1.?b:0.;
   o[0]+=sg*ph[0];o[1]+=sg*p1[0];o[2]+=sg*p2[0];o[3]-=sg*ph[1];o[4]-=sg*ph[2];
   o[5]-=sg*(ya*ph[1]-ph[0]);o[6]-=sg*p1[2];o[7]-=sg*p2[2];o[8]-=sg*(yb*ph[2]-ph[0]);
  }
 }
};
} // namespace boundary_native
