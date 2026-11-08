#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_TRI_HD __host__ __device__
#else
#define B_TRI_HD
#endif
namespace boundary_native {
struct TriV2 {
 double x,y;
 B_TRI_HD TriV2 operator+(TriV2 b)const{return{x+b.x,y+b.y};}
 B_TRI_HD TriV2 operator-(TriV2 b)const{return{x-b.x,y-b.y};}
 B_TRI_HD TriV2 operator*(double s)const{return{x*s,y*s};}
 B_TRI_HD TriV2 operator/(double s)const{return{x/s,y/s};}
 B_TRI_HD double dot(TriV2 b)const{return x*b.x+y*b.y;}
 B_TRI_HD double length()const{return sqrt(dot(*this));}
};
struct TriV12 {double v[12]={};B_TRI_HD double& operator[](int i){return v[i];}B_TRI_HD double operator[](int i)const{return v[i];}};
struct TriangleArgs {
 const double *positions,*supports,*vertices,*radii,*ubR,*ubB,*origin,*gx,*gw,*plane;
 const int32_t *valid,*ubK;double *out,*estimate;int32_t *status;
 int order[3];int nr,nu,no,max_panels;double area2,sign,background,origin_hi,tolerance;
 B_TRI_HD static int add_cut(double* cuts,int n,double t){if(t>0.&&t<1.&&n<32)cuts[n++]=t;return n;}
 B_TRI_HD int cuts(double* values,int n,TriV2 a,TriV2 b)const{
  double bb=b.dot(b);if(bb>0.){double t=-a.dot(b)/bb;n=add_cut(values,n,t);TriV2 closest=a+b*t;double rr=closest.dot(closest);
   for(int j=0;j<nr;++j){double delta=(radii[j]*radii[j]-rr)/bb;if(delta>=0.){double root=sqrt(delta);n=add_cut(values,n,t-root);n=add_cut(values,n,t+root);}}}return n;
 }
 B_TRI_HD static void sort(double* values,int n){for(int i=1;i<n;++i){double key=values[i];int j=i-1;while(j>=0){if(values[j]<=key)break;values[j+1]=values[j];--j;}values[j+1]=key;}}
 B_TRI_HD TriV12 line(double u,TriV2 a,TriV2 b,TriV2 c,const TriV12& scales,int offset,int count)const{
  TriV2 start=a+b*u,direction=c*(1.-u);double cv[32]={};cv[1]=1.;int nc=cuts(cv,2,start,direction);sort(cv,nc);TriV12 result;
  for(int part=0;part<nc-1;++part){double lo=cv[part],hi=cv[part+1];if(hi>lo){for(int j=0;j<count;++j){
   double t=lo+(hi-lo)*gx[offset+j];TriV2 y=start+direction*t;double rad=y.length(),W=0.,dw=0.;
   for(int k=0;k<nu;++k)if(rad<ubR[k]){double z=ubR[k]-rad;W+=ubB[k]*pow(z,double(ubK[k]));if(ubK[k]>0)dw-=double(ubK[k])*ubB[k]*pow(z,double(ubK[k]-1));}
   double radial=-dw/fmax(rad,1e-300);
   if(origin[1]==0.&&rad<origin_hi){radial=0.;for(int kk=0;kk<no-2;++kk){int k=no-1-kk;radial=radial*rad-double(k)*origin[k];}}
   double Gx=radial*y.x,Gy=radial*y.y;
   double values[12]={W,y.x*W,y.y*W,Gx,Gy,y.x*Gx,y.x*Gy,y.y*Gx,y.y*Gy,y.x*y.x*W,y.x*y.y*W,y.y*y.y*W};
   double weight=(hi-lo)*gw[offset+j]*(1.-u)/3.1415926535897932384626433832795;
   for(int k=0;k<12;++k)result[k]+=weight*values[k]/scales[k];
  }}}return result;
 }
 B_TRI_HD TriV12 panel(double lo,double hi,TriV2 a,TriV2 b,TriV2 c,const TriV12& scales,int fine)const{
  TriV12 result;int offset=0,count=8,inner_offset=24,inner_count=32;if(fine!=0){offset=8;count=16;}if(fine<0){inner_offset=8;inner_count=16;}
  for(int j=0;j<count;++j){double u=lo+(hi-lo)*gx[offset+j];TriV12 value=line(u,a,b,c,scales,inner_offset,inner_count);for(int k=0;k<12;++k)result[k]+=(hi-lo)*gw[offset+j]*value[k];}return result;
 }
 B_TRI_HD TriV2 vertex(int i)const{return{vertices[2*i],vertices[2*i+1]};}
 B_TRI_HD void operator()(int64_t row)const{
  if(!valid[row])return;double h=supports[row];TriV2 v0=vertex(order[0]),v1=vertex(order[1]),v2=vertex(order[2]);TriV2 e0=v1-v0,e1=v2-v0;
  double longest2=fmax(e0.dot(e0),fmax(e1.dot(e1),(e1-e0).dot(e1-e0)));
  if(longest2>.02*.02*h*h&&area2>.01*longest2)return;
  status[row]=1;TriV2 position={positions[2*row],positions[2*row+1]},a=(v0-position)/h,b=e0/h,c=e1/h;
  double sx=fmax(fabs(a.x),fmax(fabs(a.x+b.x),fabs(a.x+c.x))),sy=fmax(fabs(a.y),fmax(fabs(a.y+b.y),fabs(a.y+c.y)));
  sx=fmax(sx,1e-150);sy=fmax(sy,1e-150);TriV12 scales={{1.,sx,sy,sx,sy,sx*sx,sx*sy,sy*sx,sy*sy,sx*sx,sx*sy,sy*sy}};
  double cv[32]={};cv[1]=1.;int nc=cuts(cv,2,a,b);nc=cuts(cv,nc,a+c,b-c);
  double bc=b.x*c.y-b.y*c.x,ac=a.x*c.y-a.y*c.x;
  if(bc!=0.){nc=add_cut(cv,nc,-ac/bc);for(int j=0;j<nr;++j)for(int s=0;s<2;++s){double sg=double(2*s-1);nc=add_cut(cv,nc,(sg*radii[j]*c.length()-ac)/bc);}}
  sort(cv,nc);TriV12 total,errors;int visited=0;
  for(int part=0;part<nc-1;++part){double stack_lo[64]={},stack_hi[64]={};stack_lo[0]=cv[part];stack_hi[0]=cv[part+1];int size=1;
   while(size>0){--size;double lo=stack_lo[size],hi=stack_hi[size];if(hi<=lo)continue;
    TriV12 fine=panel(lo,hi,a,b,c,scales,1),coarse=panel(lo,hi,a,b,c,scales,0);double err=0.,norm=0.;
    for(int k=0;k<12;++k){err=fmax(err,fabs(fine[k]-coarse[k]));norm=fmax(norm,fabs(fine[k]));}++visited;
    bool accept=err<=tolerance*(hi-lo+norm);
    if(!accept&&size<62&&visited<max_panels&&hi-lo>1e-14){double mid=.5*(lo+hi);stack_lo[size]=mid;stack_hi[size]=hi;stack_lo[size+1]=lo;stack_hi[size+1]=mid;size+=2;}
    else{if(!accept)status[row]=-1;TriV12 inner_coarse=panel(lo,hi,a,b,c,scales,-1);for(int k=0;k<12;++k){total[k]+=fine[k];errors[k]+=fabs(fine[k]-coarse[k])+fabs(fine[k]-inner_coarse[k]);}}
   }
  }
  double jac=area2/(h*h);for(int k=0;k<12;++k){out[row*12+k]=status[row]<0?NAN:background*plane[k]+sign*total[k]*scales[k]*jac;estimate[row*12+k]=errors[k]*scales[k]*jac;}
 }
};
}
