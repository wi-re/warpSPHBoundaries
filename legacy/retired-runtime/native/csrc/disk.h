#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_DISK_HD __host__ __device__
#else
#define B_DISK_HD
#endif
namespace boundary_native {
struct DiskSlotsArgs {
 const double *pos,*sup,*centres,*radii;const int32_t *valid,*start,*items;int32_t *out;double lo0,lo1,cell;int64_t nx,ny,K;
 B_DISK_HD void operator()(int64_t row)const{
  if(!valid[row])return;double px=pos[2*row],py=pos[2*row+1],h=sup[row];int64_t cx=int64_t(floor((px-lo0)/cell)),cy=int64_t(floor((py-lo1)/cell)),n=0;
  for(int dx=-1;dx<2;++dx)for(int dy=-1;dy<2;++dy){int64_t ix=cx+dx,iy=cy+dy;if(ix>=0&&ix<nx&&iy>=0&&iy<ny){int64_t cid=ix*ny+iy;for(int i=start[cid];i<start[cid+1];++i){int m=items[i];double ex=px-centres[2*m],ey=py-centres[2*m+1];if(sqrt(ex*ex+ey*ey)<h+radii[m]&&n<K)out[row*K+n++]=m;}}}
 }
};
template<class T> struct DiskArgs {
 const int32_t *q,*m,*offsets;const T *pos,*sup,*centres,*radii,*coef;T *tmp,*out;int G;int cfg[8];
 B_DISK_HD static T clamp(T x,T a,T b){return x<a?a:(x>b?b:x);}
 B_DISK_HD T panel(int base,int pa,int pb,int na,int nb,T a,T b,int ch)const{
  a=clamp(a,T(0),T(1));b=clamp(b,T(0),T(1));T af=a*T(pa),bf=b*T(pb);int i=int(af),j=int(bf);if(i>pa-1)i=pa-1;if(j>pb-1)j=pb-1;
  T ta=T(2)*(af-T(i))-T(1),tb=T(2)*(bf-T(j))-T(1),Ta[12]={},Tb[12]={};Ta[0]=T(1);Tb[0]=T(1);if(na>1)Ta[1]=ta;if(nb>1)Tb[1]=tb;
  for(int k=2;k<12;++k){if(k<na)Ta[k]=T(2)*ta*Ta[k-1]-Ta[k-2];if(k<nb)Tb[k]=T(2)*tb*Tb[k-1]-Tb[k-2];}
  T result=0;for(int p=0;p<na;++p){T acc=0;for(int q=0;q<nb;++q)acc+=Tb[q]*coef[base+(((i*pb+j)*na+p)*nb+q)*5+ch];result+=Ta[p]*acc;}return result;
 }
 B_DISK_HD T group(int off,T D,T R,int ch)const{
  if(D>=T(1)+R)return T(0);int pu=cfg[0],pR=cfg[1],nu=cfg[2],nR=cfg[3],size=pu*pR*nu*nR*5;
  if(R>T(1)){if(D<=R-T(1))return ch==0||ch==3||ch==4?T(1):T(0);return panel(off+6*size,cfg[4],cfg[5],cfg[6],cfg[7],(D-R+T(1))*T(.5),T(1)/R,ch);}
  T delta=D-R;int branch=R>T(.5)?1:0;T b1=0,b2=T(1)-T(2)*R;if(branch==1){b1=T(1)-T(2)*R;b2=T(0);}int k=2;T lo=b2,hi=T(1);
  if(delta<b1){k=0;lo=-R;hi=b1;}else if(delta<b2){k=1;lo=b1;hi=b2;}
  // Warp evaluates this literal quotient in FP32 before casting to real.
  // Preserve the established lookup coordinate in FP64 as well as FP32.
  T u=hi>lo?clamp((delta-lo)/(hi-lo),T(0),T(1)):T(0),w=T(2.0f/3.141592653589793f)*asin(sqrt(u)),rr=branch==1?T(2)*R-T(1):T(2)*R;
  return panel(off+(branch*3+k)*size,pu,pR,nu,nR,w,rr,ch)*R*R;
 }
 B_DISK_HD void lookup(int64_t tid)const{
  int64_t slot=tid/(G*5),rem=tid-slot*G*5;int g=rem/5,ch=rem-g*5,element=m[slot];if(element<0)return;int row=q[slot];T h=sup[row],yx=(centres[2*element]-pos[2*row])/h,yy=(centres[2*element+1]-pos[2*row+1])/h;
  tmp[slot*G*5+g*5+ch]=group(offsets[g],sqrt(yx*yx+yy*yy),radii[element]/h,ch);
 }
 B_DISK_HD void assemble(int64_t slot)const{
  int element=m[slot];if(element<0)return;int row=q[slot];T x=centres[2*element]-pos[2*row],y=centres[2*element+1]-pos[2*row+1],D=sqrt(x*x+y*y),cx=T(1),cy=T(0);if(D>T(1e-12)){cx=x/D;cy=y/D;}T tx=-cy,ty=cx;
  for(int g=0;g<G;++g){T* o=out+slot*G*9+g*9;const T* t=tmp+slot*G*5+g*5;o[0]=t[0];o[1]=t[1]*cx;o[2]=t[1]*cy;o[3]=t[2]*cx;o[4]=t[2]*cy;o[5]=t[3]*cx*cx+t[4]*tx*tx;o[6]=t[3]*cx*cy+t[4]*tx*ty;o[7]=t[3]*cx*cy+t[4]*tx*ty;o[8]=t[3]*cy*cy+t[4]*ty*ty;}
 }
};
}
