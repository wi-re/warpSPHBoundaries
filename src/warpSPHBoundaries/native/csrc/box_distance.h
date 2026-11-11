#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define BOX_HD __host__ __device__
#else
#define BOX_HD
#endif
namespace boundary_native {
// Selected first derivatives: query[2], center[2], cos/sin[2], lo/hi[4].
struct BoxDual {
 float v,d[10];
 BOX_HD BoxDual(float value=0):v(value),d{}{}
 BOX_HD BoxDual operator-()const{BoxDual r(-v);for(int k=0;k<10;++k)r.d[k]=-d[k];return r;}
 BOX_HD friend BoxDual operator+(BoxDual a,BoxDual b){BoxDual r(a.v+b.v);for(int k=0;k<10;++k)r.d[k]=a.d[k]+b.d[k];return r;}
 BOX_HD friend BoxDual operator-(BoxDual a,BoxDual b){return a+(-b);}
 BOX_HD friend BoxDual operator*(BoxDual a,BoxDual b){BoxDual r(a.v*b.v);for(int k=0;k<10;++k)r.d[k]=a.d[k]*b.v+a.v*b.d[k];return r;}
 BOX_HD friend BoxDual operator/(BoxDual a,BoxDual b){BoxDual r(a.v/b.v);for(int k=0;k<10;++k)r.d[k]=(a.d[k]-r.v*b.d[k])/b.v;return r;}
};
BOX_HD inline float val(float a){return a;}
BOX_HD inline float val(BoxDual a){return a.v;}
template<class S> BOX_HD S seed(float a,int k){S r(a);return r;}
template<> BOX_HD inline BoxDual seed<BoxDual>(float a,int k){BoxDual r(a);r.d[k]=1.f;return r;}
BOX_HD inline float radius(float x,float y){
 float ax=::fabsf(x),ay=::fabsf(y),scale=ax>ay?ax:ay;
 if(scale==0.f)return 0.f;
 float sx=x/scale,sy=y/scale;
 return scale*::sqrtf(sx*sx+sy*sy);
}
BOX_HD inline BoxDual radius(BoxDual x,BoxDual y){
 BoxDual r(radius(x.v,y.v));float ax=::fabsf(x.v),ay=::fabsf(y.v),scale=ax>ay?ax:ay;
 if(scale>0.f){
  // Normalize before the final scale multiplication: a subnormal rounded
  // distance can lose significant digits even though its unit direction is
  // ordinary FP32. This also avoids squaring tiny coordinates.
  float sx=x.v/scale,sy=y.v/scale,length=::sqrtf(sx*sx+sy*sy);
  float nx=sx/length,ny=sy/length;
  for(int k=0;k<10;++k)r.d[k]=nx*x.d[k]+ny*y.d[k];
 }
 return r;
}
BOX_HD inline float absolute(float x){return ::fabsf(x);}
BOX_HD inline BoxDual absolute(BoxDual x){if(x.v>0.f)return x;if(x.v<0.f)return -x;return BoxDual(0.f);}
BOX_HD inline float maximum(float a,float b){return a>b?a:b;}
BOX_HD inline float minimum(float a,float b){return a<b?a:b;}
BOX_HD inline BoxDual maximum(BoxDual a,BoxDual b){if(a.v>b.v)return a;if(a.v<b.v)return b;BoxDual r(a.v);for(int k=0;k<10;++k)r.d[k]=(a.d[k]+b.d[k])*.5f;return r;}
BOX_HD inline BoxDual minimum(BoxDual a,BoxDual b){return -maximum(-a,-b);}
template<class S> BOX_HD void box_value(const float* x,const float* g,bool outside,S (&out)[3]){
 S px=seed<S>(x[0],0),py=seed<S>(x[1],1),cx=seed<S>(g[0],2),cy=seed<S>(g[1],3),c=seed<S>(g[2],4),s=seed<S>(g[3],5);
 S dx=px-cx,dy=py-cy,lx=dx*c+dy*s,ly=dy*c-dx*s;
 S lo0=seed<S>(g[4],6),lo1=seed<S>(g[5],7),hi0=seed<S>(g[6],8),hi1=seed<S>(g[7],9);
 S r0=lx-(lo0+hi0)*S(.5f),r1=ly-(lo1+hi1)*S(.5f);
 S q0=absolute(r0)-(hi0-lo0)*S(.5f),q1=absolute(r1)-(hi1-lo1)*S(.5f);
 // clamp includes its boundary derivative; max(dim) selects the first tie.
 S p0=val(q0)<0.f?S(0.f):q0,p1=val(q1)<0.f?S(0.f):q1;
 S qmax=val(q1)>val(q0)?q1:q0;
 S sd=radius(p0,p1)+(val(qmax)>0.f?S(0.f):qmax);
 bool axis=val(q1)>val(q0);float sign=val(axis?r1:r0)>=0.f?1.f:-1.f;
 S nx(axis?0.f:sign),ny(axis?sign:0.f);
 if(!outside){
  S ux=lx-minimum(maximum(lx,lo0),hi0),uy=ly-minimum(maximum(ly,lo1),hi1),dn=radius(ux,uy);
  if(val(dn)>1e-12f){nx=ux/dn;ny=uy/dn;}
 }else{sd=-sd;nx=-nx;ny=-ny;}
 out[0]=sd;out[1]=nx*c-ny*s;out[2]=nx*s+ny*c;
}
BOX_HD inline void write(float* out,float*,int64_t i,float a){out[i]=a;}
BOX_HD inline void write(float* out,float* jac,int64_t i,BoxDual a){out[i]=a.v;for(int k=0;k<10;++k)jac[10*i+k]=a.d[k];}
template<class S> struct BoxDistanceArgs {
 const float *x,*geometry;const bool *outside;float *out,*jac;int64_t *selected;int64_t boxes;
 BOX_HD void operator()(int64_t i)const{
  float best=INFINITY;int64_t chosen=-1;S result[3]={S(INFINITY),S(0.f),S(0.f)};
  for(int64_t k=0;k<boxes;++k){S candidate[3];box_value<S>(x+2*i,geometry+8*k,outside[k],candidate);if(val(candidate[0])<best){best=val(candidate[0]);chosen=k;for(int j=0;j<3;++j)result[j]=candidate[j];}}
  selected[i]=chosen;for(int j=0;j<3;++j)write(out,jac,3*i+j,result[j]);
 }
};
}
