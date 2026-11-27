#pragma once
#include <cmath>
#ifdef __CUDACC__
#define EDGE_AD_HD __host__ __device__
#else
#define EDGE_AD_HD
#endif
namespace boundary_native {
// First derivatives of one selected edge branch. The coordinates are
// (query x,y; support; first vertex x,y; second vertex x,y).
template<class T> struct EdgeDual {
 T value, d[7];
 EDGE_AD_HD EdgeDual(T v=0):value(v),d{}{}
 EDGE_AD_HD EdgeDual operator-()const{EdgeDual r(-value);for(int k=0;k<7;++k)r.d[k]=-d[k];return r;}
 EDGE_AD_HD EdgeDual& operator+=(EdgeDual b){value+=b.value;for(int k=0;k<7;++k)d[k]+=b.d[k];return *this;}
 EDGE_AD_HD EdgeDual& operator*=(EdgeDual b){*this=*this*b;return *this;}
 EDGE_AD_HD friend EdgeDual operator+(EdgeDual a,EdgeDual b){return a+=b;}
 EDGE_AD_HD friend EdgeDual operator-(EdgeDual a,EdgeDual b){return a+(-b);}
 EDGE_AD_HD friend EdgeDual operator*(EdgeDual a,EdgeDual b){EdgeDual r(a.value*b.value);for(int k=0;k<7;++k)r.d[k]=a.d[k]*b.value+a.value*b.d[k];return r;}
 EDGE_AD_HD friend EdgeDual operator/(EdgeDual a,EdgeDual b){EdgeDual r(a.value/b.value);for(int k=0;k<7;++k)r.d[k]=(a.d[k]-r.value*b.d[k])/b.value;return r;}
 EDGE_AD_HD friend bool operator<(EdgeDual a,EdgeDual b){return a.value<b.value;}
 EDGE_AD_HD friend bool operator>(EdgeDual a,EdgeDual b){return a.value>b.value;}
 EDGE_AD_HD friend bool operator==(EdgeDual a,EdgeDual b){return a.value==b.value;}
 EDGE_AD_HD friend bool operator!=(EdgeDual a,EdgeDual b){return a.value!=b.value;}
 EDGE_AD_HD friend EdgeDual sqrt(EdgeDual a){EdgeDual r(::sqrt(a.value));for(int k=0;k<7;++k)r.d[k]=a.d[k]/(T(2)*r.value);return r;}
 EDGE_AD_HD friend EdgeDual log(EdgeDual a){EdgeDual r(::log(a.value));for(int k=0;k<7;++k)r.d[k]=a.d[k]/a.value;return r;}
 EDGE_AD_HD friend EdgeDual pow(EdgeDual a,EdgeDual b){EdgeDual r(::pow(a.value,b.value));for(int k=0;k<7;++k){
  // Exponents in edge plans are constant nonnegative integers. In particular
  // x^0 has zero derivative at x=0; never evaluate 0*pow(0,-1).
  r.d[k]=(b.value==T(0)?T(0):b.value*::pow(a.value,b.value-T(1))*a.d[k]);
 }return r;}
 EDGE_AD_HD friend EdgeDual atan2(EdgeDual y,EdgeDual x){EdgeDual r(::atan2(y.value,x.value));T den=x.value*x.value+y.value*y.value;for(int k=0;k<7;++k)r.d[k]=(x.value*y.d[k]-y.value*x.d[k])/den;return r;}
};
template<class T> EDGE_AD_HD EdgeDual<T> edge_seed(T value,int k){EdgeDual<T> r(value);r.d[k]=1;return r;}
// Partial specialization through a helper keeps the unchanged primal cheap.
template<class S> struct EdgeSeed {template<class T> EDGE_AD_HD static S make(T v,int){return S(v);}};
template<class T> struct EdgeSeed<EdgeDual<T>> {EDGE_AD_HD static EdgeDual<T> make(T v,int k){return edge_seed(v,k);}};
template<class T> EDGE_AD_HD bool nonzero(T value){return value!=T(0);}
template<class T> EDGE_AD_HD bool nonzero(EdgeDual<T> value){if(value.value!=T(0))return true;for(int k=0;k<7;++k)if(value.d[k]!=T(0))return true;return false;}
template<class T> EDGE_AD_HD void store(T* out,T*,int64_t i,T value){out[i]=value;}
template<class T> EDGE_AD_HD void store(T* out,T* jac,int64_t i,EdgeDual<T> value){out[i]=value.value;for(int k=0;k<7;++k)jac[7*i+k]=value.d[k];}
// Preserve separately rounded cross products in the dual's primal component.
template<class T> EDGE_AD_HD EdgeDual<T> cross(EdgeDual<T> ax,EdgeDual<T> ay,EdgeDual<T> bx,EdgeDual<T> by){
 EdgeDual<T> r=ax*by-ay*bx;
#ifdef __CUDA_ARCH__
 if constexpr(sizeof(T)==4)r.value=__fsub_rn(__fmul_rn(ax.value,by.value),__fmul_rn(ay.value,bx.value));
 else r.value=__dsub_rn(__dmul_rn(ax.value,by.value),__dmul_rn(ay.value,bx.value));
#else
 volatile T left=ax.value*by.value,right=ay.value*bx.value;r.value=left-right;
#endif
 return r;
}
}
