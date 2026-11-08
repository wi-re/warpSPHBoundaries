#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_SOLID_HD __host__ __device__
#else
#define B_SOLID_HD
#endif
namespace boundary_solid {
template<class T> struct Vector3 {T x,y,z;B_SOLID_HD T operator[](int i)const{return i==0?x:i==1?y:z;}};
struct Edge4 {int32_t a,b,c,d;B_SOLID_HD int operator[](int i)const{return i==0?a:i==1?b:i==2?c:d;}};
template<class T> struct Array3 {const T* data;int64_t width;};
template<class T> struct Matrix {T* data;int64_t width;};
template<class T> B_SOLID_HD Vector3<T> native_at(Array3<T> a,int64_t i,int64_t j){const T* p=a.data+3*(i*a.width+j);return {p[0],p[1],p[2]};}
template<class T> B_SOLID_HD T& native_at(Matrix<T> a,int64_t i,int64_t j){return a.data[i*a.width+j];}
B_SOLID_HD inline Edge4 native_at(const int32_t* a,int64_t i){a+=4*i;return {a[0],a[1],a[2],a[3]};}
template<class T> struct Geometry {Array3<T> data,data_low;const int32_t* edges;};
} // namespace boundary_solid
