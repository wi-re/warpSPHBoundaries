#pragma once
#include <cmath>
#include <cstdint>
#ifdef __CUDACC__
#define B_GENERAL_HD __host__ __device__
#define B_GENERAL_INLINE __forceinline__
#else
#define B_GENERAL_HD
#define B_GENERAL_INLINE inline __attribute__((always_inline))
#endif
namespace boundary_general {
template<class T> struct Vector3{T v[3];B_GENERAL_HD T operator[](int j)const{return v[j];}};
template<class T> struct Vector2{T v[2];B_GENERAL_HD Vector2(T h=0,T l=0):v{h,l}{} B_GENERAL_HD T operator[](int j)const{return v[j];}};
template<class T,int Rank> struct Array{T* data;int64_t shape[Rank],stride[Rank];};
template<class T,int Rank,class... I> B_GENERAL_HD B_GENERAL_INLINE T* address(Array<T,Rank> a,I... indices){int64_t idx[Rank]={int64_t(indices)...},offset=0;for(int j=0;j<Rank;++j)offset+=idx[j]*a.stride[j];return reinterpret_cast<T*>(reinterpret_cast<char*>(a.data)+offset);}
template<class T> B_GENERAL_HD B_GENERAL_INLINE void array_store(Array<T,2> a,int64_t row,int64_t col,T value){*address(a,row,col)=value;}
}
