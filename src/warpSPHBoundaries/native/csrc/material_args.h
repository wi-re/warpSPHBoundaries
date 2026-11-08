#pragma once
#include <ATen/ATen.h>
#include "material.h"
template<class T,bool Affine> static boundary_material::Args<T,Affine> material_args(at::TensorList t,at::IntArrayRef dims){return {t[0].const_data_ptr<T>(),t[1].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[7].const_data_ptr<T>(),t[8].const_data_ptr<T>(),t[9].const_data_ptr<T>(),t[10].data_ptr<T>(),t[11].data_ptr<T>(),t[12].data_ptr<T>(),t[13].data_ptr<T>(),t[14].data_ptr<T>(),t[2].const_data_ptr<int32_t>(),t[3].const_data_ptr<int32_t>(),t[4].const_data_ptr<int32_t>(),t[5].const_data_ptr<int32_t>(),int(dims[0]),int(dims[1]),int(dims[2]),{int(dims[3]),int(dims[4]),int(dims[5]),int(dims[6])},{int(dims[7]),int(dims[8]),int(dims[9]),int(dims[10])}};}
