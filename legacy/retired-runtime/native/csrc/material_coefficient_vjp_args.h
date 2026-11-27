#pragma once
#include "material_coefficient_vjp.h"
template<class T,bool Affine> static boundary_material_coefficient::Args<T,Affine> coefficient_args(at::TensorList t,at::IntArrayRef x){
 return {t[0].const_data_ptr<T>(),t[3].const_data_ptr<T>(),t[4].const_data_ptr<T>(),t[5].const_data_ptr<T>(),t[6].const_data_ptr<T>(),t[7].const_data_ptr<T>(),t[8].const_data_ptr<T>(),t[9].const_data_ptr<T>(),t[10].const_data_ptr<T>(),t[1].const_data_ptr<int32_t>(),t[2].const_data_ptr<int32_t>(),t[11].data_ptr<T>(),int(x[0]),int(x[1]),int(x[2]),{int(x[3]),int(x[4]),int(x[5]),int(x[6])},{int(x[7]),int(x[8]),int(x[9]),int(x[10])}};
}
