#pragma once
#include "material_control_vjp.h"
template<class G,bool Affine> static boundary_material_controls::Args<G,Affine> control_args(at::TensorList t,at::IntArrayRef x){
 return {t[0].const_data_ptr<G>(),t[1].const_data_ptr<double>(),t[2].const_data_ptr<double>(),t[3].const_data_ptr<double>(),t[4].const_data_ptr<double>(),t[5].const_data_ptr<double>(),t[6].const_data_ptr<int32_t>(),t[7].const_data_ptr<int32_t>(),t[8].const_data_ptr<int32_t>(),t[9].const_data_ptr<int32_t>(),t[10].const_data_ptr<int32_t>(),t[11].const_data_ptr<int32_t>(),t[12].const_data_ptr<int32_t>(),t[13].const_data_ptr<int32_t>(),t[14].const_data_ptr<int32_t>(),t[15].data_ptr<double>(),t[16].data_ptr<double>(),t[17].data_ptr<double>(),t[18].data_ptr<double>(),t[19].data_ptr<double>(),int(x[0]),int(x[1]),int(x[2]),int(x[11]),int(x[12]),int(x[13]),int(x[14]),int(t[0].size(1)),{int(x[3]),int(x[4]),int(x[5]),int(x[6])},{int(x[7]),int(x[8]),int(x[9]),int(x[10])}};
}
