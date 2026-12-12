// Seed the GenCase particle file with the steady Taylor–Green velocity and
// the density obtained by inverting the DualSPHysics Tait equation.
#include "JBinaryData.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

int main(int argc, char** argv){
  if(argc!=4)return 2;
  const std::string variant=argv[3];
  if(variant!="green" && variant!="periodic")return 2;
  const bool periodic=variant=="periodic";
  JBinaryData data;
  data.LoadFile(argv[1]);
  JBinaryData* part=data.GetItem(size_t(0));
  auto* ids=part->GetArray("Idp");
  auto* positions=part->GetArray("Posd");
  auto* velocity=part->GetArray("Vel");
  auto* density=part->GetArray("Rhop");
  if(!ids||!velocity||!density)return 3;
  auto* positions_f32=part->GetArray("Pos");
  if(!positions&&!positions_f32)return 4;
  const auto count=ids->GetCount();
  const auto* id=static_cast<const unsigned*>(ids->GetPointer());
  const auto* pd=positions?static_cast<const tdouble3*>(positions->GetPointer()):nullptr;
  const auto* pf=positions_f32?static_cast<const tfloat3*>(positions_f32->GetPointer()):nullptr;
  auto* v=const_cast<tfloat3*>(static_cast<const tfloat3*>(velocity->GetPointer()));
  auto* rho=const_cast<float*>(static_cast<const float*>(density->GetPointer()));
  const auto fixed=data.GetvUllong("CaseNfixed");
  const double pi=std::acos(-1.0);
  unsigned changed=0;
  for(size_t i=0;i<count;++i){
    if(id[i]<fixed)continue;
    const double k=periodic?1.:pi;
    const double phase=periodic?pi/2.:0.;
    const double x=(pd?pd[i].x:pf[i].x)*k+phase;
    const double z=(pd?pd[i].z:pf[i].z)*k+phase;
    v[i]=TFloat3(std::cos(x)*std::sin(z),0,-std::sin(x)*std::cos(z));
    const double p=-.25*(std::cos(2*x)+std::cos(2*z));
    rho[i]=periodic?1.:std::pow(1+7*p/400,1.0/7);
    ++changed;
  }
  if(changed!=(periodic?65536:4096))return 5;
  data.SaveFile(argv[2]);
  std::cout<<"Initialized "<<changed<<" Taylor–Green fluid particles\n";
}
