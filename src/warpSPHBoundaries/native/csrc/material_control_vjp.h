#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define B_CONTROL_HD __host__ __device__
#else
#define B_CONTROL_HD
#endif
namespace boundary_material_controls {
template<class G,bool Affine> struct Args{
 const G *gradient;const double *R,*U,*DU,*Rmap,*Umap;
 const int32_t *mr,*mdu,*mru,*mud,*mnr,*mrp,*mrpp,*mdup,*mnrp;
 double *dr,*du,*ddu,*rout,*uout;int d,C,A,AR,RA,UA,DA,F;int o[4],ao[4];
 B_CONTROL_HD double g(int64_t e,int a,int c)const{return double(gradient[(e*F+a)*C+c]);}
 B_CONTROL_HD void element(int64_t e)const{
  double *rbar=dr+e*RA*d*d,*ubar=du+e*UA*d,*vbar=ddu+e*DA*d;
  const double *r=R+e*RA*d*d,*u=U+e*UA*d,*v=DU+e*DA*d,*rn=Rmap+e*RA*AR,*n=Umap+e*UA*A;
  // Reverse Du, NDu, ZDu and the energy U.Du, all in local power coefficients.
  for(int a=0;a<DA;++a)for(int i=0;i<d;++i){double total=g(e,mdu[a],o[0]+i);
   for(int b=0;b<UA;++b){int ab=mud[b*DA+a];total+=u[b*d+i]*g(e,ab,o[3]);for(int k=0;k<A;++k)total+=n[b*A+k]*g(e,ab,o[2]+k*d+i);}
   if constexpr(Affine)for(int j=0;j<d;++j)total+=g(e,mdup[a*d+j],ao[2]+i*d+j);
   vbar[a*d+i]=total;
  }
  for(int b=0;b<UA;++b)for(int k=0;k<d;++k){double total=0;
   for(int a=0;a<DA;++a)total+=v[a*d+k]*g(e,mud[b*DA+a],o[3]);
   for(int a=0;a<RA;++a)for(int i=0;i<d;++i)total+=r[(a*d+i)*d+k]*vbar[mru[a*UA+b]*d+i];
   ubar[b*d+k]=total;
  }
  // Reverse D, ND, ZD, ZZD and NZD, plus the product Du=D.U.
  for(int a=0;a<RA;++a)for(int i=0;i<d;++i)for(int k=0;k<d;++k){double total=g(e,mr[a],i*d+k);
   for(int b=0;b<UA;++b){total+=vbar[mru[a*UA+b]*d+i]*u[b*d+k];
    for(int z=0;z<A;++z){double basis=n[b*A+z];total+=basis*g(e,mnr[b*RA+a],o[1]+(z*d+i)*d+k);
     if constexpr(Affine)for(int l=0;l<d;++l)total+=basis*g(e,mnrp[(b*RA+a)*d+l],ao[3]+((z*d+i)*d+k)*d+l);
    }
   }
   if constexpr(Affine)for(int j=0;j<d;++j){total+=g(e,mrp[a*d+j],ao[0]+(i*d+k)*d+j);for(int l=0;l<d;++l)total+=g(e,mrpp[(a*d+j)*d+l],ao[1]+((i*d+k)*d+j)*d+l);}
   rbar[(a*d+i)*d+k]=total;
  }
  // Resistance controls live in the symmetric matrix space.
  for(int z=0;z<AR;++z)for(int i=0;i<d;++i)for(int k=0;k<d;++k){double total=0;for(int a=0;a<RA;++a)total+=rn[a*AR+z]*(rbar[(a*d+i)*d+k]+rbar[(a*d+k)*d+i])*.5;rout[((e*AR+z)*d+i)*d+k]=total;}
  for(int z=0;z<A;++z)for(int i=0;i<d;++i){double total=0;for(int a=0;a<UA;++a)total+=n[a*A+z]*ubar[a*d+i];uout[(e*A+z)*d+i]=total;}
 }
};
}
