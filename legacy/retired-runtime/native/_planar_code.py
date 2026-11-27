"""Native support-clipping geometry around the qualified analytic DAG."""

CPP = r"""struct PlanarArgs {
 Args base;const Base *lower,*upper,*normals;Array<int32_t,2> indices;int width,face_count;
 B_GENERAL_HD void run(int64_t row)const {
  Base lo=lower[row],hi=upper[row];
  if(lo>=Base(1)||hi<=Base(-1)||lo>=hi){for(int j=0;j<width;++j)*address(base.work,row,j)=Pair(0);for(int64_t j=0;j<base.columns;++j)base.values[row*base.columns+j]=0;return;}
  Base n[3]={normals[3*row],normals[3*row+1],normals[3*row+2]},u[3]={0,0,0},v[3]={0,0,0};
  Base magnitude=PLANAR_SQRT(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);for(int j=0;j<3;++j)n[j]=n[j]/magnitude;
  if(base.plan.dimension==2){u[0]=n[1];u[1]=-n[0];}
  else {
   Base axis[3]={1,0,0};if(::fabs(n[1])<=::fabs(n[0])&&::fabs(n[1])<=::fabs(n[2])){axis[0]=0;axis[1]=1;}else if(::fabs(n[2])<=::fabs(n[0])){axis[0]=0;axis[2]=1;}
   u[0]=axis[1]*n[2]-axis[2]*n[1];u[1]=axis[2]*n[0]-axis[0]*n[2];u[2]=axis[0]*n[1]-axis[1]*n[0];
   magnitude=PLANAR_SQRT(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);for(int j=0;j<3;++j)u[j]=u[j]/magnitude;
   v[0]=n[1]*u[2]-n[2]*u[1];v[1]=n[2]*u[0]-n[0]*u[2];v[2]=n[0]*u[1]-n[1]*u[0];
  }
  for(int f=0;f<face_count;++f)for(int j=0;j<3;++j){int k=*address(indices,f,j);Base point[3];
   if(base.plan.dimension==2){Base tangent=(k==1||k==2)?Base(2):Base(-2),z=k>=2?hi:lo;for(int a=0;a<3;++a)point[a]=u[a]*tangent+n[a]*z;}
   else {Base z=k>=4?hi:lo;int corner=k>=4?k-4:k;Base x=(corner==1||corner==2)?Base(2):Base(-2),y=corner>=2?Base(2):Base(-2);
    for(int a=0;a<3;++a)point[a]=(u[a]*x+v[a]*y)+n[a]*z;
    if(k==8||k==9){z=k==8?lo:hi;for(int a=0;a<3;++a){point[a]=n[a]*z;if(z!=Base(0))point[a]=(point[a]+u[a]*Base(.25))+v[a]*Base(.5);}}
   }
   Vec3 vertex={{point[0],point[1],point[2]}};*address(base.facets,row*face_count+f,j)=vertex;
  }
  Vec3 zero={{0,0,0}};element(zero,Base(1),base.facets,row*face_count,(row+1)*face_count,base.plan,base.work,row);
  int start=base.plan.f.shape[0]+base.plan.b.shape[0]+base.plan.v.shape[0];
  for(int64_t c=0;c<base.columns;++c){Base scale=1;int degree=base.scales[c];for(int j=0;j<(degree<0?-degree:degree);++j)scale=scale*base.supports[row];if(degree<0)scale=Base(1)/scale;Base normalized=DS(*address(base.work,row,start+c)).value();base.values[row*base.columns+c]=normalized*scale;}
 }
};
"""

WRAPPER = r"""#ifdef WITH_CUDA
void general_cuda_planar(at::TensorList,at::IntArrayRef,at::TensorList);
#endif
static void planar_launch(at::TensorList t,at::IntArrayRef dims,at::TensorList g){
 TORCH_CHECK(t.size()==22&&dims.size()==3&&g.size()==4,"Invalid planar batch metadata");auto device=t[0].device();
 for(int k=0;k<22;++k){bool integer=k==2||k==3||k==4||k==9||k==10||k==11||k==12||k==14||k==16||k==18||k==19||k==20;TORCH_CHECK(t[k].device()==device&&t[k].is_contiguous()&&t[k].scalar_type()==(integer?at::kInt:DTYPE),"Invalid planar dtype/device/stride");}
 for(int k=0;k<4;++k)TORCH_CHECK(g[k].device()==device&&g[k].is_contiguous()&&g[k].scalar_type()==(k==3?at::kInt:DTYPE),"Invalid planar geometry dtype/device/stride");
 auto N=t[1].numel(),C=t[10].numel(),F=g[3].size(0);
 TORCH_CHECK((dims[0]==2||dims[0]==3)&&dims[1]==0&&dims[2]==1&&F==(dims[0]==2?4:16)&&g[0].numel()==N&&g[1].numel()==N&&g[2].dim()==2&&g[2].size(0)==N&&g[2].size(1)==3&&g[3].dim()==2&&g[3].size(1)==3&&t[5].dim()==3&&t[5].size(0)==N&&t[5].size(2)==2&&t[7].dim()==2&&t[7].size(0)==N&&t[7].size(1)==C&&t[8].dim()==3&&t[8].size(0)==N*F&&t[8].size(1)==3&&t[8].size(2)==3,"Invalid planar shapes");
 if(!N||!C)return;
 if(device.is_cuda()){
#ifdef WITH_CUDA
 general_cuda_planar(t,dims,g);
#else
 TORCH_CHECK(false,"Native planar extension built for CPU only");
#endif
 }else{TORCH_CHECK(device.is_cpu(),"Expected CPU/CUDA");auto op=planar_arguments(t,dims,g);at::parallel_for(0,N,1,[&](int64_t lo,int64_t hi){for(auto row=lo;row<hi;++row)op.run(row);});}
}
"""

GPU = r"""__global__ void planar_kernel(boundary_general::PlanarArgs op,int64_t N){int64_t row=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(row<N)op.run(row);}
void general_cuda_planar(at::TensorList t,at::IntArrayRef dims,at::TensorList g){const c10::cuda::CUDAGuard guard(t[0].device());auto N=t[1].numel();if(N&&t[7].numel())planar_kernel<<<(N+127)/128,128,0,at::cuda::getCurrentCUDAStream(t[0].get_device())>>>(planar_arguments(t,dims,g),N);C10_CUDA_KERNEL_LAUNCH_CHECK();}
"""

