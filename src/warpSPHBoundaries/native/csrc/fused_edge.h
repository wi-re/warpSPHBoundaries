#pragma once
#include "edge.h"
#include <type_traits>
namespace boundary_native {
// Each term is independent; reduction retains edge-then-value channel order.
// Constants come from the same exact-rational EdgePlan compiler.
template<class T, class S=T> struct FusedEdgeArgs {
    const int64_t *q,*e,*edges; const T *x,*h,*vertices;
    const int32_t *rows,*cn,*start,*ids;
    const T *radii,*cc,*mr,*gx,*gw;
    T *ta,*tb,*ja,*jb,*out,*jac;
    int64_t pairs,nq,nv,ne; int terms,channels;
    const int32_t* cooperative_ids=nullptr;int cooperative_count=0,quadrature_size=0;
    struct Frame {S n0,n1,t0,t1,z,lo,hi,R;};
    B_HD bool geometry(int64_t pair,const int32_t* row,Frame& frame)const {
        int64_t ei=e[pair],qi=q[pair];
        if(ei<0||ei>=ne||qi<0||qi>=nq)return false;
        int64_t va=edges[2*ei],vb=edges[2*ei+1];
        if(va<0||va>=nv||vb<0||vb>=nv)return false;
        S H=EdgeSeed<S>::make(h[qi],2),
          px=(EdgeSeed<S>::make(vertices[2*va],3)-EdgeSeed<S>::make(x[2*qi],0))/H,
          py=(EdgeSeed<S>::make(vertices[2*va+1],4)-EdgeSeed<S>::make(x[2*qi+1],1))/H,
          qx=(EdgeSeed<S>::make(vertices[2*vb],5)-EdgeSeed<S>::make(x[2*qi],0))/H,
          qy=(EdgeSeed<S>::make(vertices[2*vb+1],6)-EdgeSeed<S>::make(x[2*qi+1],1))/H;
        S dx=qx-px,dy=qy-py,ell=root(dx*dx+dy*dy);if(ell==S(0))return false;
        S t0=dx/ell,t1=dy/ell,n0=t1,n1=-t0,z=cross(px,py,qx,qy)/ell,
          s0=(dx*px+dy*py)/ell,s1=(dx*qx+dy*qy)/ell,az=absolute(z);
        S R=radii[row[5]];
        if(!(az<R))return false;
        S L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);
        if(!(lo<hi))return false;
        frame={n0,n1,t0,t1,z,lo,hi,R};return true;
    }
    B_HD bool cooperative(const int32_t* row)const {
        return quadrature_size>0&&row[8]&&row[9]>=16&&row[7]-row[6]>=16&&2*(row[10]+1)*row[9]<=512;
    }
    // One quadrature contribution in the original side/panel/node order.
    B_HD S node(const Frame& f,const int32_t* row,int index,bool& valid)const {
        int nodes=row[9],panels=row[10],k=index%nodes,j=(index/nodes)%(panels+1),side=index/(nodes*(panels+1));
        S sign=side?S(-1):S(1),az=absolute(f.z),
          tl=maximum(side?-f.hi:f.lo,S(0)),th=maximum(side?-f.lo:f.hi,S(0)),
          ba=j>=1?az*power(S(2),S(j-1)):S(0),bb=j<panels?az*power(S(2),S(j)):th,
          pa=clamp(ba,tl,th),pb=clamp(bb,tl,th);
        valid=pb>pa;if(!valid)return S(0);
        S half=(pb-pa)/S(2),mid=(pa+pb)/S(2),s=sign*(mid+half*S(gx[row[11]+k])),
          r=root(s*s+f.z*f.z),x=clamp(S(2)*r/f.R-S(1),S(-1),S(1)),
          y0=f.z*f.n0+s*f.t0,y1=f.z*f.n1+s*f.t1,m=1;
        if(row[0]==0){for(int n=0;n<row[3];++n)m*=y0;for(int n=0;n<row[4];++n)m*=y1;}
        EdgeArgs<T,S> op{};op.cc=cc;
        return half*S(gw[row[11]+k])*m*op.clenshaw(row[6],row[7],x);
    }
    B_HD void finish(int64_t index,const int32_t* row,const Frame& f,S integral)const {
        if(row[0]==0)store(ta,ja,index,(row[2]==1?f.n1:f.n0)*integral);
        else{store(ta,ja,index,f.z*integral);store(tb,jb,index,S(mr[index%terms])*angle(f.z,f.lo,f.hi));}
    }
    B_HD void term(int64_t index)const {
        int64_t pair=index/terms;int t=int(index%terms);const int32_t* row=rows+12*t;
        if(cooperative(row))return;
        Frame f;if(!geometry(pair,row,f))return;
        S n0=f.n0,n1=f.n1,t0=f.t0,t1=f.t1,z=f.z,lo=f.lo,hi=f.hi,R=f.R;
        EdgeArgs<T,S> op{};
        op.cc=cc;op.cn=cn;op.cheb=bool(row[8]);op.nodes=row[9];
        op.panels=row[10];op.gx=gx+row[11];op.gw=gw+row[11];
        if(row[0]==0){
            S ni=row[2]==1?n1:n0;
            store(ta,ja,index,ni*op.integral(row[3],row[4],row[6],row[7],lo,hi,z,R,n0,n1,t0,t1));
        }else{
            S poly=0;
            if(op.cheb)poly=op.integral(0,0,row[6],row[7],lo,hi,z,R,n0,n1,t0,t1);
            else for(int k=row[6];k<row[7];++k)poly+=S(cc[k])/S(cn[k]+2)*sdiff(0,cn[k],lo,hi,z);
            store(ta,ja,index,z*poly);store(tb,jb,index,S(mr[t])*angle(z,lo,hi));
        }
    }
    B_HD S load(const T* a,const T* j,int64_t index)const {
        if constexpr(std::is_same<S,T>::value)return a[index];
        else {S value(a[index]);for(int k=0;k<7;++k)value.d[k]=j[7*index+k];return value;}
    }
    B_HD void reduce(int64_t index)const {
        int64_t pair=index/channels;int ch=int(index%channels);S value=0;
        for(int k=start[ch];k<start[ch+1];++k){int t=ids[k];int64_t i=pair*terms+t;
            if(rows[12*t]==0)value+=load(ta,ja,i);
            else value=(value+load(ta,ja,i))-load(tb,jb,i);
        }
        store(out,jac,index,S(0.3183098861837907)*value);
    }
};
} // namespace boundary_native
