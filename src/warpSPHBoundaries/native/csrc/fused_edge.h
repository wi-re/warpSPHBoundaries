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
    B_HD void term(int64_t index)const {
        int64_t pair=index/terms; int t=int(index%terms);
        int64_t ei=e[pair],qi=q[pair];
        if(ei<0||ei>=ne||qi<0||qi>=nq)return;
        int64_t va=edges[2*ei],vb=edges[2*ei+1];
        if(va<0||va>=nv||vb<0||vb>=nv)return;
        S H=EdgeSeed<S>::make(h[qi],2),
          px=(EdgeSeed<S>::make(vertices[2*va],3)-EdgeSeed<S>::make(x[2*qi],0))/H,
          py=(EdgeSeed<S>::make(vertices[2*va+1],4)-EdgeSeed<S>::make(x[2*qi+1],1))/H,
          qx=(EdgeSeed<S>::make(vertices[2*vb],5)-EdgeSeed<S>::make(x[2*qi],0))/H,
          qy=(EdgeSeed<S>::make(vertices[2*vb+1],6)-EdgeSeed<S>::make(x[2*qi+1],1))/H;
        S dx=qx-px,dy=qy-py,ell=root(dx*dx+dy*dy);if(ell==S(0))return;
        S t0=dx/ell,t1=dy/ell,n0=t1,n1=-t0,z=cross(px,py,qx,qy)/ell,
          s0=(dx*px+dy*py)/ell,s1=(dx*qx+dy*qy)/ell,az=absolute(z);
        const int32_t* row=rows+12*t; S R=radii[row[5]];
        if(!(az<R))return;
        S L=root((R-az)*(R+az)),lo=maximum(s0,-L),hi=minimum(s1,L);
        if(!(lo<hi))return;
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
