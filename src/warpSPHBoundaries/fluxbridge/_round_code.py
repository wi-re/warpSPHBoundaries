"""Fixed-order circle flux for fluid baselines, including projected cylinders."""

ELEMENT = r'''
S H(h),d=S(distance)/H,R=S(radius)/H,D=R+d;
auto load=[&](auto a,int i) {auto v=wp::load(wp::address(a,i));return S(v[0],v[1]);};
auto profile=[&](S r,S* result) {
    for(int j=0;j<5;++j)result[j]=S(0);
    if(r<S(1)) {
        for(int p=0;p<plan.bounds.shape[0];++p) {
            auto bounds=wp::load(wp::address(plan.bounds,p));
            if(!(r<S(bounds[0])) && r<S(bounds[1])) {
                S x=S(2)*r/S(bounds[1])-S(1);
                if(CYLINDER)x=(S(2)*r-S(bounds[0])-S(bounds[1]))/(S(bounds[1])-S(bounds[0]));
                for(int j=0;j<5;++j) {
                    int count=wp::load(wp::address(plan.lengths,p,j));S b1,b2;
                    for(int k=count-1;k>=1;--k) {
                        auto c=wp::load(wp::address(plan.coefficients,p,j,k));
                        S next=S(2)*x*b1-b2+S(c[0],c[1]);b2=b1;b1=next;
                    }
                    auto c=wp::load(wp::address(plan.coefficients,p,j,0));
                    result[j]=x*b1-b2+S(c[0],c[1]);
                }
                if(!CYLINDER) {
                    for(int j=0;j<2;++j) {
                        auto c=wp::load(wp::address(plan.offsets,p,j));S off(c[0],c[1]);
                        if(off!=S(0))result[j+2]=result[j+2]+off/(r*r);
                    }
                    auto c=wp::load(wp::address(plan.offsets,p,2));S linear(c[0],c[1]);
                    if(linear!=S(0))result[4]=result[4]+linear/r;
                }
                break;
            }
        }
    } else {
        result[2]=load(plan.constants,0)/(r*r);
        result[3]=load(plan.constants,1)/(r*r);
    }
};
S sums[10],residuals[10];
auto add=[&](int j,S value) {
    S term=value-residuals[j],next=sums[j]+term;
    residuals[j]=(next-sums[j])-term;sums[j]=next;
};
if(d<=-S(1)) {
    sums[0]=S(1);sums[2]=load(plan.constants,2);sums[3]=sums[2];sums[9]=sums[2];
    sums[5]=S(1);sums[6]=S(1);
} else if(d<S(1)) {
    if(D==S(0)) {
        S values[5];profile(R,values);S area=pi*R*R;
        sums[0]=S(2)*area*values[2];
        sums[9]=-S(2)*area*values[3];
        sums[2]=area*values[1]+sums[9];sums[3]=sums[2];
        sums[5]=sums[0]-area*values[0];sums[6]=sums[5];
        sums[7]=area*values[4];sums[8]=sums[7];
    } else {
        auto arc=[&](S knot) {
            if(knot<=S::abs(d))return S(0);
            if(!(knot<S(2)*R+d))return pi;
            S u=(knot-S::abs(d))*(knot+S::abs(d));
            S v=(S(2)*R+d-knot)*(S(2)*R+d+knot);
            return S(2)*angle_of(root(u),root(v));
        };
        S end=arc(S(1)),points[5];points[0]=S(0);int count=1;
        if(FINE && S::abs(d)<S(0.125f)) {points[count++]=end/S(16);points[count++]=end/S(4);}
        // A cubic kernel's physical knot is the only internal arc split.
        for(int p=0;p<plan.bounds.shape[0]-1;++p) {
            auto bound=wp::load(wp::address(plan.bounds,p));
            if(S(bound[1])==S(0.5f)) {
                S value=arc(S(0.5f));
                if(value>S(0) && value<end)points[count++]=value;
            }
        }
        points[count++]=end;
        for(int i=1;i<count;++i) {
            S value=points[i];int j=i-1;
            while(j>=0 && value<points[j]){points[j+1]=points[j];--j;}
            points[j+1]=value;
        }
        // Regular M/r² and A/r² retain tails outside support. Preserve the
        // entire far-circle flux analytically, including axial second moments.
        if(S(2)*R+d>S(1)) {
            S sn,cs;trig(end/S(2),sn,cs);
            S yx=-d-S(2)*R*sn*sn,yy=S(2)*R*sn*cs;
            S flux=S(2)*angle_of(yy,-yx);
            add(0,flux*load(plan.constants,0));
            add(9,-flux*load(plan.constants,1));
        }
        for(int p=0;p<count-1;++p) {
            S lo=points[p],hi=points[p+1],half=(hi-lo)/S(2),mid=(lo+hi)/S(2);
            if(hi>lo)for(int k=0;k<plan.nodes.shape[0];++k) {
                S phi=mid+half*load(plan.nodes,k),sn,cs;trig(phi/S(2),sn,cs);
                S nx=S(1)-S(2)*sn*sn,ny=S(2)*sn*cs;
                S yx=-d-S(2)*R*sn*sn,yy=R*ny;
                S r=root(d*d+S(4)*D*R*sn*sn),ndoty=-d+S(2)*D*sn*sn;
                S values[5];profile(r,values);
                S weight=S(2)*R*half*load(plan.weights,k);
                add(0,weight*ndoty*values[2]);
                add(1,weight*nx*values[1]);
                add(9,-weight*ndoty*values[3]);
                add(2,weight*ny*yy*values[1]);
                add(3,weight*nx*yx*values[1]);
                add(4,-weight*nx*values[0]);
                add(5,-weight*ny*yy*values[0]);
                add(6,-weight*nx*yx*values[0]);
                add(7,weight*ny*yy*values[4]);
                add(8,weight*nx*yx*values[4]);
            }
        }
        sums[2]=sums[2]+sums[9];sums[3]=sums[3]+sums[9];
        sums[5]=sums[5]+sums[0];sums[6]=sums[6]+sums[0];
    }
}
if(OUTSIDE) {
    S whole[10];whole[0]=S(1);whole[2]=load(plan.constants,2);whole[3]=whole[2];whole[9]=whole[2];
    whole[5]=S(1);whole[6]=S(1);
    for(int j=0;j<10;++j)sums[j]=whole[j]-sums[j];
}
int scales[10]={0,1,2,2,-1,0,0,-2,-2,2};
for(int j=0;j<10;++j)
    wp::store(wp::address(work,row,j),(sums[j]*S::power(H,scales[j])).value());
'''
