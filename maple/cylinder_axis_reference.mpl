# Independent bulk shell check for the normalized, infinite, coaxial terms.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "cylinder_reference.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):

# Each radial monomial is independent of the simulation profile and the
# physical support. Reuse its exact result across the comparisons.
coaxialPower := proc(n,lo,hi,a)
    option remember;
    return CylinderReference:-CoaxialMoment([0,0,0],n,[lo,hi],a,[-1,1]);
end proc:

CylinderAxisReference := proc(kernel::string, radius, support)
    local lo,hi,r,a,mass,lap,normalization,spec,w,dw,maxDegree,n,cm,wc,lc;
    if not (is(radius>=0) and is(support>0)) then error "invalid cylinder or support" end if;
    if radius=0 then return 0,0 end if;
    spec:=profiles[kernel];
    a:=radius/support;
    lo:=0; mass:=0; lap:=0; normalization:=0;
    for hi in spec[2] do
        w:=expand(spec[3](r,(lo+hi)/2));
        normalization:=normalization+int(r^2*w,r=lo..hi);
        dw:=expand(r*diff(w,r$2)+2*diff(w,r));
        maxDegree:=max(degree(w,r),degree(dw,r)-1);
        for n from -1 to maxDegree do
            wc:=`if`(n<0,0,coeff(w,r,n));
            lc:=coeff(dw,r,n+1);
            if wc<>0 or lc<>0 then
                cm:=coaxialPower(n,lo,hi,a);
                mass:=mass+wc*cm;
                lap:=lap+lc*cm;
            end if;
        end do;
        lo:=hi;
    end do;
    normalization:=1/(4*Pi*normalization);
    return evalf(normalization*mass),evalf(normalization*lap/support^2);
end proc:
