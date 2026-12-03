# Independent edge shares from the merged Maple profile on each knot shell.
read "maple/moment_reference.mpl":
EdgeInventory := module()
option package;
export Field;
local r, PowerSpan, Compact;
PowerSpan := proc(poly,m,d,lo,hi)
    local j;
    if is(lo>=hi) or poly=0 then return 0 end if;
    return add(coeff(poly,r,j)*(EdgePrimitives:-Monomial(m,j,hi,d)
              -EdgePrimitives:-Monomial(m,j,lo,d)),j=ldegree(poly,r)..degree(poly,r));
end proc:
Compact := proc(d,lo,hi,kernel,kind)
    local spec,shell,outer,inner,radial,w,m,profile,carry,primitive,terms,i,region,total,cap;
    spec := profiles[kernel]; carry := 0; total := 0;
    for i from nops(spec[2]) to 1 by -1 do
        outer := spec[2][i]; inner := 0;
        if i>1 then inner := spec[2][i-1] end if;
        w := expand(spec[3](r,(inner+outer)/2));
        m := 0;
        if kind="first" then m := 1; profile := w
        elif kind="morris" then profile := -diff(w,r)/r
        elif kind="bulk" then m := 2; profile := -diff(w,r)/r
        elif kind="second" then profile := diff(w,r$2)
        elif kind="weighted" then m := 1; profile := diff(w,r$2)+diff(w,r)/r
        elif kind="projected" or kind="approach" then m := 2; profile := diff(w,r)/r^3
        elif kind="hessian" then m := 2; profile := diff(w,r$2)/r^2
        else error "unknown compact profile %1",kind end if;
        primitive := int(expand(r^(m+1)*profile),r);
        primitive := expand(carry+primitive-subs(r=outer,primitive));
        carry := subs(r=inner,primitive);
        radial := expand(primitive/r^(m+2));
        for shell in [[outer,1],[inner,-1]] do
            if abs(d)<shell[1] and d<>0 then
                cap := sqrt(shell[1]^2-d^2);
                total := total+d*shell[2]*PowerSpan(radial,m,d,max(lo,-cap),min(hi,cap));
            end if;
        end do;
    end do;
    return total;
end proc:
Field := proc(kind,kernel,d,lo,hi)
    local spec,cap,left,right,w,profile,power,total,inner,outer,bound,cut,radius,v;
    if abs(d)>=1 or lo>=hi then return 0 end if;
    cap := sqrt(1-d^2); left := max(lo,-cap); right := min(hi,cap);
    if kind="approach" or kind="sector" then left := max(left,0) end if;
    if is(left>=right) then return 0 end if;
    if kind="mass" then return MomentReference:-OccupancyFlux(d,lo,hi,kernel)
    elif kind="cone" then return PowerSpan(1-r,0,d,left,right)
    elif kind="surface" then return (right^2-left^2)/2
    elif kind="area" or kind="sector" then
        if d=0 then return 0 end if;
        return d*PowerSpan((1-r^(-2))/2,0,d,left,right)
    elif not member(kind,{"trace","affine","laplace","cutoff","rotation","mass_potential","lap_tt","lap_tn","lap_nn"}) then
        return Compact(d,left,right,kernel,kind);
    end if;
    spec := profiles[kernel]; total := 0; inner := 0;
    if d=0 and member(kind,{"laplace","rotation","lap_tt","lap_nn"}) then return 0 end if;
    for outer in spec[2] do
        w := expand(spec[3](r,(inner+outer)/2)); profile := w; power := 0;
        if kind="affine" then power := 1
        elif kind="cutoff" then power := 1; profile := expand(-diff(w,r)/r)
        elif kind="laplace" then profile := expand(d*diff(w,r)/r)
        elif kind="lap_tt" then power := 2; profile := expand(d*diff(w,r)/r)
        elif kind="lap_tn" then power := 1; profile := expand(d^2*diff(w,r)/r-w)
        elif kind="lap_nn" then profile := expand(d^3*diff(w,r)/r-2*d*w)
        elif kind="mass_potential" then
            profile := expand(-int(v*subs(r=v,w),v=r..outer));
            for bound in spec[2] do
                if bound>outer then
                    radius := spec[2][ListTools:-Search(bound,spec[2])-1];
                    profile := profile-int(v*spec[3](v,(radius+bound)/2),v=radius..bound);
                end if;
            end do;
        elif kind="rotation" then profile := expand(d*(r*diff(w,r)-2*w))
        end if;
        # Integrate each actual subinterval. At d=0 avoid evaluating an
        # individual outer polynomial's singular extension inside its inner knot.
        if abs(d)<outer then
            cap := sqrt(outer^2-d^2);
            cut := 0;
            if abs(d)<inner then cut := sqrt(inner^2-d^2) end if;
            total := total+PowerSpan(profile,power,d,max(left,-cap),min(right,-cut))
                          +PowerSpan(profile,power,d,max(left,cut),min(right,cap));
        end if;
        inner := outer;
    end do;
    return total;
end proc:
end module:
