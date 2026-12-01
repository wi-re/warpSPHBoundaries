# Independent elementary line references for the three ported fragments.
read "maple/edge_primitives.mpl":
read "maple/kernel_profiles.mpl":

ChordAngle := proc(d, a, b)
    if d=0 or a>=b then return 0 end if;
    return arctan(b/d)-arctan(a/d);
end proc:

PowerTrace := proc(d, lo, hi, radius, poly, tangentPower)
    local a, b, cap, j;
    if abs(d)>=radius or lo>=hi then return 0 end if;
    cap := sqrt(radius^2-d^2);
    a := max(lo,-cap); b := min(hi,cap);
    if is(a>=b) then return 0 end if;
    return add(coeff(poly,r,j)*(EdgePrimitives:-Monomial(tangentPower,j,b,abs(d))
             -EdgePrimitives:-Monomial(tangentPower,j,a,abs(d))),j=0..degree(poly,r));
end proc:

TangentTrace := proc(d, lo, hi, kernel)
    local spec, total, inner, outer, piece;
    spec := profiles[kernel];
    total := 0;
    inner := 0;
    for outer in spec[2] do
        piece := expand(spec[3](r,(inner+outer)/2));
        total := total + PowerTrace(d,lo,hi,outer,piece,1) - PowerTrace(d,lo,hi,inner,piece,1);
        inner := outer;
    end do;
    return total;
end proc:

InnerLaplacian := proc(d, lo, hi, kernel, clip := 0)
    local spec, radius, piece;
    if d=0 then return 0 end if;
    spec := profiles[kernel];
    radius := spec[2][1];
    piece := expand(diff(spec[3](r,radius/2),r)/r);
    if clip<>0 then radius := clip end if;
    return d*PowerTrace(d,lo,hi,radius,piece,0);
end proc:
