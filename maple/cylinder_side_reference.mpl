# Physical azimuthal integral on both halves of the cylinder side.
# Euler's beta integral after t=sin(phi/2)^2 gives these hypergeometric periods.
CylinderSide := proc(R::positive, d::nonnegative)
    local s, span, m, A, N, j, k;
    s := 1-(d-R)^2;
    if s <= 0 then return [0,0] end if;
    if d=0 then return [4*Pi*R*sqrt(s),0] end if;
    span := 4*R*d;
    if s=span then return [8*R*sqrt(s),8*R*sqrt(s)/3] end if;
    if s>span then
        m := span/s;
        j := Pi/2*hypergeom([-1/2,1/2],[1],m);
        k := Pi/16*hypergeom([1/2,3/2],[3],m);
        A := 8*R*sqrt(s)*j;
        N := 8*R*sqrt(s)*m*k;
    else
        m := s/span;
        j := Pi/4*hypergeom([1/2,1/2],[2],m);
        k := Pi/16*hypergeom([1/2,3/2],[3],m);
        A := 8*R*sqrt(s*m)*j;
        N := 8*R*sqrt(s*m)*(j-2*m*k);
    end if;
    return [A,N]
end proc:
if CylinderSide(1/2,1/2) <> [4,4/3] or
   CylinderSide(3/5,0) <> [48*Pi/25,0] then error "cylinder side limits" end if:
