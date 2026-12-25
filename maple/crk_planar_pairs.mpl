# Shared first-stage bowShock data and differentiated pair coefficients.
read FileTools:-JoinPath([here,"26_registered_geometry.mpl"]):
read FileTools:-JoinPath([here,"27_continuity_wall.mpl"]):
read FileTools:-JoinPath([here,"crk_trace_terms.mpl"]):
nameCase,precision,kernel,N,edges,disc,rows,probes := JSON:-ParseFile(getenv("CRK_ROWS"))[]:
if nameCase<>"bowShock" or N<>73257 or kernel<>"B7" or nops(edges)<>4 then
    error "expected the registered B7 bowShock";
end if:
if precision="float64" then eps := 2^(-52)
elif precision="float32" then eps := 2^(-23)
else error "unknown precision"
end if:
edges := map(edge -> map(pt -> map(decode,pt),edge),edges):
cx,cy,R,U := map(decode,disc)[]:
if U<>3 or cy<>0 then error "expected translating disc" end if:
dx := (13/5)/400:
for entry in rows do
    data[entry[1]] := [entry[1],op(map(decode,entry[2..]))];
end do:
ids := map(entry -> entry[1],rows):
if nops(convert(ids,set))<>nops(ids) then error "duplicate gas row" end if:

# For each nonzero displacement differentiate A(x)(1+B(x).r) W(r;H)
# along axis k. The slopes act on the query. H belongs to the source.
knots := profiles["B7"][2]:
leftKnot := 0:
for band to nops(knots) do
    shapePoly := profiles["B7"][3](z,(knots[band]+leftKnot)/2);
    leftKnot := knots[band];
    valueFn[band] := unapply(shapePoly,z);
    slopeFn[band] := unapply(diff(shapePoly,z),z);
end do:
corrected := proc(u,r,r2,H)
    local band,q,w,dw,alpha,beta,dalp,db,rho,axis;
    if r2>=H^2 then return [0,0] end if;
    if r2=0 then
        return evalf(profiles["B7"][1]*valueFn[1](0)/H^2) *~
               (u[11..12] +~ (u[8] *~ u[9..10]));
    end if;
    for band to nops(knots) while r2>=H^2*knots[band]^2 do end do;
    rho := evalf(sqrt(r2));
    q := rho/H;
    w := evalf(profiles["B7"][1]/H^2)*valueFn[band](q);
    dw := evalf(profiles["B7"][1]/H^3)*slopeFn[band](q)/rho;
    alpha := u[8]; beta := u[9..10]; dalp := u[11..12];
    db := [u[13..14],u[15..16]];
    [seq((1+dot2(beta,r))*(dalp[axis]*w+alpha*dw*r[axis])
         +alpha*w*(beta[axis]+dot2(db[axis],r)),axis=1..2)];
end proc:

# B is the load needed for p=1. M multiplies grad(p) in the negative
# gas force when the pressure basis is centred at x_i.
rowMoments := proc(i)
    local a,b,j,B,M,F,K,r,r2,active,scale,k,l;
    a := data[i];
    B := [0,0]; M := Matrix(2,2); F := [0,0]; active := 0; scale := 0;
    for j in ids do
        if i=j then next end if;
        b := data[j];
        r := a[2..3] -~ b[2..3];
        r2 := dot2(r,r);
        if r2>=max(a[4],b[4])^2 then next end if;
        if r2=0 then error "coincident gas centres" end if;
        active := active+1;
        K := (a[6]*b[6]/2) *~ (corrected(a,r,r2,b[4]) -~ corrected(b,(-1)*~r,r2,a[4]));
        B := B +~ (2 *~ K);
        F := F -~ ((a[7]+b[7]) *~ K);
        scale := scale + (a[7]+b[7])*max(map(abs,K)[]);
        for k to 2 do for l to 2 do
            M[k,l] := M[k,l]-K[k]*r[l];
        end do end do;
    end do;
    if active=0 or scale=0 then error "empty pressure stencil" end if;
    B,M,F,active,scale;
end proc:

project := (l,M,r) -> dot2(l,convert(M . Vector(r),list)):
if nops(probes)<>43 or nops({seq(probe[2],probe in probes)})<>43 then
    error "incomplete or repeated bowShock selection";
end if:
