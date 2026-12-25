# Affine pressure response of the unchanged CRK pair law on the nominal
# aligned bowShock bottom-wall chart. Reuse Maple 112's exact full B7 fit.
read "maple/112_crk_flat_residual.mpl":

# K points along z in the completed lattice because grad B is isotropic.
component := (u, v, a) -> piecewise(a=1,K(v,u),K(u,v)):
coordinate := (u, v, a) -> piecewise(a=1,u/4,v/4):
depthAt := row -> (2*row+1)/8:
sigma := V/dx^2:
pairScale := V^2*C2/H^3:
check("pair force scale",pairScale,sigma*dx/(4*T)):

# Use exact force sums in the gas and full lattice separately. Probe
# pressure divided by p_ref at the query and source for the three bases
# (1, x/H, y/H), with the wall directly below the query at x = 0.
pairForce := proc(row, upper, a, basis)
    local u, v, piPlusPj;
    piPlusPj := (u,v) -> piecewise(basis=0,2,
        basis=1,-u/4,2*depthAt(row)-v/4);
    return -pairScale*add(add(piPlusPj(u,v)*component(u,v,a),
                              u=-4..4),v=-4..upper);
end proc:

for a from 1 to 2 do
    for b from 1 to 2 do
        check("differentiated lattice reproduction",
              add(add(component(u,v,a)*coordinate(u,v,b),
                      u=-4..4),v=-4..4)/T,
              piecewise(a=b,-1,0));
    end do;
end do:

normalSlope := table(): tangentSlope := table():
for row from 0 to 3 do
    f := rowShare[row];
    bNormal := add(add((v/4)*K(u,v),u=-4..4),v=row+1..4)/(4*T);
    bTangent := add(add((u/4)*K(v,u),u=-4..4),v=row+1..4)/(4*T);
    normalSlope[row] := depthAt(row)*f+bNormal;
    tangentSlope[row] := bTangent;
    for basis from 0 to 2 do
        for a from 1 to 2 do
            expectedFull := piecewise(basis=a,-V/H,0);
            expectedWall := sigma*dx*piecewise(basis=0 and a=2,f,
                basis=1 and a=1,bTangent,basis=2 and a=2,normalSlope[row],0);
            check("complete force on an affine pressure basis",
                  pairForce(row,4,a,basis),expectedFull);
            check("wall force restores the unchanged CRK result",
                  pairForce(row,row,a,basis)+expectedWall,expectedFull);
        end do;
    end do;
    if row<3 and not evalb(evalf(bTangent)<0) then
        error "expected nonzero tangential pressure deficit on the first three rows";
    end if;
    if row=3 then
        check("fourth-row tangential slope",tangentSlope[row],0);
        check("fourth-row normal slope",normalSlope[row],0);
    end if;
end do:
check("zero resultant of normal-slope redistribution",
      add(normalSlope[j],j=0..3),0):
check("cancellation by counting each missing offset",
      add(add(add((v/4-2*depthAt(j))*K(u,v),
                  j=0..v-1),u=-4..4),v=1..4),0):
if not evalb(evalf(normalSlope[0])<0 and
             evalf(normalSlope[1])>0 and evalf(normalSlope[2])>0) then
    error "expected mixed signs in the first three normal-slope coefficients";
end if:

# Pressure trace can extrapolate an affine field with two gas rows.
# Lifting a constant pressure to particles uses the already fixed row shares.
check("trace pressure preserves the constant",3/2-1/2,1):
check("trace pressure cancels the normal gradient",
      (3/2)*depthAt(0)-(1/2)*depthAt(1),0):
check("affine face resultant",int(pWall+gT*x,x=-dx/2..dx/2),pWall*dx):
check("affine face moment about the column centre",
      int(x*(pWall+gT*x),x=-dx/2..dx/2),gT*dx^3/12):
rowCentroid := add(depthAt(j)*rowShare[j],j=0..3):
if not evalb(evalf(rowCentroid)>depthAt(0)) then
    error "expected a resolved positive depth moment of the force distribution";
end if:

printf("V/dx^2=%.16g p/p0=%.16g V=%.16g m=%.16g\n",
       evalf(sigma),evalf(p/p0),evalf(V),evalf(m0)):
printf("row,d/H,f,normal_slope,tangent_slope,midpoint_depth/dx\n"):
for row from 0 to 2 do
    printf("%d,%.16g,%.16g,%.16g,%.16g,%.16g\n",
           row+1,seq(evalf(rowOutput),rowOutput in [depthAt(row),rowShare[row],
               normalSlope[row],tangentSlope[row],H/dx*normalSlope[row]/rowShare[row]]));
end do:
printf("4,0.875,0,0,0,undefined\n"):
printf("positive row centroid / dx %.16g, sum of tangent coefficients %.16g\n",
       evalf(H/dx*rowCentroid),evalf(add(tangentSlope[j],j=0..3))):
printf("forces / gradient in length squared units, normal then tangent by row\n"):
for row from 0 to 3 do
    printf("%d %.16g %.16g\n",row+1,
           evalf(sigma*dx*H*normalSlope[row]),evalf(sigma*dx*H*tangentSlope[row]));
end do:
printf("accelerations / gradient in length squared per mass units, normal then tangent by row\n"):
for row from 0 to 3 do
    printf("%d %.16g %.16g\n",row+1,
           evalf(sigma*dx*H*normalSlope[row]/m0),
           evalf(sigma*dx*H*tangentSlope[row]/m0));
end do:
printf("PASS planar CRK constant and affine pressure completion against direct pair sums\n"):
