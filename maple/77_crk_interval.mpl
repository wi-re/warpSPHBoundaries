# Exact B7 interval and endpoint integrals for a one-dimensional CRK query.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):

check := proc(label, actual, expected)
    if actual <> expected then error "failed %1, obtained %2, expected %3", label, actual, expected end if;
end proc:

radialKnots := [seq((7-2*j)/7, j=0..3)]:
layers := [seq((-1)^j*binomial(7,j), j=0..3)]:
radialCuts := [0, op(profiles["B7"][2])]:
bandProfile := profiles["B7"][3]:

# Independently normalize the existing exact radius polynomials in 1D and
# verify the sign of their derivative on each band via Bernstein coefficients.
normalization := 0:
for i from 1 to nops(radialCuts)-1 do
    lo, hi := radialCuts[i], radialCuts[i+1]:
    polynomial := bandProfile(q, (lo+hi)/2):
    normalization := normalization + 2*int(polynomial, q=lo..hi):
    derivative := expand(subs(q=lo+(hi-lo)*v, -diff(polynomial,q))):
    for j from 0 to 5 do
        bernsteinCoeff := add(coeff(derivative,v,iPower)*binomial(j,iPower)/binomial(5,iPower),
                              iPower=0..j):
        check(["monotone B7",i,j], evalb(bernsteinCoeff >= 0), true):
    end do:
end do:
C1 := 1/normalization:
check("Core B7 normalization", C1, 823543/92160):

clampUnit := t -> max(-1, min(1,t)):
radialValue := proc(q)
    local j;
    add(layers[j]*max(0,radialKnots[j]-q)^6, j=1..4);
end proc:

# Evaluate all three radius moments and the scalar gradient norm on [lo,hi].
positivePart := proc(lo, hi)
    local left, right, result, k, j, m;
    left := [seq(max(0,radialKnots[j]-lo), j=1..4)];
    right := [seq(max(0,radialKnots[j]-hi), j=1..4)];
    result := [seq(add(layers[j]*add((-1)^m*binomial(k,m)*radialKnots[j]^(k-m)*
                    (left[j]^(7+m)-right[j]^(7+m))/(7+m), m=0..k), j=1..4), k=0..2)];
    [op(result), add(layers[j]*(left[j]^6-right[j]^6), j=1..4)];
end proc:

# Returns [M, dM/dx, integral(|dW/dx|), [leftTrace,rightTrace]].
# Each endpoint trace uses the outward normal of the solid interval.
intervalTerms := proc(a, b, x, H)
    local lo, hi, negativeSide, positiveSide, left, right, k;
    lo, hi := clampUnit((x-b)/H), clampUnit((x-a)/H);
    negativeSide := positivePart(-min(0,hi), -min(0,lo));
    positiveSide := positivePart(max(0,lo), max(0,hi));
    left := [seq(-C1*H^(k-1)*hi^k*radialValue(abs(hi)), k=0..2)];
    right := [seq(C1*H^(k-1)*lo^k*radialValue(abs(lo)), k=0..2)];
    [[seq(C1*H^k*((-1)^k*negativeSide[k+1]+positiveSide[k+1]), k=0..2)],
     [seq(-left[k]-right[k],k=1..3)],
     C1/H*(negativeSide[4]+positiveSide[4]), [left,right]];
end proc:

# Reference by direct exact integration of the shared B7 polynomial in
# world coordinates. Split at the actual knot positions and differentiate
# the local integrand including its explicit monomial, with fixed source H.
directIntegrals := proc(a, b, x, H)
    local lo, hi, cuts, t, i, mid, sign, W, k, integrand, gradW, s, xi, M, dM, U;
    lo, hi := max(a,x-H), min(b,x+H);
    M, dM, U := [0,0,0], [0,0,0], 0;
    if lo >= hi then return [M,dM,U] end if;
    cuts := sort([lo,hi,seq(`if`(lo<t and t<hi,t,NULL),
                t in [x,seq(x-H*t,t in profiles["B7"][2]),seq(x+H*t,t in profiles["B7"][2])])]);
    for i from 1 to nops(cuts)-1 do
        mid := (cuts[i]+cuts[i+1])/2;
        sign := signum(x-mid);
        W := C1/H*bandProfile(sign*(xi-s)/H, abs(x-mid)/H);
        gradW := subs(xi=x,diff(W,xi));
        U := U-sign*int(gradW, s=cuts[i]..cuts[i+1]);
        for k from 0 to 2 do
            integrand := (xi-s)^k*W;
            M[k+1] := M[k+1]+int(subs(xi=x,integrand), s=cuts[i]..cuts[i+1]);
            dM[k+1] := dM[k+1]+int(subs(xi=x,diff(integrand,xi)), s=cuts[i]..cuts[i+1]);
        end do;
    end do;
    [M,dM,U];
end proc:

directTrace := proc(endpoint, outward, x, H)
    local q, w, k;
    q := abs(x-endpoint)/H;
    if q >= 1 then return [0,0,0] end if;
    w := C1/H*bandProfile(q,q);
    [seq(outward*(x-endpoint)^k*w,k=0..2)];
end proc:

checkInterval := proc(label, a, b, x, H)
    local actual;
    actual := intervalTerms(a,b,x,H);
    check([label,"bulk"], actual[1..3], directIntegrals(a,b,x,H));
    check([label,"point trace"], actual[4], [directTrace(a,-1,x,H),directTrace(b,1,x,H)]);
    actual;
end proc:

# Registered woodwardColellaWalls. The sampler fills [-L/2,L/2] with
# nx=1032 cell centres, marks 16 layers per end as walls, and initializes
# support at n_h=4 spacings. The gas occupies [-1/2,1/2].
cellSize := 1/1000:
initialH := 4*cellSize:
extent := 1032*cellSize/2:

checkWallRow := proc(label, row, x, H)
    local result, bounds, halfLine, k;
    if x < 0 then
        bounds, halfLine := [-extent,-1/2], [-infinity,-1/2];
    else
        bounds, halfLine := [1/2,extent], [1/2,infinity];
    end if;
    result := checkInterval([label,row], op(bounds), x, H);
    check([label,row,"half-line"], result, intervalTerms(op(halfLine),x,H));
    printf("%s,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n", label, row,
           evalf[22](x), evalf[22](H), seq(evalf[22](result[1][k]),k=1..3),
           seq(evalf[22](result[2][k]),k=1..3), evalf[22](result[3]));
    result;
end proc:

printf("input,row,x,H,M0,M1,M2,dM0dx,dM1dx,dM2dx,OwenNorm\n"):
for row from 16 to 20 do
    leftQuery := -extent+(row+1/2)*cellSize:
    full := checkInterval([row,"full support"], -extent, extent, leftQuery, initialH):
    leftWall := checkWallRow("nominal",row,leftQuery,initialH):
    mirrored := checkWallRow("nominal",1031-row,-leftQuery,initialH):
    gas := checkInterval([row,"gas"], -1/2, 1/2, leftQuery, initialH):
    check("normalization and full-support variance", full[1], [1,0,initialH^2/21]):
    check("zero full-support query derivative", full[2], [0,0,0]):
    check("positive full-support scalar norm", full[3], 2*C1/initialH*radialValue(0)):
    check("bulk complement",
          [seq(leftWall[1][k]+gas[1][k],k=1..3),seq(leftWall[2][k]+gas[2][k],k=1..3),leftWall[3]+gas[3]],
          [op(full[1]),op(full[2]),full[3]]):
    check("reflected moment parity", mirrored[1], [seq((-1)^(k-1)*leftWall[1][k],k=1..3)]):
    check("reflected derivative parity", mirrored[2], [seq((-1)^k*leftWall[2][k],k=1..3)]):
    check("reflected scalar norm", mirrored[3], leftWall[3]):
    check("one-sided scalar norm", leftWall[3], abs(leftWall[2][1])):
    check("exterior occupancy", evalb(leftWall[1][1]>0), evalb(row<20)):
end do:

# Exact contact, tangency, and a finite interval with two active endpoints.
contact := checkInterval("left wall at contact", -extent, -1/2, -1/2, initialH):
check("contact occupancy", contact[1][1], 1/2):
tangent := checkInterval("left wall at support rim", -extent, -1/2, -1/2+initialH, initialH):
check("empty and tangent", tangent, [[0,0,0],[0,0,0],0,[[0,0,0],[0,0,0]]]):
twoEnds := checkInterval("finite wall with two active endpoints", -extent, -1/2, -extent+cellSize, 5*initialH):
check("both traces contribute", evalb(twoEnds[4][1][1]<0 and twoEnds[4][2][1]>0), true):
printf("PASS exact 1D B7 wall intervals, endpoint traces, and nominal registered geometry\n"):
