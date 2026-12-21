# Exact B7 solid completion of the 1D Gather Owen statistics and count.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):

# Face normal points from gas into solid. For an exterior query clearance d
# along the gas side, t is the wall depth and |x-y|=d+t.
# Return occupancy, oriented query gradient, number count, raw Owen value
# and norm, and the fixed-face support derivative of the number count.
positiveTail := proc(d)
    local j;
    C1/7*add(layers[j]*max(0,radialKnots[j]-d)^7,j=1..4);
end proc:
faceTerms := proc(d, orientation, H, thickness, density)
    local q0, q1, occ, w0, w1, norm, countH;
    q0, q1 := min(d/H,1), min((d+thickness)/H,1);
    occ := positiveTail(q0)-positiveTail(q1);
    w0, w1 := C1/H*radialValue(q0), C1/H*radialValue(q1);
    norm := w0-w1;
    countH := density*(q0*w0-q1*w1);
    [occ, orientation*norm, density*occ, density*H*occ, density*H^2*norm, countH];
end proc:

# Independent piecewise world-coordinate integral of partial_H W at fixed
# world position. Endpoints introduced by the knots cancel and W(1)=0.
directSupportDerivative := proc(a, b, x, H)
    local lo, hi, cuts, t, i, mid, direction, W, result, source, queryH;
    lo, hi := max(a,x-H), min(b,x+H);
    if lo >= hi then return 0 end if;
    cuts := sort([lo,hi,seq(`if`(lo<t and t<hi,t,NULL),t in
        [x,seq(x-H*t,t in profiles["B7"][2]),seq(x+H*t,t in profiles["B7"][2])])]);
    result := 0;
    for i from 1 to nops(cuts)-1 do
        mid := (cuts[i]+cuts[i+1])/2;
        direction := signum(x-mid);
        W := C1/queryH*bandProfile(direction*(x-source)/queryH,abs(x-mid)/H);
        result := result + int(subs(queryH=H,diff(W,queryH)),source=cuts[i]..cuts[i+1]);
    end do;
    result;
end proc:

checkFace := proc(label, x, wall, orientation, H, thickness, density)
    local a, b, d, observed, exact, result;
    d := orientation*(wall-x);
    a,b := min(wall,wall+orientation*thickness),max(wall,wall+orientation*thickness);
    result := faceTerms(d, orientation, H, thickness, density);
    observed := directIntegrals(a,b,x,H);
    exact := [observed[1][1], observed[2][1], density*observed[1][1],
              density*H*observed[1][1], density*H^2*observed[3],
              density*directSupportDerivative(a,b,x,H)];
    check([label,"direct integration"],result,exact);
    check([label,"occupancy bound"],evalb(0 <= result[1] and result[1] <= 1/2),true);
    check([label,"norm bound"],evalb(0 <= result[5] and result[5] <= density*H*C1*radialValue(0)),true);
    result;
end proc:

# Registered closedBox nominal snapshot. The physical face is between the
# outermost gas centre and the nearest sampled wall centre. Use the case's
# sixteen-layer thickness and check its equivalence to a half-line here.
closedBoxDx := 1/200:
closedBoxH := 4*closedBoxDx:
closedBoxLeft := -21/50:
closedBoxThickness := 16*closedBoxDx:
closedBoxDensity := 1/closedBoxDx:

printf("row,x,H,wall_count,wall_psi_value,wall_psi_norm,dwall_count_dH\n"):
for i from 0 to 4 do
    x := closedBoxLeft + (i+1/2)*closedBoxDx:
    result := checkFace(["left",16+i], x, closedBoxLeft, -1, closedBoxH,
                        closedBoxThickness, closedBoxDensity):
    mirror := checkFace(["right",183-i], -x, -closedBoxLeft, 1, closedBoxH,
                        closedBoxThickness, closedBoxDensity):
    check("reflection parity", mirror, subsop(2=-result[2],result)):
    check("nominal half-line",result,faceTerms(x-closedBoxLeft,-1,closedBoxH,infinity,closedBoxDensity)):
    check("nominal support membership",evalb(result[1]>0),evalb(i<4)):
    printf("%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n",
           16+i,evalf[22](x),evalf[22](closedBoxH),seq(evalf[22](result[k]),k=3..6)):
end do:

# Vary the query support across the same first-row wall distance and knots.
# The finite-interval check deliberately has both endpoints in support.
for H in [closedBoxDx/4,closedBoxDx/2,7*closedBoxDx/10,7*closedBoxDx/6,
          7*closedBoxDx/2,closedBoxH,21*closedBoxDx] do
    checkFace(["variable H",H],closedBoxLeft+closedBoxDx/2,closedBoxLeft,-1,
              H,closedBoxThickness,closedBoxDensity):
end do:
bounded := checkFace("two active endpoints",closedBoxLeft+closedBoxDx/2,closedBoxLeft,-1,
                     21*closedBoxDx,closedBoxThickness,closedBoxDensity):
check("far wall end matters",evalb(bounded[5] <
      faceTerms(closedBoxDx/2,-1,21*closedBoxDx,infinity,closedBoxDensity)[5]),true):
check("contact occupancy", checkFace("contact",closedBoxLeft,closedBoxLeft,-1,
      closedBoxH,closedBoxThickness,closedBoxDensity)[1],1/2):
check("tangency",checkFace("rim",closedBoxLeft+closedBoxH,closedBoxLeft,-1,closedBoxH,
      closedBoxThickness,closedBoxDensity),[0,0,0,0,0,0]):
check("zero continuation",faceTerms(closedBoxDx/2,-1,closedBoxH,
      closedBoxThickness,0)[3..6],[0,0,0,0]):

# Support from both walls can contribute norms even when gradients cancel.
# This is an identity of the measure for a larger H on the same geometry.
dual := [seq(checkFace(["both faces",s],0,s*(-closedBoxLeft),s,1,
                      closedBoxThickness,closedBoxDensity),s in [-1,1])]:
check("two face net gradient",dual[1][2]+dual[2][2],0):
check("two face norm is positive",evalb(dual[1][5]+dual[2][5]>0),true):

# Uniform continuum completion through the gas and both finite side intervals
# for a registered row with the nominal support.
x := closedBoxLeft+closedBoxDx/2:
left := faceTerms(x-closedBoxLeft,-1,closedBoxH,closedBoxThickness,closedBoxDensity):
right := faceTerms(-closedBoxLeft-x,1,closedBoxH,closedBoxThickness,closedBoxDensity):
gas := directIntegrals(closedBoxLeft,-closedBoxLeft,x,closedBoxH):
check("constant continuum count", closedBoxDensity*gas[1][1]+left[3]+right[3], closedBoxDensity):
check("constant continuum Owen value", closedBoxDensity*closedBoxH*gas[1][1]+left[4]+right[4],
      closedBoxDensity*closedBoxH):
check("constant continuum Owen norm", closedBoxDensity*closedBoxH^2*gas[3]+left[5]+right[5],
      2*closedBoxDensity*closedBoxH*C1*radialValue(0)):
check("constant continuum count support derivative",
      closedBoxDensity*directSupportDerivative(closedBoxLeft,-closedBoxLeft,x,closedBoxH)+left[6]+right[6],0):

# Callable with the exact binary inputs from the registered initializer.
closedBoxRepresentable := proc(precision, row, x, H, wall)
    local s, result, k;
    s := signum(wall);
    result := checkFace([precision,row],x,wall,s,H,closedBoxThickness,closedBoxDensity);
    printf("%s,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n",
        precision,row,evalf[22](x),evalf[22](H),seq(evalf[22](result[k]),k=3..6));
end proc:

printf("PASS exact B7 Gather Owen completion, support derivative and closedBox geometry\n"):
