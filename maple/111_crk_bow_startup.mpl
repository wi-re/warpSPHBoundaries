# Nominal exact inputs from the registered warpSPH bowShock case.
# Zero-based gas-lattice indices. No RHS or particle-evolution model.
restart:
Digits := 32:
assertOK := proc(ok::truefalse, explanation::string)
    if not ok then error "%1", explanation end if;
end proc:

nx := 400:
boxLength := 13/5:
height := 6/5:
dx := boxLength/nx:
ny := round(height/dx):
centerX := 3/10:
radius := 1/10:
density := 7/5:
pressure := 1:
adiabaticIndex := 7/5:
sound := sqrt(adiabaticIndex*pressure/density):
speed := 3*sound:
# Core B7_packingRatio times B7_kernelScale(2), using the source constants.
xi := (1595/1000)*(11425/10000)*(2325170/1000000):
support := 4*dx:
cfl := 1/5:
stepDt := cfl*support/(sound*xi):
stageTime := stepDt/2:
shift := speed*stageTime:
assertOK(evalb(nx=400 and ny=185 and support=13/500 and speed=3), "registered setup inputs"):
assertOK(evalb(stepDt=41600000/33897025811 and 1/10^8 < stepDt and stepDt < 1/100),
         "registered initial dt without floor or ceiling"):

xPos := i -> (i+1/2)*dx:
yPos := j -> (j+1/2)*dx-height/2:
# A stationary row can first enter only from ahead of the initial disc.
# For a=x-centerX>0 and chord2=R^2-y^2>0, it is initially gas if
# a^2>=chord2. It enters before displacement s iff a-s<sqrt(chord2).
# Branch on the sign of a-s before squaring to keep every check rational.
entered := proc(s)
    local found, i, j, y, a, chord2;
    found := {};
    for j from 0 to ny-1 do
        y := yPos(j);
        chord2 := radius^2-y^2;
        if abs(y)<height/2 and chord2>0 then
            for i from 0 to nx-1 do
                a := xPos(i)-centerX;
                if a>0 and a^2>=chord2 then
                    if a<=s or (a-s)^2<chord2 then
                        found := found union {[i,j]};
                    end if;
                end if;
            end do;
        end if;
    end do;
    return found;
end proc:

first := [61,93]:
assertOK(evalb(entered(speed*1692/10^8)={}), "no earlier contact below the lower bracket"):
assertOK(evalb(entered(speed*17/10^6)={first}), "unique first contact in the bracket"):
a := xPos(first[1])-centerX:
chord2 := radius^2-yPos(first[2])^2:
assertOK(evalb(a=399/4000 and chord2=159039/4000^2), "radical for the first contact"):
hitTime := (a-sqrt(chord2))/speed:
# Freeze only the first normal for an acceleration scale. This is not
# a collision test for continuously accelerating particles.
initialDistance := sqrt(a^2+yPos(first[2])^2):
normalSpeed := speed*a/initialDistance:
required := normalSpeed^2/(2*(initialDistance-radius)):
printf("first gap=%.15g, normal approach=%.15g, stopping scale=%.15g\n",
       evalf(initialDistance-radius),evalf(normalSpeed),evalf(required)):
# At twice the ballistic impact time the ballistic position is interior.
# Any smooth trajectory staying exterior must displace this far from it,
# even if the acceleration changes direction and the normal rotates.
witnessTime := 2*hitTime:
freeDistance := sqrt((a-speed*witnessTime)^2+yPos(first[2])^2):
minimumPeak := 2*(radius-freeDistance)/witnessTime^2:
assertOK(is(88000 < minimumPeak) and is(minimumPeak < 89000),
         "minimum peak acceleration for continuous containment"):
printf("time=%.15g, free depth=%.15g, lower bound on peak acceleration=%.15g\n",
       evalf(witnessTime),evalf(radius-freeDistance),evalf(minimumPeak)):
limitDt := 2*hitTime:
limitCfl := limitDt*sound*xi/support:

hits := entered(shift):
assertOK(evalb(hits={
    [50,77],[58,101],[59,84],[60,86],[60,98],[61,89],[61,90],[61,93],[61,94]
}), "all first midpoint inclusions"):
printf("first=(%d,%d), t_hit=%a = %.15g, dt_limit=%.15g, cfl_limit=%.15g\n",
       first[], hitTime, evalf(hitTime), evalf(limitDt), evalf(limitCfl)):
printf("xi=%a, dt=%a = %.15g, midpoint=%.15g, shift=%.15g\n",
       xi, stepDt, evalf(stepDt), evalf(stageTime), evalf(shift)):

minimumDistance2 := radius^2:
deepest := []:
for row in hits do
    i,j := row[];
    x,y := xPos(i),yPos(j);
    a := x-centerX;
    midpointDistance2 := (a-shift)^2+y^2;
    assertOK(evalb(a>shift and midpointDistance2<radius^2), "still inside at the midpoint");
    if midpointDistance2<minimumDistance2 then
        minimumDistance2 := midpointDistance2;
        deepest := row;
    end if;
    contact := (a-sqrt(radius^2-y^2))/speed;
    depth := radius-sqrt(midpointDistance2);
    printf("row=(%d,%d), position=(%a,%a), t_hit=%.15g, radial_depth=%.15g\n",
           i,j,x,y,evalf(contact),evalf(depth));
end do:
assertOK(evalb(deepest=first), "deepest midpoint inclusion"):
printf("PASS two-stage midpoint geometry on the registered bowShock lattice\n"):
