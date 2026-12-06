# Flat-wall affine pressure contribution at the first row of the matched tank.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):

# Scale the support to one. The first particle is half a lattice interval
# outside the flat floor, and the support spans four intervals.
solid := ["polygon", [[[-2,-2],[2,-2],[2,0],[-2,0]]]]:
d := 1/8:
lambda := MomentReference:-Moment(solid,[0,d],1,"Wendland2","W",[0,0]):
if not evalb(0 < evalf(lambda) and evalf(lambda) < 1/2) then
    error "unexpected exterior half-space occupancy";
end if:

# Pressure is anchored at the plane. Integration by parts of
# (y - y_floor) grad_x W leaves the occupancy in the vertical component.
# Gravity and first-row density below are the exact FP32 stage values.
g := 10286531/1048576:
rhoi := 1053737/1048576:
printf("occupancy = %.16g\n", evalf[22](lambda)):
printf("vertical affine pressure acceleration = %.16g\n", evalf[22](g*lambda/rhoi)):
printf("PASS flat floor affine-pressure reference\n"):

# The offset diagnostic changes only the analytic plane. Its FP32 floor
# coordinate is -16651345/16777216, and the first fluid row is at -63/64.
# Divide their difference by h=1/16 to reproduce the stored clearance.
dInset := 136273/1048576:
normalizedW := q -> 7/Pi*(1-q)^4*(1+4*q):
for row from 0 to 3 do
    sampled := 0:
    for i from -3 to 3 do
        for j from row+1 to 3 do
            if i^2 + j^2 < 16 then
                sampled := sampled + normalizedW(sqrt(i^2+j^2)/4)/16;
            end if;
        end do;
    end do;
    authored := MomentReference:-Moment(solid,[0,d+row/4],1,"Wendland2","W",[0,0]);
    inset := MomentReference:-Moment(solid,[0,dInset+row/4],1,"Wendland2","W",[0,0]);
    printf("row %d wall contribution / rho0: sampled %.12g, authored %.12g, inset %.12g\n",
           row+1, evalf[22](sampled), evalf[22](authored), evalf[22](inset));
    if row=0 and abs(evalf[22](inset-sampled)) > 1/10^6 then
        error "offset does not match the first-row lattice sum at the recorded clearance";
    end if;
end do:
edge := gap -> MomentReference:-EdgeGradient([2,0],[-2,0],[0,gap],1,"Wendland2")[2]:
# Constant unit pressure contributes -2*grad(W)/rho_i. Scale by 1/h
# because the reference integrals above use unit support.
printf("first-row change in unit-pressure vertical acceleration = %.12g\n",
       evalf[22](-32*(edge(dInset)-edge(d))/rhoi)):
printf("PASS offset floor reference\n"):

# The initialized pressure is linear with p(0)=0 and rho0=1. The centres
# of the first sampled wall and fluid rows straddle the floor equally.
referencePressure := y -> -981/100*y:
floorY := -127/128:
if referencePressure(floorY) <> (referencePressure(-1)+referencePressure(-63/64))/2 then
    error "the two particle rows do not bracket the floor symmetrically";
end if:
printf("initial floor pressure = %.14g\n", evalf[22](referencePressure(floorY))):
printf("initial first fluid row pressure = %.14g\n", evalf[22](referencePressure(-63/64))):
printf("initial first sampled wall row pressure = %.14g\n", evalf[22](referencePressure(-1))):
# Exact equilibrium for the isothermal EOS, with c0^2=1962 and the same
# p(0). This difference is present in the prescribed initial field itself.
printf("isothermal equilibrium floor pressure = %.14g\n", evalf[22](1962*(exp(-floorY/200)-1))):
printf("PASS hydrostatic floor pressure references\n"):

# Check the contact-anchored affine integral directly as an area moment.
# On this plane the linear pressure coefficient is lambda on both axes.
for row from 0 to 3 do
    clearance := d+row/4:
    query := [0,clearance]:
    G := MomentReference:-Gradient(solid,query,1,"Wendland2"):
    Cy := MomentReference:-Gradient(solid,query,1,"Wendland2",[0,1]):
    Cx := MomentReference:-Gradient(solid,query,1,"Wendland2",[1,0]):
    normalCoefficient := Cy[2]+clearance*G[2]:
    occupancy := MomentReference:-Moment(solid,query,1,"Wendland2","W",[0,0]):
    if max(abs(evalf[30](normalCoefficient-occupancy)), abs(evalf[30](Cx[1]-occupancy)),
           abs(evalf[30](Cy[1]+clearance*G[1])), abs(evalf[30](Cx[2]))) > 1/10^24 then
        error "contact-relative affine integral disagrees with the flat-wall identity", row+1;
    end if;
    printf("row %d contact-relative affine normal coefficient = %.16g\n", row+1, evalf[22](normalCoefficient));
end do:
printf("PASS contact-relative pressure gradient on the four floor rows\n"):

# Compare the exact area integral on the solid side with the finite
# gradient sum on the tank's square fluid lattice. The hydrostatic setup
# changes particle densities while keeping their initial masses fixed.
tankDx := 1/64:
tankH := 4*tankDx:
densityFP32 := height -> 1 + round(-height/200*2^23)/2^23:
for row from 0 to 3 do
    queryY := floorY+(row+1/2)*tankDx:
    wallGradient := MomentReference:-Gradient(solid,[0,d+row/4],1,"Wendland2")[2]/tankH:
    fixedVolumeSum := 0:
    hydrostaticSum := 0:
    for i from -3 to 3 do
        for j from -row to 3 do
            if i^2+j^2 < 16 then
                # grad_i W_y times the area of a single lattice cell.
                pairGradient := (140/Pi)*tankDx^2/tankH^3*(j/4)*(1-sqrt(i^2+j^2)/4)^3:
                fixedVolumeSum := fixedVolumeSum+pairGradient:
                hydrostaticSum := hydrostaticSum+pairGradient/densityFP32(queryY+j*tankDx):
            end if;
        end do;
    end do;
    printf("gradient row,%d,%.16g,%.16g,%.16g\n", row+1, evalf[22](wallGradient),
           evalf[22](fixedVolumeSum), evalf[22](hydrostaticSum));
end do:
printf("PASS wall integral and discrete fluid gradient references\n"):

# Keep the first query, kernel radius, wall and pressure fixed. The two
# rectangles tile the support. Integrate the fluid with the same analytic
# reference used for the solid, then refine only the fluid midpoint sum.
fluid := ["polygon",[[[-2,0],[2,0],[2,2],[-2,2]]]]:
fluidG := MomentReference:-Gradient(fluid,[0,d],1,"Wendland2")[2]:
solidG := edge(d):
fluidC := MomentReference:-Gradient(fluid,[0,d],1,"Wendland2",[0,1])[2]:
solidC := MomentReference:-Gradient(solid,[0,d],1,"Wendland2",[0,1])[2]:
if max(abs(evalf[30](fluidG+solidG)),abs(evalf[30](fluidC+solidC-1)),
       abs(evalf[30](fluidC-d*solidG-(1-lambda)))) > 1/10^24 then
    error "two-sided planar pressure identities failed"
end if:
printf("exact fluid and solid: affine slope fraction with contact pressure %.12g, with affine pressure %.12g\n",
       evalf[22](fluidC-d*solidG),evalf[22](fluidC+solidC)):
for subdivisions in [1,3,5,9] do
    # Odd subdivisions keep the original query on the finer lattice.
    n := 4*subdivisions:
    fluidSum := 0:
    for j from -(subdivisions-1)/2 to n-1 do
        for i from -n+1 to n-1 do
            if i^2+j^2<n^2 then
                fluidSum := fluidSum+evalf[22](140/Pi*j/n^3*(1-sqrt(i^2+j^2)/n)^3);
            end if;
        end do;
    end do;
    printf("fixed support: subdivisions %d, unit pressure acceleration %.12g\n",
           subdivisions,evalf[22](-2*(solidG+fluidSum)/tankH));
end do:
printf("PASS continuous fluid and wall pressure identities\n"):

# Midpoint half-lattice interpolation error at fixed query height z/h=1/4.
# Euler-Maclaurin gives 1/24 times the normal derivative of the kernel
# integrated along the wall as the coefficient of (dx/h)^2.
height := 1/4:
radiusOnWall := sqrt(x^2+height^2):
rowSlope := -height*D(normalizedW)(radiusOnWall)/radiusOnWall:
midpointCoefficient := int(simplify(rowSlope),x=0..sqrt(1-height^2))/12:
printf("Wendland2 midpoint interpolation coefficient at z/h=1/4: %.14g\n",
       evalf[22](midpointCoefficient)):
