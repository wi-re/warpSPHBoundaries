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
