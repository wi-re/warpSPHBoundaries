restart:
read "maple/capped_axial_restrictions_reference.mpl":
Digits:=55:

check:=proc(label,a,b)
    if not is(abs(evalf(a-b))<10^(-45)) then error "%1: %2 versus %3",label,a,b end if;
end proc:
check("normalized W2 full-ball pressure half-space",restrictedAxisPressure("Wendland2",2,-1,1,0,1),1/2):
check("normalized W2 rigid axial approach",restrictedAxisApproach("Wendland2",2,-1,1,1,0),-7/3):
check("normalized W2 axial strain",restrictedAxisApproach("Wendland2",2,-1,1,1,1),-19/12):
check("normalized W2 opposite axial strain",restrictedAxisApproach("Wendland2",2,-1,1,-1,1),19/12):
if positiveAxialCells(z*(1/4+z),z,-1/2,3/4)<>[[-1/2,-1/4],[0,3/4]]
   or positiveAxialCells(-z^2,z,-1,1)<>[]
   or positiveAxialCells(-1,z,-1,1)<>[] then error "signed gate roots" end if:
printf("PASS independent spherical-band references for axial pressure and approach\n"):
