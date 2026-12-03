restart:
read "maple/capped_cylinder_additional_reference.mpl":
Digits:=60:

check:=proc(label,residual)
    if not is(abs(evalf(residual))<10^(-50)) then error "%1: %2",label,residual end if;
end proc:

# Entire support footprint is present. Derive the slab trace independently
# by differentiating its exact horizontal integral in the upper height.
W:=21/(2*Pi)*(1-r)^4*(1+4*r):
halfSlab:=2*Pi*(int(r*W,r=0..1/2)-subs(r=1/2,W)/4):
slab:=extendedAxial("Wendland2",2,3/4,0,1/2):
check("direct weighted slab Hessian",slab[6]-halfSlab):
check("linear cone from horizontal annuli",axialConeGradient(2,3/4,0,1/2)-1/2):
offset:=extendedAxial("Wendland2",1/2,3/4,0,1/2):
rawGradient:=capTrace("Wendland2",1/2,3/4,0)-capTrace("Wendland2",1/2,3/4,1/2):
check("radial second derivative axial decomposition",
      offset[3]-cappedFirstAxial("laplacian","Wendland2",1/2,3/4,0,1/2)-2*rawGradient):
check("radial second derivative mixed decomposition",offset[4]-offset[2]
      -2*cappedMixedXZ("Wendland2",1/2,3/4,0,1/2)):
printf("PASS additional signed cap profiles for mixed bulk, cone and weighted Hessian\n"):
