# Factored Wendland4 and Wendland6 tensor identities at unit support.
read "maple/kernel_profiles.mpl":
check := proc(label, expression)
    if simplify(expression) <> 0 then error "%1 did not simplify to zero",label end if;
end proc:

deficit := 1-r:

# dtheta/dphi on the upper boundary of the disc centred at (-d,0).
axial := rho*cos(phi)-d:
transverse := rho*sin(phi):
r2 := axial^2+transverse^2:
angleRate := (axial*diff(transverse,phi)-transverse*diff(axial,phi))/r2:
check("normal flux equals angular rate",
      angleRate-(r2+rho^2-d^2)/(2*r2)):
check("diagonal difference angular primitive",
      diff(axial*transverse/r2,phi)-(axial^2-transverse^2)*angleRate/r2):
check("mixed angular primitive",
      diff(transverse^2/(2*r2),phi)-axial*transverse*angleRate/r2):

# Radial derivatives in the projected tensor's integrated angular prefixes.
deltaGeom := rho^2-d^2:
sineFactor := sin(u)*cos(u):
xRadial := (deltaGeom-r^2)/(2*d):
yRadial := 2*rho*sineFactor:
drDu := 4*rho*d*sineFactor/r:
for specification in [["Wendland4",5,56/3,0,35/3,0],["Wendland6",7,22,16,25,32]] do
    profileName,p,rate,f2,c2,c3 := op(specification):
    kernelSpec := profiles[profileName]:
    kernelShape := kernelSpec[3](r,1/2):
    factorF := deficit^p*(1+p*r+f2*r^2):
    check("factored W_r/r", diff(kernelShape,r) + rate*r*factorF):
    check("projected inverse-radius remainder",
          factorF-1-r*(deficit^p*(p+f2*r)-add(deficit^j,j=0..p-1))):
    check("projected inverse-square remainder",
          factorF-1-r^2*(f2*deficit^p-add((j+1)*deficit^j,j=0..p-1))):
    check("radial primitive remainder",
          kernelShape-1-r^2*(deficit^(p+1)*(c2+c3*r)-add((j+1)*deficit^j,j=0..p))):
    check("half-arc diagonal difference flux",
          -diff(kernelShape,r)*xRadial*yRadial*drDu/r^2
          +4*rate*rho^2*sineFactor^2*(r^2-deltaGeom)*factorF/r^2):
    check("mixed derivative flux in radius",
          -diff(kernelShape,r)*yRadial^2/(2*r^2)
          -2*rate*rho^2*sineFactor^2*factorF/r):
    # The Cartesian Hessian yields the radial Hessian after subtracting
    # the opposite projected component.
    wxy := subs(r=sqrt(X^2+Y^2),kernelShape):
    check("Cartesian Hessian split", diff(wxy,X$2)
          -subs(r=sqrt(X^2+Y^2),diff(kernelShape,r$2)*X^2/r^2
                                 +diff(kernelShape,r)*Y^2/r^3)):
end do:

# The only inverse-radius contribution to the mixed derivative flux.
rim := (r^2-a^2)*(b^2-r^2):
primitive := -r^4/4+(a^2+b^2)*r^2/2-a^2*b^2*ln(r):
check("mixed pole primitive", diff(primitive,r)-rim/r):
inc := q^2-a^2:
h := (inc/a^2-ln(1+inc/a^2))/(inc/a^2)^2:
check("factored mixed pole endpoint",
      subs(r=q,primitive)-subs(r=a,primitive)-inc^2/2*(b^2/a^2*h-1/2)) assuming a>0,q>a:

printf("PASS factored Wendland4 and Wendland6 tensor primitives\n"):
quit:
