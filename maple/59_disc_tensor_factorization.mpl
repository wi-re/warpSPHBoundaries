# Factored Wendland6 tensor identities at unit support.
read "maple/kernel_profiles.mpl":
check := proc(label, expression)
    if simplify(expression) <> 0 then error "%1 did not simplify to zero",label end if;
end proc:

kernelSpec := profiles["Wendland6"]:
kernelShape := kernelSpec[3](r,1/2):
deficit := 1-r:
factorF := deficit^7*(1+7*r+16*r^2):
check("factored W_r/r", diff(kernelShape,r) + 22*r*factorF):
check("projected inverse-radius remainder",
      factorF-1-r*(deficit^7*(7+16*r)-add(deficit^j,j=0..6))):
check("projected inverse-square remainder",
      factorF-1-r^2*(16*deficit^7-add((j+1)*deficit^j,j=0..6))):
check("radial primitive remainder",
      kernelShape-1-r^2*(deficit^8*(25+32*r)-add((j+1)*deficit^j,j=0..7))):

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
check("half-arc diagonal difference flux",
      -diff(kernelShape,r)*xRadial*yRadial*drDu/r^2
      +88*rho^2*sineFactor^2*(r^2-deltaGeom)*factorF/r^2):
check("mixed derivative flux in radius",
      -diff(kernelShape,r)*yRadial^2/(2*r^2)
      -44*rho^2*sineFactor^2*factorF/r):

# The only inverse-radius contribution to the mixed derivative flux.
rim := (r^2-a^2)*(b^2-r^2):
primitive := -r^4/4+(a^2+b^2)*r^2/2-a^2*b^2*ln(r):
check("mixed pole primitive", diff(primitive,r)-rim/r):
inc := q^2-a^2:
h := (inc/a^2-ln(1+inc/a^2))/(inc/a^2)^2:
check("factored mixed pole endpoint",
      subs(r=q,primitive)-subs(r=a,primitive)-inc^2/2*(b^2/a^2*h-1/2)) assuming a>0,q>a:

# The Cartesian Hessian yields radial Hessian after the opposite projected term.
wxy := subs(r=sqrt(X^2+Y^2),kernelShape):
check("Cartesian Hessian split", diff(wxy,X$2)
      -subs(r=sqrt(X^2+Y^2),diff(kernelShape,r$2)*X^2/r^2
                             +diff(kernelShape,r)*Y^2/r^3)):
printf("PASS factored Wendland6 tensor primitives\n"):
quit:
