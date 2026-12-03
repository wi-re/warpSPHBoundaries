# Check the incomplete logarithmic dependency of a physical W2 transverse gradient.
restart:
read "maple/cylinder_reference.mpl":
Digits:=65:
check:=proc(label,residual)
    if not evalb(simplify(residual)=0) then error "%1: %2",label,residual end if;
end proc:

W:=1-10*r^2+20*r^3-15*r^4+4*r^5:
axial:=add(coeff(W,r,j)*CylinderReference:-AxialPrimitive(0,j,u,z),j=0..5):
logCoefficient:=15*u^2/2+5*u^3/4:
check("side axial polynomial",
      simplify(diff(axial,z)-subs(r=sqrt(u+z^2),W),symbolic) assuming u>0):
check("side log coefficient",coeff(subs(arcsinh(z/sqrt(u))=L,expand(axial)),L)-logCoefficient):

# R=1/2, d=3/4, upper cap 1/2. The junction is strictly inside the physical arc.
a:=1/16: b:=25/16: c:=1/2: U:=1-c^2:
M:=(a+b)/2: N:=(b-a)/2:
conic:=(u-a)*(b-u):
Q:=expand((M-u)/N*logCoefficient):
mean:=expand(int(subs(u=M-N*cos(phi),Q),phi=0..Pi)/Pi):
check("nonzero log mean",mean+46665/8192):
offset:=1/2^2-3^2/4^2:
laplacianLog:=(u+offset)*(30*u+15*u^2/2):
occupancyLog:=(u+offset)*(5*u^2/4+5*u^3/32):
check("ordinary Laplacian log mean",int(expand(subs(u=M-N*cos(phi),laplacianLog)),
      phi=0..Pi)/Pi-28245/1024):
check("occupancy log mean",int(expand(subs(u=M-N*cos(phi),occupancyLog)),
      phi=0..Pi)/Pi-89175/65536):
primitive:=0:
residual:=expand(Q-mean):
for j from 3 by -1 to 0 do
    mode:=-coeff(residual,u,j+1)/(j+1);
    primitive:=primitive+mode*u^j;
    residual:=expand(residual-mode*(j*u^(j-1)*conic+u^j*diff(conic,u)/2));
end do:
check("all remaining log modes are conic derivatives",residual):
check("cap and support logs are continuous at the junction",
      convert(subs(u=U,arcsinh(c/sqrt(u))-arccosh(1/sqrt(u))),ln)):
check("height derivative of cap logarithm",
      simplify(diff(arcsinh(z/sqrt(u)),z)-1/sqrt(u+z^2),symbolic) assuming u>0):

parameter:=(b-a)/(b+c^2):
startSine:=sqrt((b-U)/(b-a)):
nearSine:=sqrt((U-a)/(b-a)):
realDerivative:=2/sqrt(b+c^2)*(EllipticK(sqrt(parameter))-EllipticF(startSine,sqrt(parameter))):
imaginaryModulusDerivative:=2/sqrt(a+c^2)*EllipticF(nearSine,sqrt(-(b-a)/(a+c^2))):
if not is(abs(evalf(realDerivative-imaginaryModulusDerivative))<10^(-58)) then
    error "the incomplete period charts disagree"
end if:
if not (is(a<U) and is(U<1) and is(1<b)
        and is(evalf(realDerivative)<evalf(2*EllipticK(sqrt(parameter))/sqrt(b+c^2)))) then
    error "the witness requires two incomplete parts"
end if:
# Even nonnegative radial powers and any even axial degree reduce to
# polynomial cap terms and polynomial times square-root sphere terms.
for radialDegree from 0 to 5 do
    for axialHalfDegree from 0 to 4 do
        axialPower:=2*axialHalfDegree;
        axialPolynomial:=add(binomial(radialDegree,j)*u^(radialDegree-j)
                      *z^(axialPower+2*j+1)/(axialPower+2*j+1),j=0..radialDegree);
        check("even radial/axial primitive",diff(axialPolynomial,z)-z^axialPower*(u+z^2)^radialDegree);
    end do;
end do:
printf("PASS W2 capped cylinder transverse gradient has nonzero log mean %a and incomplete derivative %.20e\n",
       mean,evalf(realDerivative)):
