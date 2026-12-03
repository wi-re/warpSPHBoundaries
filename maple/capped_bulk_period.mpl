# Check the incomplete logarithmic dependency of a physical W2 transverse gradient.
restart:
read "maple/cylinder_reference.mpl":
Digits:=65:
check:=proc(label,residual)
    if not evalb(simplify(residual)=0) then error "%1: %2",label,residual end if;
end proc:

W:=1-10*r^2+20*r^3-15*r^4+4*r^5:
# The implemented occupancy flux is compact, so its divergence differs
# from the kernel by a constant inside the ball. Restore that volume once.
Q:=expand(int(s^2*subs(r=s,W),s=0..r)/r^3):
P:=expand(Q-subs(r=1,Q)):
capProfile:=v/14+v^2/7+5*v^3/21+5*v^4/14-v^5/2:
check("occupancy cap polynomial", P-subs(v=1-r,capProfile)):
check("occupancy divergence and volume", 3*P+r*diff(P,r)+1/14-W):
check("occupancy flux at sphere", subs(r=1,P)):
lapProfile:=diff(W,r)/r:
check("Laplacian cap tail",int(subs(r=s,lapProfile)*s,s=r..1)+W):
check("Laplacian divergence",3*lapProfile+r*diff(lapProfile,r)-diff(W,r,r)-2*diff(W,r)/r):
# dA = 2 R dz du/sqrt(D) includes the reflected half of the cylinder side.
nx:=(u-dist^2-rad^2)/(2*rad*dist):
x:=(u+dist^2-rad^2)/(2*dist):
check("transverse query-gradient side measure",-2*rad*nx-(dist^2+rad^2-u)/dist):
check("radial flux side measure",2*rad*(x*nx+(u-x^2)/rad)-(u+rad^2-dist^2)):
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
# Propagate one representable spacing of the bare period alone, keeping
# every algebraic term exact. Both signed caps here saturate the same side.
spacingImpact:=proc(R,d)
    local a,span,t,ell,P,p,coeffs,avg,k,exp2,normalization;
    a:=(d-R)^2; span:=4*d*R;
    ell:=CylinderReference:-InfiniteWeight("log",d,R,1);
    exp2:=floor(evalf(ln(ell)/ln(2)));
    normalization:=2*21/(2*Pi);
    for P in [[(u+R^2-d^2)*(5*u^2/4+5*u^3/32),"occupancy"],
              [(d^2+R^2-u)/d*(15*u^2/2+5*u^3/4),"gradient-x"],
              [(u+R^2-d^2)*(30*u+15*u^2/2),"laplacian"]] do
        coeffs:=expand(subs(u=a+span*t,P[1]));
        avg:=add(coeff(coeffs,t,k)*binomial(2*k,k)/4^k,k=0..degree(coeffs,t));
        for p in [24,53] do
            printf("SPACING %a %a %s %d %.10e\n",R,d,P[2],p,evalf(abs(normalization*avg)*2^(exp2+1-p)));
        end do;
    end do;
end proc:
spacingImpact(8,33/4): spacingImpact(128,513/4):
printf("PASS W2 capped cylinder transverse gradient has nonzero log mean %a and incomplete derivative %.20e\n",
       mean,evalf(realDerivative)):
