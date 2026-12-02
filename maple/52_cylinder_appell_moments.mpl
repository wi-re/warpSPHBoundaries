restart:
read "maple/cylinder_reference.mpl":

check := proc(ok, label)
    if not ok then error "%1", label end if
end proc:

# Conic moments, and the two inexpensive incomplete-beta recurrences.
for j from 0 to 3 do
    for k from 1 to 5 do
        actualDerivative := diff(v^(2*j+1)*(a+c*v^2)^k,v);
        derivedDerivative := (2*j+2*k+1)*v^(2*j)*(a+c*v^2)^k
               -2*k*a*v^(2*j)*(a+c*v^2)^(k-1);
        check(expand(actualDerivative-derivedDerivative)=0,"lower conic power identity");
        actualDerivative := diff(w^(k+1/2)*(1-w)^(j+1/2),w);
        derivedDerivative := (k+1/2)*w^(k-1/2)*(1-w)^(j-1/2)
               -(k+j+1)*w^(k+1/2)*(1-w)^(j-1/2);
        residual := simplify(actualDerivative-derivedDerivative) assuming 0<w,w<1;
        check(residual=0,"upper beta power identity");
    end do
end do:

# For a complete low ring the Taylor moments are terminating Gauss
# polynomials. Compare the three sums directly with Maple Appell F3.
Digits:=70:
q:=1/4: lam:=1/4:
moment := k -> Pi*q^k*hypergeom([-k,1/2],[1],1-lam):
binomialHalf := k -> binomial(2*k,k)/4^k:
aTerm := k -> binomialHalf(k)/(2*k+1):
d0:=1/8: radius0:=3/8:
referenceValues := [
    Pi*ln(4/(sqrt(q)+sqrt(q*lam)))-add(binomialHalf(k)/(2*k)*moment(k),k=1..44),
    Pi*EllipticK(sqrt(1-lam))/sqrt(q)-add(aTerm(k)*moment(k),k=0..44),
    Pi*sqrt(q)*EllipticE(sqrt(1-lam))-add(aTerm(k)*moment(k+1),k=0..44)
]:
labels := ["log","angle0","angle1"]:
for j to 3 do
    exactVal := CylinderReference:-InfiniteWeight(labels[j],d0,radius0,1);
    check(is(abs(evalf(referenceValues[j]-exactVal))<10^(-24)),"whole-ring Appell control");
end do:
printf("PASS conic and beta moments and independent whole-ring Appell controls\n"):
