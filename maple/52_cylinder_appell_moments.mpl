restart:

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

printf("PASS conic and beta moment identities\n"):
