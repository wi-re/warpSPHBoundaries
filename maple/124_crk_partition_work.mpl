restart:
# Symbolic local integrands for one component. zi is the derivative
# of the source centred at xi, with respect to evaluation coordinate.
S := add(w[j],j=1..3):
phi := i -> w[i]/S:
Pbar := add(p[i]*phi(i),i=1..3):
A := (i,j) -> w[i]*z[j]/S^2:
derivative := proc(f) local k; add(diff(f,w[k])*z[k],k=1..3) end proc:
dParticle := (f,j) -> -diff(f,w[j])*z[j]:
check := proc(expr) if normal(expr)<>0 then error "nonzero %1",expr end if end proc:
for i to 3 do
    check(derivative(phi(i))-add(A(j,i)-A(i,j),j=1..3));
    check(dParticle(phi(i),i)+add(A(j,i),j=1..3)-A(i,i));
    F[i] := add(p[j]*dParticle(phi(j),i),j=1..3);
    check(F[i]-(Pbar-p[i])*z[i]/S);
    check(F[i]-add(p[j]*A(j,i)-p[i]*A(i,j),j=1..3)+p[i]*derivative(phi(i)));
    check(add(v[j]*dParticle(phi(i),j),j=1..3)-add((v[j]-v[i])*A(i,j),j=1..3)+v[i]*derivative(phi(i)));
    check(subs({p[1]=P0,p[2]=P0,p[3]=P0},F[i]));
    for j to 3 do if i<>j then check(dParticle(phi(i),j)-A(i,j)) end if end do;
end do:
check(add(F[i],i=1..3)+derivative(Pbar));
check(add(F[i]*v[i],i=1..3)-add(p[i]*add(v[j]*dParticle(phi(i),j),j=1..3),i=1..3));
prod := mul(1-t*a[i],i=1..3):
check(add(int(normal(prod*a[i]/(1-t*a[i])),t=0..1),i=1..3)-1+subs(t=1,prod));
printf("PASS partition force, reciprocal split, pressure work, sum and polynomial identity\n"):
