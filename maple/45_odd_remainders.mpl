# Exact half-angle reduction for the two odd elementary remainders.
restart:
m := 9:
C := expand(add(v^k*(2*(1+v)^(2*m-1)-2^(2*k+1)*(1+v)^(2*m-2-2*k))/(2*k+1),k=0..m-1)):
if ldegree(C,v) <> m or degree(C,v) <> 3*m-2 then error "incorrect factor order" end if:
Q := normal(C/(v^m*2^(2*m+1))):
for sigma in [-1,1] do
    primitive := proc(t) local k; return add(sigma^k*t^(2*k+1)/(2*k+1),k=0..m-1) end proc:
    x := 2*z/(1+sigma*z^2);
    if normal(diff(x,z)/(1-sigma*x^2)-2/(1-sigma*z^2))<>0 then
        error "half-angle derivative mismatch";
    end if;
    if normal((2*primitive(z)-primitive(x))/(sigma^m*x^(2*m+1))
              -(1+sigma*z^2)^2*subs(v=sigma*z^2,Q))<>0 then
        error "normalized rational correction mismatch";
    end if;
end do:
Digits := 100:
b := 1-2^(-53):
if evalf(arctanh(b)/b)>=19 then error "binary64 argument bound" end if:
terminal := 2^8*(19/256)^(2*m+3)/((2*m+3)*(1-(19/256)^2)):
if terminal >= 2^(-70) then error "terminal error bound" end if:

read "maple/grazing_occupancy.mpl":
H6 := (1-r)^9*(7+63*r+237*r^2+453*r^3+384*r^4)/156:
atan_part := (add((-1)^k*t^(2*k+1)/(2*k+1),k=0..8)-arctan(t))/t^19:
atanh_part := (arctanh(t)-add(t^(2*k+1)/(2*k+1),k=0..8))/t^19:
for a in [1/256,1/2,7/8,255/256] do
    b := OccupancyCap:-DeflatedEndpointCoefficients(a,H6,r,9);
    full := OccupancyCap:-EndpointCoefficients(a,H6,r);
    q := (1-a)/(1+a); u := t^2/q;
    low := add(b[i+3]*binomial(8,i)*u^i*(1-u)^(8-i),i=0..8);
    rational_part := add(b[j+11]/(1-t^2)^j,j=1..12);
    reconstructed := 2*t*((1-a)^9*low+t^18*(rational_part-b[1]*atan_part+b[2]*atanh_part));
    original := 2*(full[1]*arctan(t)+full[2]*arctanh(t)+t*add(full[j+3]/(1-t^2)^j,j=0..12));
    if normal(reconstructed-original)<>0 then error "deflated endpoint mismatch" end if;
end do:
printf("PASS exact deflated primitive, half-angle identities and terminal bound %.12e\n",evalf(terminal)):
quit:
