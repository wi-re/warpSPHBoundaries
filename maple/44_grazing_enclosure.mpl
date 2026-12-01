# Positive polynomial moments and a finite-q enclosure for Wendland6.
restart:
read "maple/moment_reference.mpl":

check := proc(label, residual)
    if normal(residual)<>0 then error "failed %1",label end if;
end proc:

Basis := (n,i) -> binomial(n,i)*t^i*(1-t)^(n-i):
for n from 0 to 33 do
    for i from 0 to n do
        check("positive Bernstein multiplication", Basis(n,i)*(left*(1-t)+right*t)
            -left*(n+1-i)*Basis(n+1,i)/(n+1)-right*(i+1)*Basis(n+1,i+1)/(n+1));
    end do;
    check("integrated Bernstein weight", int(expand(Basis(n,0)),t=0..1)-1/(n+1));
end do:

G := proc(k,j)
    local i,l;
    return add(binomial(j,i)*add(binomial(k-i-2*l+7+j,7+j),l=0..floor((k-i)/2)),i=0..min(j,k));
end proc:
for j from 0 to 4 do
    exactSeries := convert(series((1+v)^j/((1-v)^(8+j)*(1-v^2)),v=0,8),polynom);
    check("radial coefficients",exactSeries-add(G(k,j)*v^k,k=0..7));
end do:

# Each factor in B_(8+l)/B_8 is bounded by its partner in B_l.
check("binomial majorant factor", (b+l)/b-(b+8+l)/(b+8)-8*l/(b*(b+8))):

# Compare the exact polynomial bounds to the independent full/partial oracle.
Digits := 150:
w := [7,63,237,453,384]/~156:
C := profiles["Wendland6"][1]:
for sample in [[7/8,-53/8,11/8],[7/8,1/8,8],[63/64,-8,8],[63/64,1/8,8]] do
    a,lo,hi := op(sample);
    q := (1-a)/(1+a); chord := sqrt((1-a)*(1+a));
    s0 := max(lo,-chord); s1 := min(hi,chord);
    z0 := s0/((sqrt(a^2+s0^2)+a)*sqrt(q));
    z1 := s1/((sqrt(a^2+s1^2)+a)*sqrt(q));
    mpoly := k -> int(expand(z^(2*k)*(1-z^2)^9),z=z0..z1);
    front := 2*C*sqrt(q)*(1-a)^9;
    lower := front*add(q^k*mpoly(k)*add(w[j+1]*a^j*G(k,j),j=0..4),k=0..7);
    vmax := q*max(z0^2,z1^2);
    width := front*16*binomial(20,12)*add(w[j+1]*a^j,j=0..4)*q^8*mpoly(8)/(1-vmax)^13;
    exact := MomentReference:-OccupancyFlux(op(sample),"Wendland6");
    if evalf(exact-lower)<0 or evalf(lower+width-exact)<0 then error "cap escaped polynomial bounds" end if;
end do:

printf("PASS exact Bernstein products, radial coefficients and grazing enclosures\n"):
quit:
