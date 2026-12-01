# Exact real interval reductions for straight-edge traces and occupancy.
restart:
check := proc(label, residual)
    if normal(residual) <> 0 then error "failed %1", label end if;
end proc:

# z in [-1,1], q=p^2; rm,sm are the radius and abscissa at
# the midpoint in hyperbolic angle. Both s and r are in support units.
q := p^2:
den := 1-q*z^2:
s := (sm*(1+q*z^2)+2*rm*p*z)/den:
r := (rm*(1+q*z^2)+2*sm*p*z)/den:
check("radial invariant", r^2-s^2-(rm^2-sm^2)):
check("centred differential", diff(s,z)/r-2*p/den):
eta := (subs(z=1,s)-subs(z=-1,s))/(subs(z=1,r)+subs(z=-1,r)):
check("half-angle span", eta-2*p/(1+p^2)):
Dpoly := (R-r)*den:
check("deficit numerator", Dpoly-((R-rm)-2*p*sm*z-(R+rm)*q*z^2)):
ends := [subs(z=-1,Dpoly),subs(z=1,Dpoly)]:
check("small constant from endpoint deficits", R-rm-(ends[1]+ends[2])/2-(R+rm)*q):
check("small linear term from endpoint deficits", -2*p*sm-(ends[2]-ends[1])/2):

# The rational derivative gives a finite reduction in denominator order.
# The base A_m(q) on [0,1] follows from A_0=atanh(p)/p.
for m from 0 to 13 do
    check("downward base recurrence", z^(2*m)/den-z^(2*m)-q*z^(2*m+2)/den);
    for j from 1 to 13 do
        check("denominator recurrence", diff(z^(2*m+1)/den^j,z)
              -2*j*z^(2*m)/den^(j+1)-(2*m+1-2*j)*z^(2*m)/den^j);
    end do;
end do:
check("elementary seed", diff(arctanh(p*z)/p,z)-1/den):

# Alternative same-side Euler coordinate, anchored at endpoint (b,rb),
# with t increasing towards the other endpoint. Radius R is unrestricted.
w := 1+x*t:
A := (rb+b)/2: B := (rb-b)/2:
re := A/w+B*w: se := A/w-B*w:
check("Euler radial invariant", re^2-se^2-(rb^2-b^2)):
check("Euler measure for occupancy", -diff(se,t)/re^2-x/(A+B*w^2)):
check("Euler deficit", (R-re)*w-((R-rb)+(R-rb+b)*x*t-B*x^2*t^2)):
printf("PASS centred rational moments and one-sided occupancy substitution\n"):
