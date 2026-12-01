# Exact difference of two straight-edge fluxes, evaluated on distinct edge
# geometries with the same orientation. Reverse one edge when summing a loop.
restart:
read "maple/edge_primitives.mpl":
check := proc(label, expr)
    if normal(expr) <> 0 then error "failed %1", label end if;
end proc:

check("product difference", (a+da)*(b+db)-a*b-(da*b+(a+da)*db)):
check("quotient difference", (a+da)/(b+db)-a/b-(da-a/b*db)/(b+db)):
check("projected radius difference", ((d+dd)^2+(s+ds)^2)-(d^2+s^2)
      -(dd*(2*d+dd)+ds*(2*s+ds))):

# Independent analytic power integrals with endpoint clipping already done.
R := 1:
d0 := 3/5: d1 := d0+2^(-20):
lo0 := 1/16: lo1 := lo0-2^(-18):
hi0 := 3/8: hi1 := hi0+2^(-19):
moment := proc(k,m,lo,hi,d)
    option remember;
    local j;
    return add(binomial(k,j)*R^(k-j)*(-1)^j*(
        EdgePrimitives:-Monomial(0,j-m,hi,d)-EdgePrimitives:-Monomial(0,j-m,lo,d)),j=0..k);
end proc:
leftMoment := (k,m) -> moment(k,m,lo0,hi0,d0):
difference := (k,m) -> moment(k,m,lo1,hi1,d1)-leftMoment(k,m):
endpoint := (s,d,k) -> s*(R-sqrt(d^2+s^2))^k:
Digits := 100:
agree := proc(label, actual, expected)
    if abs(evalf(actual-expected)) > 10^(-83) then error "failed %1", label end if;
end proc:

# T, U and V denote weights 1, 1/r and 1/r^2 on (R-r)^k.
dT := evalf(difference(0,0)): dU := evalf(difference(0,1)): dV := evalf(difference(0,2)):
for k from 0 to 12 do
    agree("T difference",dT,difference(k,0)):
    agree("U difference",dU,difference(k,1)):
    agree("V difference",dV,difference(k,2)):
    agree("signed Laplacian flux difference", (d1-d0)*leftMoment(k,1)+d1*dU,
          d1*moment(k,1,lo1,hi1,d1)-d0*leftMoment(k,1)):
    agree("signed occupancy seed difference", (d1-d0)*leftMoment(k,2)+d1*dV,
          d1*moment(k,2,lo1,hi1,d1)-d0*leftMoment(k,2)):
    jump := endpoint(hi1,d1,k+1)-endpoint(lo1,d1,k+1)
           -endpoint(hi0,d0,k+1)+endpoint(lo0,d0,k+1):
    dTnext := evalf((jump+(k+1)*(R*dT-(d1-d0)*(d1+d0)*leftMoment(k,1)-d1^2*dU))/(k+2)):
    dV := R*dV-dU: dU := R*dU-dT: dT := dTnext:
end do:

# Outward n dℓ = (dy,-dx). Bxy-Byx on a single directed edge
# equals -∫r W(r) dr. The endpoint potential telescopes on each closed loop.
rad := sqrt(x(t)^2+y(t)^2):
gauge := -w(rad)*(y(t)*diff(y(t),t)+x(t)*diff(x(t),t)):
check("off-diagonal boundary difference",simplify(gauge+w(rad)*rad*diff(rad,t))):
printf("PASS straight-edge flux differences at distinct endpoints and closed affine gauge\n"):
