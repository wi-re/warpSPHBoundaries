restart:
read "maple/carlson_third_reference.mpl":
read "maple/carlson_reference.mpl":

check := proc(ok, label)
    if not ok then error "%1", label end if
end proc:

# Sign of beta^2-alpha^2 with x=sx^2, y=sy^2, z=sz^2.
shift := sx*(sy+sz)+sy*sz:
alpha := p*(sx+sy+sz)+sx*sy*sz:
check(expand(p*(p+shift)^2-alpha^2-(p-sx^2)*(p-sy^2)*(p-sz^2))=0,
      "circular RC in both ordered charts"):

# Substitute t=mu*(1/v-1) in the defining integrals. Expand their
# normalized products in v and integrate each monomial with weight h*v^(h-1).
integratedTail := proc(product, h)
    local poly, j;
    poly := convert(series(product, v=0, 6), polynom);
    expand(add(h*coeff(poly, v, j)/(j+h), j=0..5));
end proc:
thirdTail := (e2, e3, e4, e5) -> 1-3*e2/14+e3/6+9*e2^2/88-3*e4/22-9*e2*e3/52+3*e5/26:

dz := -dx-dy:
e2 := dx*dy-dz^2: e3 := dx*dy*dz:
check(expand(integratedTail(1/sqrt((1-dx*v)*(1-dy*v)*(1-dz*v)), 1/2)
             -(1-e2/10+e3/14+e2^2/24-3*e2*e3/44))=0, "RF degree-five tail"):

dz := -(dx+dy)/3:
e2 := dx*dy-6*dz^2: e3 := (3*dx*dy-8*dz^2)*dz:
e4 := 3*(dx*dy-dz^2)*dz^2: e5 := dx*dy*dz^3:
check(expand(integratedTail(1/(sqrt((1-dx*v)*(1-dy*v)*(1-dz*v))*(1-dz*v)), 3/2)
             -thirdTail(e2,e3,e4,e5))=0, "RD degree-five tail"):

dz := 'dz': dp := -(dx+dy+dz)/2:
e2 := dx*dy+(dx+dy)*dz-3*dp^2: e3 := dx*dy*dz+dp*(2*e2+4*dp^2):
e4 := (2*dx*dy*dz+dp*(e2+3*dp^2))*dp: e5 := dx*dy*dz*dp^2:
check(expand(integratedTail(1/(sqrt((1-dx*v)*(1-dy*v)*(1-dz*v))*(1-dp*v)), 3/2)
             -thirdTail(e2,e3,e4,e5))=0, "RJ degree-five tail"):

# The small-r bound uses the positive rational integral after t=v^2.
assume(r>0,r<1):
check(is(simplify(int(2*r/((1+v^2)*(r+v^2)),v=0..infinity)-Pi*sqrt(r)/(1+sqrt(r)))=0),
      "integrated one-sided remainder bound"):

Digits:=80:
reference := CarlsonEndpoint(0,1,1):
check(max(seq(abs(evalf(reference[i]-[Pi/2,3*Pi/4,Pi/2,Pi/2][i])),i=1..4)) < 10^(-65),
      "zero parameter RF, RD, F and E"):
reference := CarlsonEndpoint(1/4,1/4,sqrt(3)/2):
f := ln(2+sqrt(3)):
check(max(seq(abs(evalf(reference[i]-[2*f/sqrt(3),8*f/sqrt(3)-4,f,sqrt(3)/2][i])),i=1..4)) < 10^(-65),
      "unit parameter RF, RD, F and E"):
for q in [1/256,1/4,3/4,1] do
    rd := CarlsonEndpoint(0,q,1)[2];
    check(abs(evalf(CylinderRJ(q,1)-rd)) < 10^(-65),"complete RD degeneration")
end do:
for x in [0,1/4,15/16,1] do
    rd := CarlsonEndpoint(x,1,sqrt(1-x))[2];
    check(abs(evalf(CapRJ(1,1,x)-rd)) < 10^(-65),"cap RD degeneration")
end do:
check(evalf(RootRC(0,1)-Pi/2)=0,"circular RC axis"):
check(abs(evalf(RootRC(1/2,1)-2*Pi/(3*sqrt(3)))) < 10^(-65),"circular RC interior"):
check(abs(evalf(CapRJ(1/4,1,0)-2*Pi)) < 10^(-65),"positive characteristic control"):
check(abs(evalf(CylinderRJ(1,1/4)-2*Pi)) < 10^(-65),"negative characteristic control"):
# Characteristic change used by CylinderRJ for n<-1, against the direct
# Legendre form with the ordinary modulus.
for nk in [[-2,1/3],[-5,3/5],[-1000,9/10],[-10^8,1/2]] do
    n, k := op(nk);
    check(abs(evalf(EllipticPi(n,k)+EllipticPi(k^2/n,k)-EllipticK(k)
                    -Pi/2*sqrt(n/((1-n)*(n-k^2))))) < 10^(-65),
          "complete characteristic change");
end do:
for qr in [[1/32,1/32],[1/2,1/4096],[31/32,1/3],[1/1024,7/8]] do
    q, r := op(qr);
    check(abs(evalf(CylinderRJ(q,r)
                    -3*(EllipticK(sqrt(1-q))-EllipticPi(1-1/r,sqrt(1-q)))/((1-r)*sqrt(r))))
          < 10^(-65)*abs(evalf(CylinderRJ(q,r))), "complementary cylinder form");
end do:
Digits:=420:
for exponent in [24,149,1074] do
    complement := 2^(-exponent);
    independent := 3*Pi/(2*sqrt(complement)*(1+sqrt(complement)));
    check(abs(evalf(CylinderRJ(1,complement)/independent-1)) < 10^(-65),
          "complete tiny-r control");
    check(abs(evalf(CapRJ(complement,1,0)/independent-1)) < 10^(-65),
          "cap tiny-P control");
end do:
printf("PASS Carlson duplication tails, third-kind bounds and independent controls\n"):
