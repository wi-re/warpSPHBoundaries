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

# The small-r bound uses the positive rational integral after t=v^2.
assume(r>0,r<1):
check(is(simplify(int(2*r/((1+v^2)*(r+v^2)),v=0..infinity)-Pi*sqrt(r)/(1+sqrt(r)))=0),
      "integrated one-sided remainder bound"):

Digits:=80:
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
Digits:=420:
for exponent in [24,149,1074] do
    complement := 2^(-exponent);
    independent := 3*Pi/(2*sqrt(complement)*(1+sqrt(complement)));
    check(abs(evalf(CylinderRJ(1,complement)/independent-1)) < 10^(-65),
          "complete tiny-r control");
    check(abs(evalf(CapRJ(complement,1,0)/independent-1)) < 10^(-65),
          "cap tiny-P control");
end do:
printf("PASS Carlson third-kind bounds and independent controls\n"):
