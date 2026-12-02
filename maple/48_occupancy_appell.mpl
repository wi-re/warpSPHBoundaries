# Direct Wendland6 interval residual in the Euler coordinate e=r+s.
restart:
read "maple/moment_reference.mpl":
check := proc(label,v)
    if normal(v)<>0 then error "failed %1",label end if
end proc:
rad := (e^2+a^2)/(2*e): tangent := (e^2-a^2)/(2*e):
check("Euler measure",a*diff(tangent,e)/rad^2-2*a/(e^2+a^2)):
check("factored radial deficit",rem(numer(normal(
     1-rad-(1+c-e)*(e-(1-c))/(2*e))),c^2+a^2-1,c)):
den := 1-X*v: e := ef*den:
scaledRadius := ef*(den^2+(a/ef)^2)/2:
check("scaled radial numerator",scaledRadius-den*rad):
# The Appell integral uses the Bernstein weight v^k(1-v)^(26-k)
# with beta factor 1/(27*binomial(26,k)).
for k from 0 to 26 do
    check("Bernstein integral",int(v^k*(1-v)^(26-k),v=0..1)-1/(27*binomial(26,k)));
end do:
# Exact reduction used to supply high-precision F1 values to the probe.
check("two-pole reduction",1/(w^13*(1-b+b*w))-
      add((-b/(1-b))^j/((1-b)*w^(13-j)),j=0..12)-
      (-b/(1-b))^13/(1-b+b*w)):
Digits := 100:
for test in [[-7/8,-53/8,11/8],[-7/8,1/8,65/8],[-1/2,221/256,8+221/256]] do
    printf("Wendland6 %a %.17e\n",test,MomentReference:-OccupancyFlux(op(test),"Wendland6"));
end do:
printf("PASS factored Euler measure and direct interval weights\n"):
quit:
