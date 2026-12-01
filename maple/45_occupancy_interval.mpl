# Verify the elementary interval form and measure cancellation in its sum.
restart:
read "maple/moment_reference.mpl":
read "maple/grazing_occupancy.mpl":

check := proc(label, residual)
    if normal(residual)<>0 then error "failed %1",label end if;
end proc:

angle := arctan((t1-t0)/(1+t0*t1)):
hyperbolic := ln(1+2*(t1-t0)/((1-t1)*(1+t0)))/2:
check("angle derivative",diff(angle-arctan(t1),t1)):
check("log derivative",diff(hyperbolic-arctanh(t1),t1)):
check("angle vanishes on equal endpoints",simplify(subs(t1=t0,angle))):
check("log vanishes on equal endpoints",simplify(subs(t1=t0,hyperbolic))):

w0 := 1/(1-t0^2): w1 := 1/(1-t1^2):
check("rational endpoint width",w1-w0-(t1-t0)*(t1+t0)*w0*w1):
for k from 0 to 12 do
    divided := add(w0^j*w1^(k-1-j),j=0..k-1);
    check("width-factored rational difference",
          t1*w1^k-t0*w0^k-(t1-t0)*(w1^k+t0*(t0+t1)*w0*w1*divided));
end do:

Digits := 150:
H6 := (1-r)^9*(7+63*r+237*r^2+453*r^3+384*r^4)/156:
measure := proc(caseName,a,lo,hi)
    local c,s0,s1,r0,r1,left,right,width,wleft,wright,b,p,divided,pieces,value,wanted,k,j,v;
    c := sqrt((1-a)*(1+a));
    s0 := max(lo,-c); s1 := min(hi,c);
    r0 := sqrt(a^2+s0^2); r1 := sqrt(a^2+s1^2);
    left := s0/(r0+a); right := s1/(r1+a);
    width := evalf((1-left*right)*(s1-s0)/(r1+r0));
    wleft := evalf(subs(t0=left,w0)); wright := evalf(subs(t1=right,w1));

    b := OccupancyCap:-EndpointCoefficients(a,H6,r);
    p := evalf(add(b[k+3]*wright^k,k=0..nops(b)-3));
    divided := evalf(add(b[k+3]*add(wleft^j*wright^(k-1-j),j=0..k-1),k=1..nops(b)-3));
    pieces := (2*profiles["Wendland6"][1])*~[
        evalf(b[1]*arctan(width/(1+left*right))),
        evalf(b[2]*ln(1+2*width/((1-right)*(1+left)))/2),
        evalf(width*(p+left*(right+left)*wleft*wright*divided))
    ];
    value := add(v,v in pieces);
    wanted := MomentReference:-OccupancyFlux(a,lo,hi,"Wendland6");
    if abs(evalf(value-wanted))>10^(-120) then error "interval mismatch %1",caseName end if;
    printf("%s: a=%a, lo=%a, hi=%a, flux=%.6e, cancellation=%.6e\n",
           caseName,a,lo,hi,value,add(abs(v),v in pieces)/abs(value));
end proc:

for sample in [["complete",7/8,-8,8],["partial",7/8,1/8,8],
               ["short near rim",1/2,443/512,8],["grazing complete",31/32,-8,8],
               ["grazing partial",31/32,1/8,8]] do
    measure(op(sample));
end do:

printf("PASS direct elementary occupancy intervals match the independent oracle\n"):
quit:
