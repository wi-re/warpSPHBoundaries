# Run from the checkout root with maple/verify_scripts.sh.
restart:
read "maple/moment_reference.mpl":
read "maple/grazing_occupancy.mpl":

check := proc(label, residual)
    if normal(residual)<>0 then error "failed %1",label end if;
end proc:

s := 2*a*t/(1-t^2): rt := a*(1+t^2)/(1-t^2):
check("radial identity",rt^2-a^2-s^2):
check("half-angle measure",a*diff(s,t)/rt^2-2/(1+t^2)):
q := (R-a)/(R+a):
check("explicit radial deficit",R-a*(1+q*z^2)/(1-q*z^2)-(R-a)*(1-z^2)/(1-q*z^2)):
check("rationalized half-angle width", (t1-t0)*(subs(t=t1,rt)+subs(t=t0,rt))
                                     -(1-t0*t1)*(subs(t=t1,s)-subs(t=t0,s))):
check("partial chord endpoint factor",
      1-(z0+w*v)^2-(1-z0^2)*(1-w*v/(1-z0))*(1+w*v/(1+z0))):
for j from 2 to 13 do
    check("rational primitive",diff(t/(1-t^2)^(j-1),t)+(2*j-3)/(1-t^2)^(j-1)
                               -(2*j-2)/(1-t^2)^j);
end do:
for j from 4 to 9 do
    check("complete chord limit", OccupancyCap:-PolynomialLimit(j,1,-1,1)
                                  -int(expand((1-z^2)^j),z=-1..1));
    check("partial chord limit", OccupancyCap:-PolynomialLimit(j,1,1/3,4/5)
                                 -int(expand((1-z^2)^j),z=1/3..4/5));
end do:

Digits := 150:
H6 := (1-r)^9*(7+63*r+237*r^2+453*r^3+384*r^4)/156:
b := OccupancyCap:-EndpointCoefficients(7/8,H6,r):
endpoint := 2*(b[1]*arctan(t)+b[2]*arctanh(t)+t*add(b[j+3]/(1-t^2)^j,j=0..nops(b)-3)):
check("grouped endpoint primitive",diff(endpoint,t)
      -2*subs(r=eval(rt,a=7/8),H6)/(1+t^2)):
for sample in [[-7/8,-53/8,11/8],[7/8,1/8,8],[31/32,-1,9/64],[-255/256,-8,8]] do
    terms := OccupancyCap:-Terms(op(sample),1,H6,r);
    computed := profiles["Wendland6"][1]*add(v,v in terms);
    wanted := MomentReference:-OccupancyFlux(op(sample),"Wendland6");
    if abs(evalf(computed-wanted))>10^(-120) then error "Wendland6 cap mismatch" end if;
end do:

# B7 is a sum of independent layers. Check close to each internal knot
# and at the outer rim, with a complete chord and a clipped partial one.
for d in [1/7-1/4096,3/7-1/4096,5/7-1/4096,1-1/4096] do
    for span in [[-8,8],[1/64,8]] do
        computed := 0;
        for layer in [[1,1],[5/7,-7],[3/7,21],[1/7,-35]] do
            R := layer[1]; H := (R-r)^7*(R+7*r)/56;
            terms := OccupancyCap:-Terms(d,op(span),R,H,r);
            computed := computed+layer[2]*add(v,v in terms);
        end do;
        wanted := MomentReference:-OccupancyFlux(d,op(span),"B7");
        if abs(evalf(profiles["B7"][1]*computed-wanted))>10^(-120) then error "B7 cap mismatch" end if;
    end do;
end do:

printf("PASS exact half-angle caps, scaled limits, partial chords and B7 knot layers\n"):
quit:
