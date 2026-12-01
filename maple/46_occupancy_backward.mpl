# Check the scaled backward identity and the conditioning of its exact seeds.
restart:
read "maple/moment_reference.mpl":
read "maple/grazing_occupancy.mpl":

check := proc(label,residual)
    if normal(residual)<>0 then error "failed %1",label end if;
end proc:

g := (1-p*x)*(1-q*x):
for k from 0 to 13 do
    check("integration by parts",
          simplify(sqrt(g)*diff(x^k*sqrt(g),x))
          -k*x^(k-1)+(k+1/2)*(p+q)*x^k-(k+1)*p*q*x^(k+1));
end do:
for k from 1 to 13 do
    # Sensitivity to the starting angle, holding the nonangular terms fixed.
    check("angle coefficient satisfies backward recurrence",
          k*eta^(1-k)-(k*eta+(k+1/2)*(p+q))*eta^(-k)
          +((k+1/2)*(p+q)*eta+(k+1)*p*q)*eta^(-k-1)
          -(k+1)*p*q*eta*eta^(-k-2));
end do:

Digits := 190:

# One-sided intervals. A complete chord uses the reflection of its positive
# half. Each seed reference is a separate exact half-angle integral.
measure := proc(caseName,a,lo,hi,R,m,radial)
    local chord,right,nearRadius,depth,p,q,eta,leftX,poly,n,k,monomial,
          pieces,scale,moments,endpoint,angular,seedCond,theta,flux,v;
    chord := sqrt((R-a)*(R+a));
    right := min(hi,chord);
    nearRadius := sqrt(a^2+lo^2);
    depth := R-nearRadius;
    p := depth/(R-a); q := depth/(R+a); eta := depth/R;
    leftX := (R-sqrt(a^2+right^2))/depth;
    if right=chord then leftX := 0 end if;
    endpoint := k -> evalf(sqrt((1-p)*(1-q))-leftX^k*sqrt((1-p*leftX)*(1-q*leftX)));

    poly := expand(subs(r=R-depth*x,radial));
    n := m+degree(poly,x);
    scale := evalf(a*depth/(R*chord));
    moments := Array(0..n);
    seedCond := 0;
    for k from n-2 to n do
        monomial := (R-r)^k;
        pieces := OccupancyCap:-Terms(a,lo,hi,R,monomial,r);
        moments[k] := evalf(add(v,v in pieces)/(scale*depth^k));
        angular := evalf(pieces[1]/(scale*depth^k));
        seedCond := max(seedCond,abs(angular/moments[k]));
        if abs(angular/moments[k])<evalf((R/depth)^k)*(1-10^(-160)) then
            error "seed sensitivity below its analytic lower bound"
        end if;
    end do;

    for k from n-2 to 1 by -1 do
        moments[k-1] := evalf((endpoint(k)+(k*eta+(k+1/2)*(p+q))*moments[k]
                       -((k+1/2)*(p+q)*eta+(k+1)*p*q)*moments[k+1]
                       +(k+1)*p*q*eta*moments[k+2])/k);
    end do;
    theta := evalf(arctan(right/a)-arctan(lo/a));
    if abs(evalf(moments[0]-theta/scale))>abs(theta/scale)*10^(-130) then
        error "backward recurrence did not recover starting angle"
    end if;

    flux := evalf(scale*depth^m*add(coeff(poly,x,k)*moments[m+k],k=0..n-m));
    angular := evalf(R^m*subs(r=0,radial)*theta);
    printf("%s, R=%a: seed sensitivity %.6e, flux angle sensitivity %.6e\n",
           caseName,R,seedCond,abs(angular/flux));
    return flux;
end proc:

compare := proc(observed,expected)
    if abs(evalf(observed-expected))>abs(evalf(expected))*10^(-120) then
        error "scaled recurrence differs from independent occupancy oracle"
    end if;
end proc:

P6 := (7+63*r+237*r^2+453*r^3+384*r^4)/156:
observed := 2*profiles["Wendland6"][1]*measure("drivenSquare complete chord",7/8,0,11/8,1,9,P6):
compare(observed,MomentReference:-OccupancyFlux(7/8,-53/8,11/8,"Wendland6")):
observed := profiles["Wendland6"][1]*measure("partial chord near rim",1/2,443/512,8,1,9,P6):
compare(observed,MomentReference:-OccupancyFlux(1/2,443/512,8,"Wendland6")):

# The FP32 height immediately below the rounded 3/7. The same segment
# crosses the exact knot and closes that layer at its own support radius.
aB7 := 7190235/16777216:
observed := 0:
for layer in [[1,1],[5/7,-7],[3/7,21]] do
    radius := layer[1];
    observed := observed+layer[2]*measure("B7 knot crossing",aB7,0,1/4,radius,7,(radius+7*r)/56);
end do:
compare(profiles["B7"][1]*observed,MomentReference:-OccupancyFlux(aB7,0,1/4,"B7")):

printf("PASS scaled backward recurrence and exact seed conditioning\n"):
quit:
