# Shifted Appell form of the infinite-cylinder Wendland2 gradient.
# Load the independent positive polar-volume oracle and exact wall control.
restart:
read "maple/cylinder_wendland2_gradient.mpl":
Digits := 60:

assertClose := proc(name, actual, expected, tolerance)
    local discrepancy;
    discrepancy:=evalf(abs(actual-expected));
    if not type(discrepancy,realcons) or not is(discrepancy<tolerance) then
        error "%1: error %2",name,discrepancy;
    end if;
end proc:

# Map the two expansion indices through the Euler beta moment.
for m from 0 to 6 do
    for n from 0 to 6 do
        eulerCoefficient:=pochhammer(-1/2,m)*pochhammer(2,n)*pochhammer(3/2,n)
            *Beta(3/2+m,9/2+n)/(m!*n!*pochhammer(9/2,n)*Beta(3/2,9/2));
        appellCoefficient:=pochhammer(-1/2,m)*pochhammer(2,n)
            *pochhammer(3/2,m)*pochhammer(3/2,n)/(m!*n!*pochhammer(6,m+n));
        check("mixed Appell beta coefficient",eulerCoefficient-appellCoefficient);
    end do;
end do:
check("clipped normalization",20*normalization*(2/35)*Beta(3/2,9/2)-21/64):
check("whole normalization",20*normalization*(2/35)*Beta(3/2,3/2)-3/2):
check("whole lower bound",Beta(3/2,9/2)/Beta(3/2,3/2)-7/32):
check("axial Gauss upper bound",GAMMA(9/2)/(GAMMA(5/2)*GAMMA(3))-35/8):
wallRatio:=simplify(Beta(3/2,5)/Beta(3/2,9/2)):
check("tangent outer chart scale",wallRatio-65536/(24255*Pi)):

branchValue := proc(xx, delta)
    return evalf(AppellF3(-1/2,2,3/2,3/2,6,evalf(xx),evalf(delta)));
end proc:
tangentValue := delta -> wallRatio*hypergeom([2,3/2,5],[9/2,13/2],evalf(delta)):

assertClose("x=0 Gauss profile",branchValue(0,7/16),hypergeom([2,3/2],[6],7/16),10^(-45)):
assertClose("delta=0 leading profile",branchValue(1/3,0),hypergeom([-1/2,3/2],[6],1/3),10^(-45)):
assertClose("x=1 reduction",branchValue(1,7/16),tangentValue(7/16),10^(-40)):
assertClose("plane on-wall limit",21/32*hypergeom([2,3/2],[6],1),3/2,10^(-50)):
for gap in [1/8,3/4,255/256] do
    planar:=evalf(2*Pi*normalization*int(r*kernel,r=gap..1));
    delta:=1-gap^2;
    shifted:=21/32*delta^5*hypergeom([2,3/2],[6],delta);
    assertClose("plane finite-gap limit",shifted,planar,10^(-50));
end do:

for configuration in [
    ["clipped",5/4,1/2], ["grazing",3/2-1/256,1/2],
    ["radius-2",2+3/4,2], ["radius-16",16+3/4,16],
    ["radius-128",128+3/4,128], ["radius-512",512+3/4,512],
    ["whole",1/16,13/16], ["near-axis",1/1024,3/4],
    ["coalesced-endpoint",1/8,7/8]
] do
    caseName,d,R:=op(configuration);
    delta:=1-(d-R)^2;
    width:=4*d*R;
    xx:=delta/width;
    started:=time[real]();
    Fvalue:=branchValue(xx,delta);
    seconds:=time[real]()-started;
    shifted:=21/64*sqrt(width)/d*delta^5*Re(Fvalue);
    control,tail:=op(volumeOracle(d,R,96));
    assertClose(caseName,shifted,control,tail+10^(-45));
    discrepancy:=abs(evalf(shifted-control));
    scaled:=evalf(Re(Fvalue));
    if xx>1 then
        if not is(abs(Im(Fvalue))>0) then error "%1: expected a complex continuation",caseName end if;
        scaled:=evalf(xx^(3/2)*scaled);
    end if;
    lowerBound:=wallRatio;
    upperBound:=16/7;
    if xx>1 then lowerBound:=1; upperBound:=20 end if;
    if not (is(scaled>=lowerBound) and is(scaled<=upperBound)) then
        error "%1: normalized factor outside the analytic bounds",caseName;
    end if;
    printf("SHIFTED %s x=%a delta=%a G=%a scaled-factor=%a abs-error=%a Maple-s=%a\n",
           caseName,evalf[7](xx),evalf[7](delta),evalf[12](shifted),evalf[7](scaled),
           evalf[4](discrepancy),seconds);
end do:

# The more general on-side endpoint sum is a separate analytic check
# for the unit second argument on either side of the topology change.
for R in [1/4,1] do
    width:=4*R^2;
    expected:=80*R^3*normalization*add(piece,piece in endpoints(R,R));
    shifted:=21/64*sqrt(width)/R*Re(branchValue(1/width,1));
    assertClose("on-side second argument",shifted,expected,10^(-45));
end do:
assertClose("on-side far tangent",21/64*tangentValue(1)/(1/2),
      normalization*(7295/448-555*Catalan/32),10^(-45)):
printf("PASS shifted cylinder gradient Appell identity and real continuation\n"):
