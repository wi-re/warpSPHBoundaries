# Isolate the elementary logarithm in the unweighted Laplacian edge flux.
restart:
read "maple/moment_reference.mpl":

# The regular primitives are P_j(s) + A_j(a) asinh(s/a).
polynomialPart := proc(j)
    if j=-1 then return 0 end if;
    if j=0 then return s end if;
    return expand((s*r^j+j*a^2*procname(j-2))/(j+1));
end proc:
logCoefficient := proc(j)
    if j=-1 then return 1 end if;
    if j=0 then return 0 end if;
    return j*a^2*procname(j-2)/(j+1);
end proc:

for j from -1 to 10 do
    regular := polynomialPart(j);
    derivative := diff(regular,s)+s/r*diff(regular,r)+logCoefficient(j)/r-r^j;
    if normal(rem(numer(normal(derivative)),r^2-a^2-s^2,r))<>0 then
        error "incorrect elementary Laplacian primitive at power %1",j
    end if;
end do:

# Merging all active terms before integration gives the log-free spline pieces.
algebraicShells := proc(kernelName)
    local spec,inner,outer,poly,coefficient,j,shells;
    spec := profiles[kernelName];
    inner := 0;
    shells := [];
    for outer in spec[2] do
        poly := expand(diff(spec[3](r,(inner+outer)/2),r)/r);
        coefficient := normal(add(coeff(poly,r,j)*logCoefficient(j),j=-1..degree(poly,r)));
        if coefficient=0 then shells := [op(shells),[inner,outer]] end if;
        inner := outer;
    end do;
    return shells;
end proc:

for kernelName in kernelNames do
    shells := algebraicShells(kernelName);
    if nops(shells)>0 then printf("%s: algebraic shells %a\n",kernelName,shells) end if;
end do:

Digits := 150:
measure := proc(kernel,dist,lo,hi,isComplete)
    local spec,inner,poly,left,right,deltaLog,deltaPoly,trace,j,regular,coefficient,expected,wall;
    spec := profiles[kernel];
    inner := 0;
    if nops(spec[2])>1 then inner := spec[2][-2] end if;
    poly := expand(diff(spec[3](r,(1+inner)/2),r)/r);
    left := max(lo,-sqrt(1-dist^2)); right := min(hi,sqrt(1-dist^2));
    deltaLog := 0; deltaPoly := 0;
    for j from -1 to degree(poly,r) do
        coefficient := coeff(poly,r,j);
        regular := subs(a=dist,polynomialPart(j));
        deltaPoly := deltaPoly+coefficient*(subs(s=right,r=sqrt(dist^2+right^2),regular)
                                          -subs(s=left,r=sqrt(dist^2+left^2),regular));
        deltaLog := deltaLog+coefficient*subs(a=dist,logCoefficient(j));
    end do;
    deltaLog := evalf(deltaLog*(arcsinh(right/dist)-arcsinh(left/dist)));
    trace := evalf(deltaPoly+deltaLog);
    expected := evalf(add(coeff(poly,r,j)*(EdgePrimitives:-Monomial(0,j,right,dist)
                                          -EdgePrimitives:-Monomial(0,j,left,dist)),
                          j=-1..degree(poly,r)));
    if abs(trace-expected)>abs(expected)*10^(-120) then error "line trace mismatch" end if;
    if isComplete then
        wall := ["polygon",[[[-2,dist],[2,dist],[2,2],[-2,2]]]];
    else
        # The edge through the query in its extension has zero normal height.
        # The third edge is outside support for the selected short interval.
        wall := ["triangle",[[lo,dist],[hi,dist],[4*lo,4*dist]]];
    end if;
    expected := evalf(MomentReference:-Laplacian(wall,[0,0],1,kernel));
    if abs(-dist*spec[1]*trace-expected)>abs(expected)*10^(-120) then
        error "chord differs from the independent wall oracle"
    end if;
    printf("%s at |d|=%a on [%a,%a]: log sensitivity %.6e\n",
           kernel,dist,lo,hi,abs(deltaLog/trace));
end proc:

measure("Wendland2",7/8,-8,8,true):
measure("Wendland6",7/8,-8,8,true):
measure("Wendland6",1/2,443/512,8,false):
measure("B7",7/8,-8,8,true):

printf("PASS direct Laplacian elementary seeds and algebraic shells\n"):
quit:
