# Unit-support disc regression identities, independently of any Warp evaluator.
restart:
read "maple/moment_reference.mpl":
check := proc(actual,expected)
    local err,prec;
    for prec in [60,90] do
        err := evalf[prec](actual-expected);
        if not type(err,realcons) or abs(err)>10^(-prec+10) then
            error "expected %1, got %2",expected,actual;
        end if;
    end do;
end proc:
# Half-angle endpoint and recurrence. q^2 = a^2+B*sin(u)^2.
r := sqrt(a^2+B*sin(u)^2):
check(simplify(B*diff(sin(u)*cos(u)*r^p,u)
    - ((p+1)*(2*a^2+B)*r^p-p*a^2*(a^2+B)*r^(p-2)-(p+2)*r^(p+2)),symbolic),0):
# At d=0 the radial derivative flux is constant; full support has zero flux.
for K in kernelNames do
    spec := profiles[K];
    for R in [1/16,1/2,1] do
        W := spec[1]*spec[3](t,R);
        disc := ["disc",[0,0],R];
        check(MomentReference:-Gradient(disc,[0,0],1,K)[1],0);
        check(MomentReference:-Laplacian(disc,[0,0],1,K),2*Pi*R*subs(t=R,diff(W,t)));
    end do;
    for d in [1,3] do
        disc := ["disc",[0,0],2];
        check(MomentReference:-Laplacian(disc,[d,0],1,K),0);
        check(MomentReference:-Gradient(disc,[d,0],1,K)[1],0);
    end do;
end do:
# A disc through the query with diameter equal to support. Use query-polar
# volume shells: the occupied angle is 2 acos(t), directed toward the centre.
W := 7/Pi*(1-t)^4*(1+4*t):
disc := ["disc",[0,0],1/2]:
g := MomentReference:-Gradient(disc,[1/2,0],1,"Wendland2")[1]:
l := MomentReference:-Laplacian(disc,[1/2,0],1,"Wendland2"):
check(g,int(2*t*diff(W,t)*sqrt(1-t^2),t=0..1)):
check(l,int(2*diff(t*diff(W,t),t)*arccos(t),t=0..1)):
# Rotate the radial direction, translate the origin and restore h.
disc := ["disc",[3,-2],2]:
v := MomentReference:-Gradient(disc,[21/5,-2/5],4,"Wendland2"):
check(4*v[1],3*g/5): check(4*v[2],4*g/5):
check(16*MomentReference:-Laplacian(disc,[21/5,-2/5],4,"Wendland2"),l):
printf("PASS disc arc degree recurrence, centre and both tangencies for seven kernels, contact volume and normalized scaling\n"):

# Radius-independent physical bounds for a subset of the support.
# h|G| <= 2 int W dr from the angular integral of -W' over a circular shell.
# h^2|L| <= Pi int |(rW')'| dr since its full-ball integral vanishes.
# Bound the latter integral by integrating the absolute Bernstein coefficients.
for K in kernelNames do
    spec := profiles[K]; lo := 0; gb := 0; lb := 0;
    for hi in spec[2] do
        W := expand(spec[1]*spec[3](t,(lo+hi)/2));
        gb := gb+2*int(W,t=lo..hi);
        poly := expand(subs(t=lo+(hi-lo)*s,diff(t*diff(W,t),t)));
        deg := degree(poly,s);
        for j from 0 to deg do
            bc := add(coeff(poly,s,k)*binomial(j,k)/binomial(deg,k),k=0..j);
            lb := lb+Pi*(hi-lo)*abs(bc)/(deg+1);
        end do;
        lo := hi;
    end do;
    printf("BOUND %s %.19e %.19e\n",K,evalf[30](gb),evalf[30](lb));
end do:

# At surface contact the arc powers are elementary. Compute each from the
# sine-power integral independently of the off-contour Carlson seed.
for rho in [1/2,1,2,4,8] do
    upper := arcsin(1/(2*rho));
    sineIntegral[0] := upper;
    sineIntegral[1] := 1-cos(upper);
    for n from 2 to 13 do
        sineIntegral[n] := ((n-1)*sineIntegral[n-2]-sin(upper)^(n-1)*cos(upper))/n;
    end do;
    for n from 0 to 13 do
        printf("CONTACT %.8f %d %.26e\n",evalf(rho),n,evalf[90]((2*rho)^n*sineIntegral[n]));
    end do;
end do:

# Isolate the lowest three moments off contact using Legendre functions measured
# from the far turning point. All lengths and query coordinates are dyadic.
for pt in [[1/4,1/8,3/8],[1,1+2^(-18),1],[4,17/4,1/2],
           [2,3/2,1/2+2^(-20)],[8,8-1/4,1]] do
    rho,d,q := op(pt);
    a := abs(d-rho); b := d+rho; B := 4*d*rho;
    k := sqrt(1-a^2/b^2); c := sqrt((b^2-q^2)/B);
    vals := [(EllipticK(k)-EllipticF(c,k))/b,arccos(c),
             b*(EllipticE(k)-EllipticE(c,k))];
    for n from -1 to 1 do
        check(evalf[130](vals[n+2]),evalf[160](vals[n+2]));
        printf("SEED %.16f %.16f %.16f %d %.26e\n",
               evalf(rho),evalf[24](d),evalf[24](q),n,evalf[90](vals[n+2]));
    end do;
end do:
