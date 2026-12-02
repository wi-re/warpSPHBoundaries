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

# Convert independent arc powers to moments of the centred linear radius.
# High precision is essential when q-a is small; this subtraction is oracle-only.
emitCentred := proc(rho,d,q,a,s,raw)
    local n,k,r,v,P,lo,j,pref,U,V,low,high;
    v := (r-a)/(q-a); lo := `if`(a=0,1,0);
    pref := (q+a)/(2*s);
    for k from lo to 14 do
        U[k] := evalf[225](raw[k-1]);
        V[k] := evalf[265](raw[k-1]);
    end do;
    for j from 0 to 13 do
        P := expand(v*(2*v-1)^j);
        low := evalf[225](pref*add(coeff(P,r,k)*U[k],k=lo..j+1));
        high := evalf[265](pref*add(coeff(P,r,k)*V[k],k=lo..j+1));
        check(low,high);
        printf("CENTRED %.16f %.16f %.16f %d %.26e\n",
               evalf[24](rho),evalf[24](d),evalf[24](q),j,high);
    end do;
end proc:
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
        rawContact[n] := (2*rho)^n*sineIntegral[n];
        printf("CONTACT %.8f %d %.26e\n",evalf(rho),n,evalf[90]((2*rho)^n*sineIntegral[n]));
    end do;
    emitCentred(rho,rho,1,0,1/(2*rho),rawContact);
end do:

# Isolate the lowest three moments off contact using Legendre functions measured
# from the far turning point. All lengths and query coordinates are dyadic.
for pt in [[1/4,1/8,3/8],[1,1+2^(-18),1],[4,17/4,1/2],
           [2,3/2,1/2+2^(-20)],[8,8-1/4,1],
           [77/16,141/32,1],[15/16,3/64,63/64]] do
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
    s := sqrt(1-c^2);
    for n from -1 to 1 do powers[n] := vals[n+2] end do;
    for n from 0 to 11 do
        lower := 0;
        if n>0 then lower := n*a^2*b^2*powers[n-2] end if;
        powers[n+2] := ((n+1)*(a^2+b^2)*powers[n]-lower-B*s*c*q^n)/(n+2);
    end do;
    for n from 2 to 13 do
        check(evalf[160](powers[n]),evalf[195](powers[n]));
        printf("POWER %.16f %.16f %.16f %d %.26e\n",
               evalf(rho),evalf[24](d),evalf[24](q),n,evalf[160](powers[n]));
    end do;
    emitCentred(rho,d,q,a,s,powers);
    H := q^2-a^2;
    for n from -1 to 9 do
        v := (powers[n+2]-a^2*powers[n])/H
             -(powers[n+4]-2*a^2*powers[n+2]+a^4*powers[n])/(B*H);
        angles[n] := v;
        check(evalf[160](v),evalf[195](v));
        printf("ANGLE %.16f %.16f %.16f %d %.26e\n",
               evalf(rho),evalf[24](d),evalf[24](q),n,evalf[160](v));
    end do;
    if pt[1] in {77/16,15/16} then
        W := expand(profiles["Wendland6"][1]*profiles["Wendland6"][3](t,1/2));
        delta := (rho-d)*b;
        for n from 1 to degree(W,t) do
            w := n*coeff(W,t,n);
            printf("WEIGHT %.8f %.8f %d %.26e %.26e %.26e\n",
                   evalf(rho),evalf(d),n,evalf[80](4*rho*H*w),
                   evalf[80](2*w),evalf[80](2*delta*w));
        end do;
    end if;
end do:
# Integration by parts in the signed radial flux. All kernel pieces vanish
# at their upper truncation knot; a whole-circle endpoint has zero sine.
unassign('a','b','B','rho','d','s','r','q','k','t'):
r := sqrt(rho^2+d^2-2*rho*d*cos(phi)):
check(simplify(diff(sin(phi)*f(r),phi)-cos(phi)*f(r)
               -rho*d*sin(phi)^2*D(f)(r)/r),0):
# With T=s_q^2/sin(u)^2-1 the even and odd measures multiplied by two
# are s_q/((T+1)*sqrt(T+c^2)) and s_q/q /sqrt((T+c^2)*(T+1)*(z*T+1)).
# Differentiating the repeated and single pole generates the normalized powers.
for n from 0 to 7 do
    check(simplify(coeff(series(1/(T+1-t),t=0,n+1),t,n)-1/(T+1)^(n+1)),0);
    check(simplify(coeff(series((1-t/(T+1))^(-1/2),t=0,n+1),t,n)
                   -binomial(2*n,n)/(4^n*(T+1)^n)),0);
end do:
printf("PASS coefficient measures, angular gradient by parts and higher arc references\n"):

# v=(r-a)/(q-a), T=A*(1-v)/v. Squaring verifies the Jacobian on the
# positive real interval without asking Maple to choose root signs.
unassign('r','a','b','q','s','v','H','k','rho','d','t'):
H := q-a: A0 := 2*a/(q+a): r := a+H*v:
T := A0*(1-v)/v: Y := (b-q)/(b-a): Z := (b+q)/(b+a):
check(normal((diff(r,v)^2/((r^2-a^2)*(b^2-r^2))) /
    (H/((q+a)*(b^2-a^2))*diff(T,v)^2/((T+A0*Y)*(T+A0*Z)*(T+1)))),1):
check(normal(v/(1-t*(2*v-1)) - A0/((1+t)*(T+A0*(1-t)/(1+t)))),0):
check(normal((r^2-a^2)*(b^2-r^2)/(b^2-a^2)
    -H*v*(r+a)*(1-H*v/(b-a))*(1+H*v/(b+a))),0):
W := (1-t)^8*(1+8*t+25*t^2+32*t^3):
check(normal(diff(W,t)/t+22*(1-t)^7*(1+7*t+16*t^2)),0):
printf("PASS factored Wendland6 kernel derivative, Jacobian, pole and angular weight\n"):
# The former positive-Laplacian failure is a whole arc with rho>d. Positive
# factors bound both signed outputs without any sampled integration.
rho := 15/16: d := 3/64: a := rho-d: b := rho+d: delta := a*b:
# On this whole arc every spline uses its outermost polynomial.
# Check the full profiles on both sides of every knot before bounding this arc.
unassign('x','t'):
orders := table(["CubicSpline"=3,"QuarticSpline"=4,"QuinticSpline"=5,"B7"=6]):
weights := table(["CubicSpline"=[-4,1],"QuarticSpline"=[10,-5,1],
                  "QuinticSpline"=[15,-6,1],"B7"=[-35,21,-7,1]]):
tail := table(["Wendland2"=3,"Wendland4"=5,"Wendland6"=7]):
fac := table(["Wendland2"=20,"Wendland4"=56/3*(1+5*t),
              "Wendland6"=22*(1+7*t+16*t^2)]):
for K in kernelNames do
    spec := profiles[K]; knots := spec[2]; left := 0;
    if assigned(fac[K]) then
        check(normal(diff(spec[3](t,1/2),t)/t+(1-t)^tail[K]*fac[K]),0);
        Fmin := (1-b)^tail[K]*subs(t=a,fac[K]);
        Fmax := (1-a)^tail[K]*subs(t=b,fac[K]);
    else
        n := orders[K];
        for j to nops(knots) do
            midpoint := (left+knots[j])/2;
            slope := diff(spec[3](t,midpoint),t);
            check(normal(slope+n*add(weights[K][i]*(knots[i]-t)^(n-1),i=j..nops(knots))),0);
            if j=1 then check(subs(t=0,slope),0)
            else check(subs(t=left,slope-oldSlope),0) end if;
            oldSlope := slope; left := knots[j];
        end do;
        Fmin := n*(1-b)^(n-1)/b; Fmax := n*(1-a)^(n-1)/a;
    end if;
    C2 := spec[1];
    gscale := 4*C2*rho^2*d*Pi/4; lscale := 2*C2*Pi/2;
    printf("ENCLOSED %s %.8f %.8f %.24e %.24e %.24e %.24e\n",K,
           evalf(rho),evalf(d),evalf[50](-gscale*Fmax),evalf[50](-gscale*Fmin),
           evalf[50](-lscale*(b^2+delta)*Fmax),evalf[50](-lscale*(a^2+delta)*Fmin));
end do:
printf("PASS factored derivatives for all seven profiles and spline knot joins\n"):

# The volume evaluator collects the regular Euler primitive in u=R-r.
# Expand by integrating the original monomial independently before checking
# both the closed coefficients and their descending Horner recurrence.
verifyEulerCoefficients := proc()
    local p_i,k_i,R,t,u,refpoly,closedpoly,j,running,horner,c_j;
    for p_i from 0 to 2 do
        for k_i from 0 to 11 do
            refpoly := int(expand(t^p_i*(R-t*(R-u))^k_i),t=0..1);
            closedpoly := add(binomial(k_i,j)*factorial(p_i+j)*factorial(k_i-j)/
                              factorial(p_i+k_i+1)*R^(k_i-j)*u^j,j=0..k_i);
            if normal(refpoly-closedpoly) <> 0 then
                error "Euler primitive coefficient mismatch at %1 %2",p_i,k_i;
            end if;
            running := 0;
            horner := 0;
            for j from k_i by -1 to 0 do
                c_j := 0;
                if j=k_i then c_j := 1 end if;
                running := (R*(j+1)*running+c_j)/(p_i+j+1);
                horner := expand(horner*u+running);
            end do;
            if normal(refpoly-horner) <> 0 then
                error "Euler primitive Horner mismatch at %1 %2",p_i,k_i;
            end if;
        end do;
    end do;
    printf("PASS 36 regular disc Euler primitive identities and descending Horner recurrences\n");
end proc:
verifyEulerCoefficients():

# Strip the angular factor v already present in the Carlson moments.
verifyAngularMeasure := proc()
    local z,v,a,b,H,r,angular,quotient,normalFactor,profile,degree_i;
    v := (1+z)/2;
    r := a+H*v;
    angular := (r^2-a^2)*(b^2-r^2)/(H*(b^2-a^2));
    quotient := (r+a)*(1-H*v/(b-a))*(1+H*v/(b+a));
    if normal(angular-v*quotient) <> 0 then error "angular measure mismatch" end if;
    for degree_i from 3 to 11 do
        profile := r^degree_i;
        # The first mass moment uses du. The quadratic uses du/r and a normal factor.
        if degree(r*profile*quotient,z) <> degree_i+4 or
           degree(r^(degree_i-1)*(normalFactor+r^2-a^2)*quotient,z) <> degree_i+4 then
            error "angular contraction degree mismatch at %1",degree_i
        end if
    end do;
    printf("PASS volume angular measure and highest retained degrees\n")
end proc:
verifyAngularMeasure():
