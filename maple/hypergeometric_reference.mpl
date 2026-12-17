# Real Gauss 2F1 references for tests/test_hypergeometric_library.py.
#
# Inputs are exact rationals (the binary values the test evaluates).
# Gauss2F1Row prints one line "ROW F S" with the principal value F of
# hypergeom([a,b],[c],z) and the absolute first-order condition sum
#   S = sum over x in {a,b,c,z} of |x dF/dx|,
# so that |F|*kappa = S for the relative condition number kappa.
# For a polynomial, value and derivatives are exact finite sums.
# Otherwise parameter derivatives use central differences in the
# relative perturbation x(1 +- h). The step shrinks near a denominator
# pole or a singular gap at z=1, and working precision grows with the
# smaller step. The z derivative uses (ab/c) 2F1(a+1,b+1;c+1;z).
# Exact terminating numerator integers and z=1 are excluded. A single
# status word distinguishes singular/non-real inputs from a failure to
# obtain an independent reference.
#
# Direct hypergeom is slow at large negative z. For z < -2 with a-b not an
# integer and neither numerator terminating, Gauss2F1Value uses the 1/z
# connection formula DLMF 15.8.2, whose two series converge at least as
# fast as 2^-n; 74_gauss_reference_check.mpl compares both routes.

ReciprocalGamma := proc(x)
    if type(x, nonposint) then 0 else 1/GAMMA(x) end if;
end proc:

Gauss2F1Inverse := proc(a, b, c, z)
    local gap;
    # The two coefficients have opposite poles at integral b-a.
    gap := abs((b-a)-round(b-a));
    Digits := Digits+max(0, 2-floor(log10(evalf(gap))));
    evalf(GAMMA(c)*(GAMMA(b-a)*ReciprocalGamma(b)*ReciprocalGamma(c-a)*(-z)^(-a)
                    *hypergeom([a, a-c+1], [a-b+1], 1/z)
                  + GAMMA(a-b)*ReciprocalGamma(a)*ReciprocalGamma(c-b)*(-z)^(-b)
                    *hypergeom([b, b-c+1], [b-a+1], 1/z)));
end proc:

Gauss2F1Degree := proc(a, b)
    min(`if`(type(a, nonposint), -a, infinity), `if`(type(b, nonposint), -b, infinity));
end proc:

Gauss2F1Coefficient := proc(a, b, c, k)
    local j;
    mul((a+j)*(b+j)/(c+j), j=0..k-1)/k!;
end proc:

Gauss2F1Polynomial := proc(a, b, c, z, degree)
    local k;
    # Fixed denominator poles have a finite polynomial only when the
    # numerator terminates before the first vanishing denominator.
    if type(c, nonposint) and degree > -c then
        return "Pole";
    end if;
    return 1+add(Gauss2F1Coefficient(a,b,c,k)*z^k, k=1..degree);
end proc:

Gauss2F1PolynomialCondition := proc(a, b, c, z, degree)
    local k, j, term, da, db, dc, dz;
    if z = 0 or degree = 0 then return 0 end if;
    da := 0; db := 0; dc := 0; dz := 0;
    for k to degree do
        term := Gauss2F1Coefficient(a,b,c,k)*z^k;
        if not type(a, nonposint) then da := da + term*add(a/(a+j), j=0..k-1) end if;
        if not type(b, nonposint) then db := db + term*add(b/(b+j), j=0..k-1) end if;
        dc := dc - term*add(c/(c+j), j=0..k-1);
        if z <> 1 then dz := dz + k*term end if;
    end do;
    return abs(da)+abs(db)+abs(dc)+abs(dz);
end proc:

Gauss2F1Value := proc(a, b, c, z)
    local f, degree, gap, leading;
    try
        degree := Gauss2F1Degree(a, b);
        if z = 0 then
            return 1;
        elif degree <> infinity then
            return Gauss2F1Polynomial(a, b, c, z, degree);
        elif type(c, nonposint) then
            return "Pole";
        elif z = 1 then
            gap := c-a-b;
            if gap <= 0 then
                # The divergent branch has the sign of this gamma ratio.
                # A negative gap multiplies it by GAMMA(-gap)>0, and a
                # zero gap multiplies it by -log(1-z)>0 in the limit.
                leading := evalf(GAMMA(c)*ReciprocalGamma(a)*ReciprocalGamma(b));
                if leading < 0 then
                    return "NegativeDivergence";
                end if;
                return "PositiveDivergence";
            end if;
            f := evalf(GAMMA(c)*GAMMA(gap)*ReciprocalGamma(c-a)*ReciprocalGamma(c-b));
        elif z < -2 and not type(a-b, integer) then
            f := Gauss2F1Inverse(a, b, c, z);
        else
            f := evalf(hypergeom([a, b], [c], z));
        end if;
    catch:
        return "NoReference";
    end try;
    if not type(f, complexcons) then
        return "NoReference";
    end if;
    return f;
end proc:

Gauss2F1Condition := proc(a, b, c, z)
    local S, h, i, p, up, down, parameters, slope, degree;
    degree := Gauss2F1Degree(a, b);
    if degree <> infinity then
        return Gauss2F1PolynomialCondition(a, b, c, z, degree);
    end if;
    S := 0;
    parameters := [a, b, c];
    for i to 3 do
        p := parameters[i];
        if p = 0 or (i < 3 and type(p, nonposint)) then
            next;
        end if;
        h := 10^(-15);
        if i = 3 and c < 0 and not type(c, integer) then
            h := min(h, 10^(-8)*abs((c-round(c))/p));
        end if;
        if z = 1 then
            h := min(h, 10^(-8)*(c-a-b)/abs(p));
        end if;
        Digits := max(60, 25-floor(log10(evalf(h))));
        up := Gauss2F1Value(op(subsop(i = p*(1+h), parameters)), z);
        down := Gauss2F1Value(op(subsop(i = p*(1-h), parameters)), z);
        if type(up, string) or type(down, string) then
            return infinity;
        end if;
        S := S + abs(up - down)/(2*h);
    end do;
    if z <> 0 and z <> 1 then
        slope := Gauss2F1Value(a+1, b+1, c+1, z);
        if type(slope, string) then
            return infinity;
        end if;
        S := S + abs(z*a*b/c*slope);
    end if;
    return S;
end proc:

Gauss2F1Row := proc(a, b, c, z)
    local F, S;
    Digits := 60;
    F := Gauss2F1Value(a, b, c, z);
    if type(F, string) then
        printf("ROW %s\n", F);
        return;
    end if;
    if abs(Im(F)) > 10^(-Digits+12)*abs(Re(F)) then
        printf("ROW NonReal\n");
        return;
    end if;
    S := Gauss2F1Condition(a, b, c, z);
    if S = infinity then
        printf("ROW %.40e Infinity\n", evalf(Re(F)));
    else
        printf("ROW %.40e %.40e\n", evalf(Re(F)), evalf(S));
    end if;
end proc:

# Independent enclosure for a=b=t>0, 0<c<2*t and 0<z<1. The nth
# positive term is (t^2/c)*z^n/n times the product, over 1<=j<n,
# of (1+t/j)^2/(1+c/j). Each factor lies in [1,1+delta/j] for
# delta=2*t+t^2. Summing the two exact generating functions bounds
# F and z*F_z. Each relative parameter derivative of a term has
# magnitude at most the term times 1+p*(n-1) for p=t or c.
GaussTinyPositiveBounds := proc(t, c, z)
    local w, r, delta, f_lower, f_upper, s_lower, s_upper;
    Digits := 400;
    w := 1-z;
    r := t^2/c;
    delta := 2*t+t^2;
    f_lower := evalf(1-r*ln(w));
    f_upper := evalf(1+r*(w^(-delta)-1)/delta);
    s_lower := evalf(r*z/w);
    s_upper := evalf(3*(f_upper-1)+(1+2*t+c)*r*z*w^(-1-delta));
    return [f_lower, f_upper, s_lower, s_upper];
end proc:

GaussTinyPositiveRow := proc(t, c, z)
    local bounds, pad;
    Digits := 400;
    bounds := GaussTinyPositiveBounds(t, c, z);
    # Outward margin for output rounding. The smallest t in this check
    # is 2^-555, so the canceled power increment retains over 200 digits.
    pad := 10^(-65);
    printf("ROW %.75e %.75e %.75e %.75e\n", bounds[1]-pad, bounds[2]+pad, bounds[3]-pad, bounds[4]+pad);
end proc:

# When c >= a+b+a*b, every factor of the same rising-factorial
# product is positive and at most one. This bounds the finite
# values immediately below z=1 for the tiny Gauss-limit controls.
GaussTinyDominatedRow := proc(a, b, c, z)
    local r, w, upper, condition, pad;
    Digits := 400;
    r := a*b/c;
    w := 1-z;
    upper := evalf(-r*ln(w));
    condition := evalf(3*upper+(1+a+b+c)*r*z/w);
    pad := 10^(-65);
    printf("ROW %.75e %.75e %.75e %.75e\n", 1, 1+upper+pad, 0, condition+pad);
end proc:
