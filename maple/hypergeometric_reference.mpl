# Real Gauss 2F1 references for tests/test_hypergeometric_library.py.
#
# Inputs are exact rationals (the binary values the test evaluates).
# Gauss2F1Row prints one line "ROW F S" with the principal value F of
# hypergeom([a,b],[c],z) and the absolute first-order condition sum
#   S = sum over x in {a,b,c,z} of |x dF/dx|,
# so that |F|*kappa = S for the relative condition number kappa.
# Parameter derivatives are central differences in the relative
# perturbation x(1 +- h) at Digits = 40 with h = 1e-15; the z derivative
# is (ab/c) 2F1(a+1,b+1;c+1;z). Exact integers that terminate the series
# and z = 1 (Gauss's value is a function of a, b, c alone) are excluded.
# Singular and non-real inputs print a single word instead of F.
#
# Direct hypergeom is slow at large negative z. For z < -2 with a-b not an
# integer and neither numerator terminating, Gauss2F1Value uses the 1/z
# connection formula DLMF 15.8.2, whose two series converge at least as
# fast as 2^-n; 74_gauss_reference_check.mpl compares both routes.

ReciprocalGamma := proc(x)
    if type(x, nonposint) then 0 else 1/GAMMA(x) end if;
end proc:

Gauss2F1Inverse := proc(a, b, c, z)
    evalf(GAMMA(c)*(GAMMA(b-a)*ReciprocalGamma(b)*ReciprocalGamma(c-a)*(-z)^(-a)
                    *hypergeom([a, a-c+1], [a-b+1], 1/z)
                  + GAMMA(a-b)*ReciprocalGamma(a)*ReciprocalGamma(c-b)*(-z)^(-b)
                    *hypergeom([b, b-c+1], [b-a+1], 1/z)));
end proc:

Gauss2F1Value := proc(a, b, c, z)
    local f;
    try
        if z < -2 and not type(a-b, integer) and not type(a, nonposint)
                and not type(b, nonposint) and not type(c, nonposint) then
            f := Gauss2F1Inverse(a, b, c, z);
        else
            f := evalf(hypergeom([a, b], [c], z));
        end if;
    catch:
        return "Undefined";
    end try;
    if f = infinity or f = -infinity then
        return "Infinity";
    end if;
    if not type(f, complexcons) then
        return "Undefined";
    end if;
    if abs(Im(f)) > 10^(-Digits+12)*abs(Re(f)) then
        return "NonReal";
    end if;
    return Re(f);
end proc:

Gauss2F1Row := proc(a, b, c, z)
    local F, S, h, i, p, up, down, parameters, slope;
    Digits := 40;
    F := Gauss2F1Value(a, b, c, z);
    if type(F, string) then
        printf("ROW %s\n", F);
        return;
    end if;
    h := 10^(-15);
    S := 0;
    parameters := [a, b, c];
    for i to 3 do
        p := parameters[i];
        if p = 0 or (i < 3 and type(p, nonposint)) then
            next;
        end if;
        up := Gauss2F1Value(op(subsop(i = p*(1+h), parameters)), z);
        down := Gauss2F1Value(op(subsop(i = p*(1-h), parameters)), z);
        if type(up, string) or type(down, string) then
            printf("ROW %.40e Infinity\n", F);
            return;
        end if;
        S := S + abs(up - down)/(2*h);
    end do;
    # A zero numerator makes F identically one. The shifted function
    # may be non-real beyond z=1 even though the derivative is zero.
    if z <> 0 and z <> 1 and a*b <> 0 then
        slope := Gauss2F1Value(a+1, b+1, c+1, z);
        if type(slope, string) then
            printf("ROW %.40e Infinity\n", F);
            return;
        end if;
        S := S + abs(z*a*b/c*slope);
    end if;
    printf("ROW %.40e %.12e\n", F, S);
end proc:
