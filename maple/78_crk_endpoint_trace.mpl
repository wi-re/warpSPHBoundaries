# Continuous linear RK test function evaluated at an endpoint of the gas.
# q = inward distance / H. Use the positive half of the shared B7 profile.
restart:
Digits := 30:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "kernel_profiles.mpl"]):
spec := profiles["B7"]:
C1 := 823543/92160:
# Exact integration within each polynomial piece, including a clipped piece.
moment := proc(k, upper)
    local q, lo, hi, limitQ, poly, value;
    lo := 0; value := 0;
    for hi in spec[2] do
        limitQ := min(upper,hi);
        if limitQ > lo then
            poly := expand(spec[3](q,(lo+hi)/2));
            value := value + int(q^k*poly,q=lo..limitQ);
        end if;
        lo := hi;
    end do;
    return C1*value;
end proc:
verifyTrace := proc()
    local mu, k, j, exact, detM, a, b, ab, aa, bb, crossing, traceMoment, negWeight, critical, tail, knot, span;
    mu := [seq(moment(k,1), k=0..2)]:
    # Independent full half-moments by the beta integral of each truncated power.
    for k from 0 to 2 do
        exact := C1 * add((-1)^j * binomial(7,j) * (1-2*j/7)^(k+7),
                         j=0..3) * k! * 6! / (k+7)!;
        if mu[k+1] <> exact then error "half-moment mismatch", k end if;
    end do:
    if mu[1] <> 1/2 or mu[3] <> 1/42 then error "B7 scale" end if:
    detM := mu[1]*mu[3] - mu[2]^2:
    if detM <= 0 then error "singular endpoint moment matrix" end if:
    # Solve for a and b in phi(q) = (a + b*q) w(q).
    ab := solve({a*mu[1]+b*mu[2]=1, a*mu[2]+b*mu[3]=0},{a,b}):
    aa := eval(a,ab): bb := eval(b,ab):
    crossing := -aa/bb:
    if not (aa > 0 and bb < 0 and 0 < crossing and crossing < 1) then
        error "missing interior sign change"
    end if:
    traceMoment := (k,z) -> aa*moment(k,z) + bb*moment(k+1,z):
    if traceMoment(0,1) <> 1 or traceMoment(1,1) <> 0 then
        error "constant or affine reproduction failed"
    end if:
    negWeight := traceMoment(0,crossing)-1:
    if negWeight <= 0 then error "nonnegative trace on a one-sided support" end if:
    # Sharp minimum over all fields with 1 <= f <= R. A jump at the zero
    # of phi realizes it. This is a conditioning bound, not a shock fixture.
    # Integrate the tail independently in u = knot - q. Since the
    # affine factor vanishes at crossing, each surviving layer contributes
    # bb * span^8 / 56 to the signed integral before its B7 coefficient.
    tail := 0:
    for j from 0 to 3 do
        knot := 1-2*j/7;
        span := max(0,knot-crossing);
        tail := tail + (-1)^j * binomial(7,j) * bb * span^8 / 56;
    end do:
    if C1*tail <> -negWeight then error "signed tail mismatch" end if:
    critical := 1 + 1/negWeight:
    if simplify(traceMoment(0,crossing) +
                critical*C1*tail) <> 0 then
        error "incorrect contrast bound"
    end if:
    printf("mu = %a, determinant = %a\n",mu,detM):
    printf("q_zero = %.12f, negative mass = %.12f, L1 = %.12f, critical contrast = %.12f\n",
           crossing,negWeight,1+2*negWeight,critical):
    printf("PASS B7 endpoint reproduction, sign and sharp contrast bound\n"):
end proc:
verifyTrace():
