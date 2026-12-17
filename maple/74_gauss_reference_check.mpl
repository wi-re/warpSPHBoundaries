# Check the 1/z connection route of hypergeometric_reference.mpl against
# direct hypergeom at moderate negative arguments, where both are fast.
read "maple/hypergeometric_reference.mpl":
Digits := 80:
worst := 0:
for p in [[3/4, 2/7, 5/2], [-13/8, 7/5, -3/2], [1/3, 1/3+2^(-40), -11/9],
          [7/4, -21/10, 1/8], [41/2, 3/5, 85/2], [-5/3, 9/7, 1/2]] do
    for z in [-9/4, -3, -10, -77/2] do
        direct := evalf(hypergeom([op(1..2, p)], [p[3]], z));
        inverse := Gauss2F1Inverse(op(p), z);
        worst := max(worst, abs(inverse - direct)/abs(direct));
    end do;
end do:
printf("largest relative difference %.3e\n", worst);
if worst > 10^(-60) then error "connection route disagrees" end if;

# At c=-1 the degree-one polynomial retains its two defined terms.
# Cancelling the equal numerator and denominator before taking the
# polynomial would instead give (1-z)^(-1/2).
if Gauss2F1Value(-1, 1/2, -1, 3/2) <> 7/4 or
   Gauss2F1PolynomialCondition(-1, 1/2, -1, 3/2, 1) <> 9/4 then
    error "terminating pole polynomial disagrees";
end if:
if Gauss2F1Value(-2, 1/2, -1, 3/2) <> "Pole" then
    error "the first vanishing denominator precedes termination";
end if:
if Gauss2F1Value(5/8, 3/8, 1, 1) <> "PositiveDivergence" or
   Gauss2F1Value(-1/8, -3/8, -1/2, 1) <> "NegativeDivergence" then
    error "logarithmic limit has the wrong sign";
end if:
# Euler's transform of F(1/2,1/2;-1/2;z) gives
# (1-2*z)/(1-z)^(3/2), and hence value -4 at 3/4 and limit -infinity.
if abs(Gauss2F1Value(1/2, 1/2, -1/2, 3/4)+4) > 10^(-60) or
   Gauss2F1Value(1/2, 1/2, -1/2, 1) <> "NegativeDivergence" then
    error "strictly negative gap has the wrong sign";
end if:

# Exact polynomial condition check near the c=-1 pole. Differentiate
# the explicit degree-two polynomial in Maple, then substitute.
CheckPolynomialCondition := proc()
    local b, c, t, v, polynomial, probe, expected;
    polynomial := 1-2*b*t/c+(b*(b+1)/(c*(c+1)))*t^2;
    probe := {b=1/2, c=-1+2^(-52), t=1/2};
    expected := add(abs(subs(probe, v*diff(polynomial, v))), v in [b,c,t]);
    if Gauss2F1PolynomialCondition(-2, 1/2, -1+2^(-52), 1/2, 2) <> expected then
        error "exact polynomial condition disagrees near a pole";
    end if;
end proc:
CheckPolynomialCondition():
if Gauss2F1Value(-1, 1, 67/128, 1/2) <> 3/67 or
   Gauss2F1Condition(-1, 1, 67/128, 1/2) <> 192/67 then
    error "exact polynomial at kappa=64 disagrees";
end if:

# The analytic derivatives of Gauss's limit use Psi, independently of
# the relative central difference. Include a denominator one ULP from -1.
CheckLimitCondition := proc(a, b, c, tolerance)
    local gap, value, expected, got;
    gap := c-a-b;
    value := GAMMA(c)*GAMMA(gap)/(GAMMA(c-a)*GAMMA(c-b));
    expected := evalf(abs(value)*(abs(a*(Psi(c-a)-Psi(gap)))+
        abs(b*(Psi(c-b)-Psi(gap)))+abs(c*(Psi(c)+Psi(gap)-Psi(c-a)-Psi(c-b)))));
    got := Gauss2F1Condition(a, b, c, 1);
    if abs(got/expected-1) > tolerance then
        error "parameter condition disagrees with the analytic Gauss limit";
    end if;
end proc:
CheckLimitCondition(1/4, 3/8, 2, 10^(-27)):
CheckLimitCondition(-7/4, -3/2, -1+2^(-52), 10^(-14)):

# Check the special proof's enclosing generating functions against
# a direct, ordinary Maple hypergeom value and condition.
CheckTinyPositiveBounds := proc(t, c, z)
    local bounds, value, condition;
    bounds := GaussTinyPositiveBounds(t, c, z);
    value := Gauss2F1Value(t, t, c, z);
    condition := Gauss2F1Condition(t, t, c, z);
    if not (bounds[1] <= value and value <= bounds[2] and
            bounds[3] <= condition and condition <= bounds[4]) then
        error "positive tiny-parameter enclosure disagrees with direct evaluation";
    end if;
end proc:
CheckTinyPositiveBounds(1/128, 1/256, 3/4):
printf("PASS\n");
