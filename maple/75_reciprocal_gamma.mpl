# Taylor coefficients of 1/GAMMA(1+t), from its logarithmic derivative.
# This derives constants for the general Gauss function. Independent
# function values in the tests still come from hypergeometric_reference.
Digits := 80:
a[0] := 1:
for n to 34 do
    a[n] := evalf((gamma*a[n-1] + add((-1)^(j+1)*Zeta(j)*a[n-j],j=2..n))/n):
    if n <= 21 then printf("%d %.19e\n",n,a[n]) end if:
end do:
# The Weierstrass product bounds |1/GAMMA(1+t)| on |t|=4 by M.
# Cauchy's estimate bounds coefficients after 34 by M/4^n.
M := evalf(exp(4*gamma+8*Zeta(2))):
r := 9/16: q := r/4:
for n in [13,21] do
    valueTail := add(abs(a[j])*r^j,j=n+1..34) + M*q^35/(1-q):
    slopeTail := add(j*abs(a[j])*r^(j-1),j=n+1..34)
                 + M*q^34*(35-34*q)/(4*(1-q)^2):
    printf("degree %d value %.6e derivative %.6e\n",n,valueTail,slopeTail):
    if max(valueTail,slopeTail) > `if`(n=13,2*10^(-9),4*10^(-18)) then
        error "truncation exceeds budget"
    end if:
end do:
printf("PASS\n"):

# Direct Gamma/Psi reference for the arithmetic diagnostic. The rounded
# argument and its rounding residual are separate exact binary rationals.
GammaArithmeticValue := proc(x)
    if type(x, nonposint) then return 0 end if;
    1/GAMMA(x);
end proc:

GammaArithmeticRow := proc(a, residual, order, e)
    local input, shifted, value, difference;
    Digits := 100;
    input := a+residual;
    shifted := input+order;
    value := evalf(GammaArithmeticValue(input));
    if e <> 0 then
        difference := evalf((GammaArithmeticValue(shifted+e)-GammaArithmeticValue(shifted))/e);
    elif type(shifted, nonposint) then
        difference := (-1)^(-shifted)*(-shifted)!;
    else
        difference := evalf(-Psi(shifted)/GAMMA(shifted));
    end if;
    printf("ROW %.65e %.65e\n", value, evalf(pochhammer(input, order)*difference));
end proc:
