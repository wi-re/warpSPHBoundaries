# Moments of r^k in the circle boundary gradient, with t = half the arc angle.
restart:
r2 := a + b*sin(t)^2:
# Differentiating the endpoint reduces the (k+2)-moment to k and k-2.
expected := (k+1)*(2*a+b)*r2 - k*a*(a+b) - (k+2)*r2^2:
arcEndpointDerivative := b*(cos(t)^2-sin(t)^2)*r2 + k*b^2*(sin(t)*cos(t))^2:
if simplify(arcEndpointDerivative-expected, trig) <> 0 then error "arc moment recurrence" end if:
if simplify(b*cos(2*t) - (2*a+b-2*r2), trig) <> 0 then error "normal projection" end if:
# With s=sin(t), the elliptic F and E seeds have these s-derivatives.
m := -b/a:
for n in [-1,1] do
    seed := ifelse(n=-1, EllipticF(s,sqrt(m))/sqrt(a), sqrt(a)*EllipticE(s,sqrt(m))):
    if simplify(diff(seed,s) - (a+b*s^2)^(n/2)/sqrt(1-s^2),symbolic) <> 0 then
        error "elliptic seed"
    end if:
end do:
printf("circle trace reduction, normal projection and elliptic seeds PASS\n"):
