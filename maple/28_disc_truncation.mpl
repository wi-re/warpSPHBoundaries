# Exact bounds for the continuity disc model in docs/derivations/circle-boundary.md.
# Run from the checkout root with maple/verify_scripts.sh 28_disc_truncation.
restart:
read "maple/27_continuity_wall.mpl":

# A rational interval maps to t >= 0. Nonnegative polynomial coefficients
# after clearing (1+t)^degree certify the sign on the whole closed interval.
polynomialNonnegative := proc(P,lo,hi)
    local n,H,t,j;
    if expand(P) = 0 then return true end if;
    n := degree(P,q);
    H := expand(normal((1+t)^n * subs(q=(lo+hi*t)/(1+t),P)));
    return andmap(c -> evalb(c >= 0), [seq(coeff(H,t,j),j=0..n)]);
end proc:

envelopes := table(["Wendland2"=[4,5], "Wendland4"=[6,56/3],
    "Wendland6"=[8,66], "CubicSpline"=[3,1], "QuarticSpline"=[4,1],
    "QuinticSpline"=[5,1], "B7"=[6,1]]):
f := (1-2*z)/sqrt(1-z):
if simplify(diff(w*sqrt(1-w^2/b),w)-subs(z=w^2/b,f)) <> 0 then
    error "arc primitive"
end if:
coefmag := n -> binomial(2*n-2,n-1)/4^(n-1)*(2*n+1)/(2*n):
for n from 1 to 8 do
    if coeff(series(f,z,9),z,n) <> -coefmag(n) then error "arc coefficient" end if;
end do:
S5 := convert(series(sqrt(1-z),z,6),polynom):
if subs(z=1,S5) <> 63/256 then error "contained endpoint" end if:
H := (n,p,d) -> (1+d)^(n+1/2)*(1-d^2)^p:
peak := (n,p) -> (2*n+1)/(2*n+1+4*p):
if simplify(diff(H(n,p,d),d)/H(n,p,d)
            - (n+1/2-(n+1/2+2*p)*d)/(1-d^2)) <> 0 then
    error "moment maximum"
end if:
momentBound := (n,p,K) -> 2*K/4^n * H(n,p,peak(n,p))
                           * (2*n)!*p!/(2*n+p+1)!:

for profileName in kernelNames do
    p,K := op(envelopes[profileName]);
    knots := [0,op(profiles[profileName][2])];
    scale := 0;
    exterior := Array(6..8, fill=0);
    for j from 2 to nops(knots) do
        lo,hi := knots[j-1],knots[j];
        P := pieces[profileName,j-1];
        if not (polynomialNonnegative(P,lo,hi) and polynomialNonnegative(-diff(P,q),lo,hi)
                and polynomialNonnegative(K*(1-q)^p-P,lo,hi)) then
            error "kernel envelope or sign: %1 piece %2",profileName,j
        end if;
        if j > 2 and subs(q=lo,P-pieces[profileName,j-2]) <> 0 then
            error "discontinuous profile at knot: %1", profileName
        end if;
        scale := scale + 2*int(P*(1-q^2/2),q=lo..hi);
        for n from 6 to 8 do
            exterior[n] := exterior[n] + 2/4^n * int(P*q^(2*n),q=lo..hi);
        end do;
    end do;
    # Retain two tail terms in the proof. Subsequent coefficients decrease,
    # with z <= 1/2 globally and z <= 1/4 for exterior queries.
    upper := (add(coefmag(n)*momentBound(n,p,K),n=6..7)
              + 2*coefmag(8)*momentBound(8,p,K))/scale;
    outer := (add(coefmag(n)*exterior[n],n=6..7)
              + 4/3*coefmag(8)*exterior[8])/scale;
    if scale <= 0 or not is(upper < 383/10^9) or not is(outer < 578/10^10) then
        error "disc truncation bound for %1", profileName
    end if;
    printf("%s  all %.9e  exterior %.9e\n",profileName,evalf(upper),evalf(outer));
end do:
# On the positive arc, 2*A*rho*sin(phi) is the factored radial chord.
if simplify(subs(r2=A^2+rho^2-2*A*rho*cos(phi),
       (r2-(A-rho)^2)*((A+rho)^2-r2))-(2*A*rho*sin(phi))^2,trig) <> 0 then
    error "radial chord"
end if:
# An exact full-circle case in units C/h = 1. Integrate the original
# Wendland2 arc and the radial derivative independently at A = rho = 1/4.
P := pieces["Wendland2",1]:
arc := -int(expand(subs(q=sin(t)/2,P))*cos(2*t),t=0..Pi/2):
radial := 4*int(diff(P,q)*q*sqrt(1/4-q^2),q=0..1/2):
if simplify(arc-radial) <> 0 or not is(radial < 0) then error "contained arc" end if:

# Common midpoint split, with u=d+width and e>=u. These margins prove
# x >= 1/2 on the left and x >= 1/4 on the right by monotonicity in r.
u := d+width: e := u+gap: mid := (d+u)/2:
if expand(2*(e^2-mid^2)-(e^2-d^2) - (e^2-u^2+width^2/2)) <> 0
   or expand(4*(mid^2-d^2)-(u^2-d^2)-2*d*width) <> 0 then
    error "midpoint margins"
end if:
eta := (sqrt(2)-1)/(sqrt(2)+1):
for m in [9,11] do
    # x=y^2, s=1/sqrt(2). Even/odd binomial sums give a rational
    # function of x with strictly positive coefficients.
    top := add(binomial(m,2*j)*s^(m-2*j)*x^j,j=0..(m-1)/2);
    bottom := add(binomial(m,2*j+1)*s^(m-2*j-1)*x^j,j=0..(m-1)/2);
    ratio := subs(x=y^2,top/bottom)/y;
    if normal(ratio-1-2*(s-y)^m/((s+y)^m-(s-y)^m)) <> 0 then
        error "rational square root"
    end if;
    tol := `if`(m=9,258/10^9,759/10^11);
    if not is(2*eta^m/(1-eta^m) < tol) then error "relative error" end if;
end do:
printf("PASS disc primitive, kernel envelopes, uniform tube and radial model bounds\n"):
