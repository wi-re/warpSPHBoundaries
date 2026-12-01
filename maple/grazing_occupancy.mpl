# Independent half-angle reduction for an occupancy tail H(r).
# Callers supply already normalized line coordinates and a radial polynomial.
OccupancyCap := module()
option package;
export Terms, PolynomialLimit, EndpointCoefficients, DeflatedEndpointCoefficients;
local Fractions;

Fractions := proc(a,H,r)
    local y,j,m,polynomial,numerator;
    # y=1-t^2. Remove H(0)/(1+t^2). The remaining rational terms
    # are h_j*a^j*(2-y)^(j-1)/y^j, j >= 1.
    polynomial := expand(H);
    m := degree(polynomial,r);
    numerator := expand(add(coeff(polynomial,r,j)*a^j*(2-y)^(j-1)*y^(m-j),j=1..m));
    return [coeff(polynomial,r,0),seq(coeff(numerator,y,m-j),j=1..m)];
end proc:

# F(t) = 2*(b[1]*arctan(t) + b[2]*arctanh(t) + t*P(1/(1-t^2))).
# The coefficients of P, from constant to highest power, follow b[1:2].
EndpointCoefficients := proc(a,H,r)
    local b,pending,i,polynomial;
    b := Fractions(a,H,r);
    pending := 0;
    polynomial := Array(0..nops(b)-2,fill=0);
    for i from nops(b) to 3 by -1 do
        pending := pending + b[i];
        polynomial[i-2] := pending/(2*i-4);
        pending := pending*(2*i-5)/(2*i-4);
    end do;
    return [b[1],b[2]+pending,op(convert(polynomial,list))];
end proc:

# Exact coefficients for the proof-of-conditioning experiment. The first m
# terms of the whole primitive are extracted in the scaled squared angle.
# The remaining rational powers use w=1/(1-t^2).
DeflatedEndpointCoefficients := proc(a,H,r,m::posint)
    local b,u,q,scaled,monomial,i,j,l,order,polynomial;
    b := EndpointCoefficients(a,H,r);
    q := (1-a)/(1+a);
    scaled := normal(subs(r=a*(1+q*u)/(1-q*u),H)/((1-a)^m*(1+q*u)));
    monomial := convert(series(scaled,u=0,m),polynom);
    order := nops(b)-3;
    polynomial := [seq(add(b[j+3]*binomial(m+j-l-1,j-l),j=l..order),l=1..order)];
    return [b[1],b[2],
            seq(add(coeff(monomial,u,j)*binomial(i,j)/(binomial(m-1,j)*(2*j+1)),j=0..i),i=0..m-1),
            op(polynomial)];
end proc:

# Each returned term includes the signed half-angle Jacobian. Keep the
# individual terms available to diagnose cancellation in their sum.
Terms := proc(d,lo,hi,R,H,r)
    local a, c, s0, s1, t0, t1, j, coefficients, pole, power0, power1,
          moment, result, theta;
    a := abs(d);
    if is(a=0) or is(a>=R) or is(lo>=hi) then return [0] end if;
    c := sqrt((R-a)*(R+a));
    s0 := max(lo,-c); s1 := min(hi,c);
    if is(s0>=s1) then return [0] end if;
    t0 := s0/(sqrt(a^2+s0^2)+a);
    t1 := s1/(sqrt(a^2+s1^2)+a);

    coefficients := Fractions(a,H,r);
    theta := arctan(t1)-arctan(t0);
    result := [2*signum(d)*coefficients[1]*theta];
    moment := arctanh(t1)-arctanh(t0);
    pole := [1-t0^2,1-t1^2];
    power0 := 1; power1 := 1;
    for j from 1 to nops(coefficients)-1 do
        if j>1 then
            power0 := power0*pole[1]; power1 := power1*pole[2];
            moment := (t1/power1-t0/power0+(2*j-3)*moment)/(2*j-2);
        end if;
        result := [op(result),2*signum(d)*coefficients[j+1]*moment];
    end do;
    return result;
end proc:

PolynomialLimit := proc(m::nonnegint, P_at_R, z0, z1)
    local j;
    return P_at_R*add((-1)^j*binomial(m,j)*(z1^(2*j+1)-z0^(2*j+1))/(2*j+1),j=0..m);
end proc:
end module:
