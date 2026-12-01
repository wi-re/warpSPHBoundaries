# Independent half-angle reduction for an occupancy tail H(r).
# Callers supply already normalized line coordinates and a radial polynomial.
OccupancyCap := module()
option package;
export Terms, PolynomialLimit;

# Each returned term includes the signed half-angle Jacobian. Keep the
# individual terms available to diagnose cancellation in their sum.
Terms := proc(d,lo,hi,R,H,r)
    local a, c, s0, s1, t0, t1, y, j, polynomial, coefficients, m, pole, power0, power1,
          moment, result, theta;
    a := abs(d);
    if is(a=0) or is(a>=R) or is(lo>=hi) then return [0] end if;
    c := sqrt((R-a)*(R+a));
    s0 := max(lo,-c); s1 := min(hi,c);
    if is(s0>=s1) then return [0] end if;
    t0 := s0/(sqrt(a^2+s0^2)+a);
    t1 := s1/(sqrt(a^2+s1^2)+a);

    # y=1-t^2. Remove H(0)/(1+t^2). The remaining rational terms
    # are h_j*a^j*(2-y)^(j-1)/y^j, j >= 1.
    polynomial := expand(H);
    m := degree(polynomial,r);
    coefficients := expand(add(coeff(polynomial,r,j)*a^j*(2-y)^(j-1)*y^(m-j),j=1..m));
    theta := arctan(t1)-arctan(t0);
    result := [2*signum(d)*coeff(polynomial,r,0)*theta];
    moment := arctanh(t1)-arctanh(t0);
    pole := [1-t0^2,1-t1^2];
    power0 := 1; power1 := 1;
    for j from 1 to m do
        if j>1 then
            power0 := power0*pole[1]; power1 := power1*pole[2];
            moment := (t1/power1-t0/power0+(2*j-3)*moment)/(2*j-2);
        end if;
        result := [op(result),2*signum(d)*coeff(coefficients,y,m-j)*moment];
    end do;
    return result;
end proc:

PolynomialLimit := proc(m::nonnegint, P_at_R, z0, z1)
    local j;
    return P_at_R*add((-1)^j*binomial(m,j)*(z1^(2*j+1)-z0^(2*j+1))/(2*j+1),j=0..m);
end proc:
end module:
