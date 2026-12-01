# Exact positive factors of the compact planar radial tails.
restart:
read "maple/kernel_profiles.mpl":

Verify := proc()
    local q, r, t, u, j, profile, coeffs, mixed, tail, by_base;
    profile := profiles["Wendland6"][3](q,1/2);
    coeffs := [7,63,237,453,384]/~156;
    mixed := (1-r)^9*add(coeffs[j+1]*r^j,j=0..4);
    tail := int(expand(q*profile),q=r..1);
    if expand(tail-mixed)<>0 then error "Wendland6 compact tail differs" end if;
    by_base := (1-r)^9*int(expand(t^8*(r*t+1-t)*(1+8*(r*t+1-t)
                +25*(r*t+1-t)^2+32*(r*t+1-t)^3)),t=0..1);
    if expand(by_base-mixed)<>0 then error "positive Bernstein factorization differs" end if;
    if expand(subs(r=1-u,mixed)-
            add([66,-154,121,-32][j-7]*(u^(j+1)/(j+1)-u^(j+2)/(j+2)),j=8..11))<>0 then
        error "truncated-power and Bernstein moments differ";
    end if;
end proc:

Verify():

VerifyOtherTails := proc()
    local r, spec, power, R, Q, d, u, k;
    for spec in [["Wendland2",5,(1+5*r+8*r^2)/14],
                 ["Wendland4",7,(1+7*r+19*r^2+21*r^3)/18]] do
        Q := (1-r)^spec[2]*spec[3];
        if expand(diff(Q,r)+r*profiles[spec[1]][3](r,1/2))<>0 or subs(r=1,Q)<>0 then
            error "compact tail differs for %1",spec[1];
        end if;
    end do;
    for power from 3 to 6 do
        Q := (R-r)^(power+1)*(R+(power+1)*r)/((power+1)*(power+2));
        if expand(diff(Q,r)+r*(R-r)^power)<>0 or subs(r=R,Q)<>0 then
            error "spline layer tail differs for degree %1",power;
        end if;
    end do;

    # (k+1)T_k = [s*u^k] + k*R*T_(k-1) - k*d^2*U_(k-1).
    # Divide the derivative identity by u^(k-1) and use s^2=r^2-d^2.
    if normal(subs(u=R-r,u-k*(r^2-d^2)/r-(k+1)*u+k*R-k*d^2/r))<>0 then
        error "trace moment recurrence differs";
    end if;
end proc:

VerifyOtherTails():
printf("PASS compact radial tails for all seven kernels and elementary trace recurrence\n"):
quit:
