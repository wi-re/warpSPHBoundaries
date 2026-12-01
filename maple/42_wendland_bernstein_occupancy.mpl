# Exact positive Bernstein factors of the compact Wendland6 radial tail.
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
printf("PASS Wendland6 compact radial tail in both bases\n"):
quit:
