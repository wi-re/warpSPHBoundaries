# Exact binary data and the gas kernel at a one-dimensional face.
decode := proc(pair)
    if not type(pair,[integer,posint]) then error "inexact trajectory input" end if;
    pair[1]/pair[2]
end proc:
# Gas-side scatter kernel at the physical endpoint.
W := proc(r,H)
    local q;
    q := abs(r)/H;
    if q>=1 then return 0 end if;
    823543/92160*profiles["B7"][3](q,q)/H
end proc:

# Exact equal-force projection on one 1D endpoint patch.
simplexSplit := proc(demand)
    local ranked,tau,j,k;
    ranked := sort(demand,`>`);
    tau := max(seq((add(ranked[j],j=1..k)-1)/k,k=1..nops(demand)));
    [ranked,tau,map(x -> max(x-tau,0),demand)];
end proc:

# Pressure increment for the registered gamma = 7/5. Use the incident
# shock Mach number rather than the quadratic pressure solve in warpSPH.
# Recession ends at vacuum. Work per area is the increment times approach.
mirrorJump := proc(rho,p,a)
    local c, z;
    if min(rho,p)<=0 then error "inadmissible Riemann trace" end if;
    if a=0 then return 0 end if;
    c := sqrt(7*p/(5*rho));
    if signum(a)=1 then
        z := 3*a/(5*c);
        return rho*c*a*(z+sqrt(1+z^2));
    end if;
    if normal(a^2) >= 25*c^2 then return -p end if;
    p*((1+a/(5*c))^7-1)
end proc:
