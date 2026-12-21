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
