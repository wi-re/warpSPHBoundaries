# Independent references for the exact normalized input coordinates.
CylinderRJ := proc(q, r)
    local k, characteristic;
    if q=0 or r=0 then return infinity end if;
    k := sqrt(1-q);
    if r=1 then
        if q=1 then return 3*Pi/4 end if;
        return 3*(EllipticK(k)-EllipticE(k))/(1-q);
    end if;
    characteristic := 1-1/r;
    return 3*(EllipticK(k)-EllipticPi(characteristic,k))/((1-r)*sqrt(r));
end proc:

CapRJ := proc(p, y, x)
    local s, k, characteristic;
    if p=0 then return infinity end if;
    if x=1 then return 1 end if;
    s := sqrt(1-x);
    if p=1 then
        return 3*(arcsin(s)-s*sqrt(x))/(2*s^3);
    end if;
    k := sqrt((1-y)/(1-x));
    characteristic := (1-p)/(1-x);
    return 3*(EllipticPi(s,characteristic,k)-EllipticF(s,k))/(s*(1-p));
end proc:

RootRC := proc(a, b)
    if b=0 then return infinity end if;
    if a=b then return 1/b end if;
    return arccos(a/b)/sqrt(b^2-a^2);
end proc:
