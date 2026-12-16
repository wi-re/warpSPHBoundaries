# Independent references for the exact normalized input coordinates.
# The cylinder modulus is k=sqrt(1-q). The complementary functions take
# sqrt(q) directly, so a tiny q needs no digits to separate k from one.
# For n=1-1/r<-1 use the complete case of DLMF 19.7.8, Pi(n,k)+Pi(k^2/n,k) =
# K(k)+(Pi/2)*sqrt(n/((1-n)*(n-k^2))), to keep the characteristic bounded.
CylinderRJ := proc(q, r)
    local kc, n, difference;
    if q=0 or r=0 then return infinity end if;
    kc := sqrt(q);
    if r=1 then
        if q=1 then return 3*Pi/4 end if;
        return 3*(EllipticCK(kc)-EllipticCE(kc))/(1-q);
    end if;
    n := 1-1/r;
    if n < -1 then
        difference := EllipticCPi((1-q)/n,kc)-Pi/2*sqrt(n/((1-n)*(n-(1-q))));
    else
        difference := EllipticCK(kc)-EllipticCPi(n,kc);
    end if;
    return 3*difference/((1-r)*sqrt(r));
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
