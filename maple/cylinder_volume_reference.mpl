# Unit sphere cut by an infinite circular cylinder. Exact real input lengths.
# Formula from horizontal circle sections. See cylinder-moments.md.
CylinderVolume := proc(R,d)
    local a,b,c,g,L,m,e,k,K,S1,S2,P,scale,base,regular,third;
    if not type([R,d],list(realcons)) or indets([R,d],float)<>{}
       or not (is(R>=0) and is(d>=0)) then error "expected exact nonnegative lengths" end if;
    if R=0 or is(d-R>=1) then return 0 end if;
    if is(R-d>=1) then return 4*Pi/3 end if;
    if d=0 then return 4*Pi/3*(1-(1-R^2)^(3/2)) end if;
    a:=(R-d)^2; b:=(R+d)^2; c:=1-a; g:=d^2-R^2;
    if is(d<R) then base:=Pi elif d=R then base:=Pi/2 else base:=0 end if;
    if b=1 then
        regular:=2*c^(3/2)/3;
        if d=R then third:=0
        else third:=signum(d-R)*arctan(sqrt(c/a))-g*sqrt(c)
        end if;
        return 4/3*(base-regular+third);
    end if;
    L:=min(c,b-a);
    m:=L/max(c,b-a); e:=L/c; k:=sqrt(m);
    if is(b<1) then scale:=1 else scale:=k end if;
    K:=EllipticK(k);
    S1:=(K-EllipticE(k))/m;
    S2:=((2+2*m)*S1-K)/(3*m);
    regular:=c^(3/2)*(K-2*e*S1+e^2*S2);
    if a=0 then third:=0
    else
        if is(a<L) then
            # Keep Maple in a bounded characteristic range at the axis of
            # the pole. The reciprocal identity is applied at exact inputs.
            P:=K-Re(EllipticPi(-m*a/L,k))+Pi/2*sqrt(L*a/((a+L)*(m*a+L)));
        else
            P:=Re(EllipticPi(-L/a,k));
        end if;
        third:=g/sqrt(c)*(P/a-(2-a)*K+L*S1);
    end if;
    return 4/3*(base+scale*(third-regular));
end proc:
