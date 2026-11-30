# Exact unit-support references for a circular cylinder aligned with z.
# Geometry and knot positions supplied to CoaxialMoment are exact numbers.
CylinderReference := module()
option package;
export CoaxialMoment, AxialPrimitive, AngularMoment, ApproachInterval, InfiniteWeight;
local powerPrimitive, evenAxial, ordered, appellPrimitive;
powerPrimitive := (exponent, radius) ->
    `if`(exponent=0, ln(radius), radius^exponent/exponent);

evenAxial := proc(n::integer,u,Z)
    if n=0 then return Z
    elif n=-1 then return arcsinh(Z/sqrt(u))
    elif n=-2 then return arctan(Z/sqrt(u))/sqrt(u)
    elif n>0 then return (Z*(u+Z^2)^(n/2)+n*u*evenAxial(n-2,u,Z))/(n+1)
    else return ((n+3)*evenAxial(n+2,u,Z)-Z*(u+Z^2)^((n+2)/2))/((n+2)*u)
    end if;
end proc;
# Signed endpoint primitive for z^k r^p at fixed u>0. Only differences
# are used; the constant in the odd-k primitive is arbitrary.
AxialPrimitive := proc(k::nonnegint,p::integer,u,Z)
    local l,j;
    l:=iquo(k,2);
    if irem(k,2)=0 then
        return add(binomial(l,j)*(-u)^(l-j)*evenAxial(p+2*j,u,Z),j=0..l);
    end if;
    return add(binomial(l,j)*(-u)^(l-j)*powerPrimitive(p+2*j+2,sqrt(u+Z^2)),j=0..l);
end proc;
# Integral of cos(phi)^i sin(phi)^j over -theta..theta, 0<=theta<=Pi.
AngularMoment := proc(i::nonnegint,j::nonnegint,theta)
    local cosMoment,l,n,order;
    if irem(j,2)=1 then return 0 end if;
    cosMoment[0]:=2*theta; cosMoment[1]:=2*sin(theta);
    for order from 2 to i+j do
        cosMoment[order]:=(2*sin(theta)*cos(theta)^(order-1)
                       +(order-1)*cosMoment[order-2])/order;
    end do;
    l:=iquo(j,2);
    return add((-1)^n*binomial(l,n)*cosMoment[i+2*n],n=0..l);
end proc;
ordered := (a,b) -> is(a<b);

# Complete physical half-arc only. Maple's numeric AppellF3 continues across
# x=1; dispatch at Digits precision also avoids premature symbolic rewrites.
appellPrimitive := proc(nu,p,x,A)
    return x/(A+x)^p*Re(AppellF3(1/2,p,nu,1,2,evalf(x),evalf(x/(A+x))));
end proc;
InfiniteWeight := proc(kind::string,offset,radius,height)
    local a,b,s,gap,x,A,k,m;
    if not member(kind,{"log","angle0","angle1"}) then error "unknown cylinder weight" end if;
    if not type([offset,radius,height],list(realcons)) or
       indets([offset,radius,height],float)<>{} then error "expected exact real lengths" end if;
    if not (is(offset>=0) and is(radius>0) and is(height>=0)) then error "invalid cylinder or knot" end if;
    a:=(offset-radius)^2; b:=(offset+radius)^2; s:=height^2;
    if is(s<=a) then return 0 end if;
    if is(offset=0) then
        if kind="log" then return Pi*arccosh(height/radius) end if;
        if kind="angle0" then return Pi*arccos(radius/height)/radius end if;
        return Pi*radius*arccos(radius/height);
    end if;
    if is(a=0) then
        k:=height/sqrt(b);
        if kind="angle0" then return infinity end if; # divergent bare seed
        if kind="log" then
            if is(k=1) then return 4*Catalan end if;
            if is(k<1) then return Pi*k*hypergeom([1/2,1/2,1/2],[1,3/2],k^2) end if;
            return Pi*(ln(4*k)-hypergeom([1,1,3/2,3/2],[2,2,2],1/k^2)/(8*k^2));
        end if;
        if is(k=1) then return sqrt(b)*(Pi-2) end if;
        if is(k<1) then return sqrt(b)*(Pi-2*EllipticE(k)) end if;
        m:=1/k^2;
        return Pi*sqrt(b)-2*height*(EllipticE(1/k)-(1-m)*EllipticK(1/k));
    end if;
    if kind="log" and is(s=b) then
        return 4*Im(polylog(2,I*sqrt(min(offset,radius)/max(offset,radius))));
    end if;
    gap:=b-a; A:=a/gap; x:=(s-a)/gap;
    if kind="log" then return Pi/2*appellPrimitive(1/2,1/2,x,A) end if;
    if kind="angle0" then return Pi/(2*sqrt(gap))*appellPrimitive(1/2,1,x,A) end if;
    return Pi/(2*sqrt(gap))*(b*appellPrimitive(1/2,1,x,A)-gap*appellPrimitive(-1/2,1,x,A));
end proc;

# Intersect [lo,hi] with A-r*B>0 for positive radius. Empty list means
# no positive-length interval. Equality only at an endpoint has zero measure.
ApproachInterval := proc(lo,hi,A,B)
    local l,u;
    l:=lo; u:=hi;
    if is(B>0) then u:=min(u,A/B)
    elif is(B<0) then l:=max(l,A/B)
    elif is(A<=0) then return []
    end if;
    if is(l<u) then return [l,u] else return [] end if;
end proc;

# One polynomial kernel piece r^p on [lo,hi] in the unit ball.
# Integrate shells in r, then take an elementary primitive on each interval.
CoaxialMoment := proc(index::list(nonnegint),p::integer,knots::list,
                      radius, caps::list)
    local i,j,k,l,lo,hi,c0,c1,events,edge,r,rimMu,atSample,band,bands,ends,mu,
          left,right,angular,angularPrimitive,total,interval,sample,q,piece,t,rho,rules;
    if nops(index)<>3 or nops(knots)<>2 or nops(caps)<>2 then
        error "expected three indices, two knot endpoints and two cap heights";
    end if;
    if not type([radius,op(caps),op(knots)],list(realcons)) or
       indets([radius,op(caps),op(knots)],float)<>{} then error "expected exact real lengths" end if;
    i,j,k:=op(index); lo,hi:=op(knots); c0,c1:=op(caps);
    if not (is(0<=lo) and is(lo<hi) and is(hi<=1)
            and is(radius>0) and is(c0<c1)) then error "invalid geometry or knot interval" end if;
    if irem(i,2)=1 or irem(j,2)=1 then return 0 end if;
    l:=(i+j)/2;
    angular:=AngularMoment(i,j,Pi);
    angularPrimitive:=unapply(add((-1)^q*binomial(l,q)*mu^(k+2*q+1)/(k+2*q+1),q=0..l),mu);
    events:=[lo,hi];
    for edge in [radius,abs(c0),abs(c1),sqrt(radius^2+c0^2),sqrt(radius^2+c1^2)] do
        if is(lo<edge) and is(edge<hi) then events:=[op(events),edge] end if;
    end do;
    events:=sort(convert(convert(events,set),list),ordered);
    total:=0;
    for interval to nops(events)-1 do
        left,right:=events[interval],events[interval+1]; sample:=(left+right)/2;
        atSample:={r=sample};
        if is(sample<radius) then bands:=[[-1,1]]
        else
            atSample:={r=sample,rimMu=sqrt(sample^2-radius^2)/sample};
            bands:=[[-1,-rimMu],[rimMu,1]];
        end if;
        for band in bands do
            ends:=band;
            if is(subs(atSample,ends[1])<c0/sample) then ends[1]:=c0/r end if;
            if is(subs(atSample,ends[2])>c1/sample) then ends[2]:=c1/r end if;
            if is(subs(atSample,ends[1]-ends[2])<0) then
                if has(ends,rimMu) then
                    rho:=(t^2+radius^2)/(2*t);
                    rules:={r=rho,rimMu=(t^2-radius^2)/(t^2+radius^2)};
                    ends:=subs(rules,ends);
                    piece:=normal(rho^(i+j+k+p+2)*diff(rho,t)
                           *(angularPrimitive(ends[2])-angularPrimitive(ends[1])));
                    total:=total+int(piece,t=left+sqrt(left^2-radius^2)..right+sqrt(right^2-radius^2));
                else
                    piece:=expand(r^(i+j+k+p+2)*(angularPrimitive(ends[2])-angularPrimitive(ends[1])));
                    total:=total+int(piece,r=left..right);
                end if;
            end if;
        end do;
    end do;
    return simplify(angular*total);
end proc;
end module:
